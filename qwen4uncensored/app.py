"""Qwen4-35B-A3B-UNCENSORED-NVFP4 on Modal, served via SGLang as an OpenAI API.

Serves `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` (ModelOpt MIXED_PRECISION
NVFP4 routed experts + FP8 PLE + lossless BF16 vision/video & MTP, with the
bundled RadixArk DFlash2 block-8 draft model) behind an OpenAI-compatible
endpoint (`/v1/chat/completions`, `/v1/models`, SSE streaming, reasoning,
vision, and Qwen4 tool calling).

Only the Modal object graph lives here; the SGLang flag recipe is in
`config.py` and the shared supervisor/image/fetcher live in `llm_modal`.

    modal secret create llm-api-key OPENAI_API_KEY=sk-...
    modal run app.py::download_models   # one-off, ~48 GB into a Volume
    modal deploy app.py                 # OpenAI-compatible endpoint

Deploy-time configuration comes from the environment; see .env.example.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).parent
# `add_local_python_source` resolves modules through the local interpreter, so
# both sibling modules and `llm_modal` at the repository root must be importable
# regardless of the caller's working directory.
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import config  # noqa: E402
from llm_modal import service, weights  # noqa: E402
from llm_modal.service import DEFAULT_PORT, HOST, MODELS_DIR  # noqa: E402

APP_NAME = "qwen4uncensored-llm"
MODEL_DIR = f"{MODELS_DIR}/{config.MODEL_SUBDIR}"

# --- Weights ----------------------------------------------------------------
# Ungated on Hugging Face, pinned by commit SHA. Includes the bundled `dflash2/`
# draft model and upstream LICENSE files.
MODEL_REPO = weights.HuggingFaceRepo(
    repo_id=config.REPO_ID,
    revision=config.REPO_REVISION,
    destination=config.MODEL_SUBDIR,
    gated=False,
)

# RTX-PRO-6000 (96 GB Blackwell) is the price/perf default — all ~44 GiB of
# weights (including the ~19 GiB FP8 PLE table) + 0.79 GiB DFlash2 fit in VRAM
# with ~48 GiB left for KV cache. Override via QWEN4UNCENSORED_GPU=B200 / B300.
SETTINGS = service.Settings.from_env(
    "QWEN4UNCENSORED",
    gpu=config.DEFAULT_GPU,
    concurrent_inputs=32,
)
LAUNCH = config.LaunchConfig.from_env("QWEN4UNCENSORED", gpu=SETTINGS.gpu)
REQUIRED_FILES = config.required_model_files(LAUNCH.speculative_mode)

models_volume = modal.Volume.from_name("qwen4uncensored-models", create_if_missing=True)

image = service.build_image(["config", "llm_modal"])

app = modal.App(APP_NAME, image=image)

_SERVING_SECRETS = (
    [modal.Secret.from_name(SETTINGS.api_key_secret, required_keys=["OPENAI_API_KEY"])]
    if SETTINGS.require_api_key
    else []
)


@app.function(volumes={MODELS_DIR: models_volume}, timeout=7200)
def download_models(force: bool = False) -> str:
    """Populate the weights Volume at the pinned Hugging Face revision."""
    # Always verify both the main checkpoint and bundled DFlash2 draft model are
    # present so toggling speculative mode later needs no re-download.
    written = weights.download_repo(
        MODEL_REPO,
        MODELS_DIR,
        required_files=config.required_model_files("dflash2"),
        force=force,
    )
    models_volume.commit()
    return written


@app.cls(
    gpu=SETTINGS.gpu,
    volumes={MODELS_DIR: models_volume.read_only()},
    secrets=_SERVING_SECRETS,
    timeout=3600,
    startup_timeout=900,
    scaledown_window=SETTINGS.scaledown_window,
    min_containers=SETTINGS.min_containers,
    max_containers=SETTINGS.max_containers,
)
@modal.concurrent(max_inputs=SETTINGS.concurrent_inputs, target_inputs=SETTINGS.concurrent_inputs)
class Qwen4Uncensored:
    """A container running SGLang, serving OpenAI-compatible HTTP directly."""

    @modal.enter()
    def start_sglang(self) -> None:
        api_key = service.resolve_api_key(require_api_key=SETTINGS.require_api_key)
        cmd = config.build_launch_command(
            MODEL_DIR,
            LAUNCH,
            host=HOST,
            port=DEFAULT_PORT,
            python_executable=sys.executable,
        )
        self.process = service.launch_sglang(
            cmd,
            model_dir=MODEL_DIR,
            required_files=REQUIRED_FILES,
            api_key=api_key,
        )
        service.wait_for_sglang(self.process, f"http://127.0.0.1:{DEFAULT_PORT}", timeout=900.0)

    @modal.exit()
    def stop_sglang(self) -> None:
        service.stop_sglang(self.process)

    @modal.web_server(
        DEFAULT_PORT,
        startup_timeout=900,
        requires_proxy_auth=SETTINGS.require_proxy_auth,
    )
    def web(self) -> None:
        # SGLang is already listening on 0.0.0.0:30000 and verified healthy in
        # `start_sglang`; Modal forwards traffic straight to the port.
        return None

    @modal.method()
    def chat(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        reasoning_effort: str = config.DEFAULT_REASONING_EFFORT,
        max_tokens: int = 1024,
    ) -> dict:
        """Direct call path, so `modal run app.py` can smoke-test without a client."""
        import httpx

        from llm_modal.cli import build_chat_payload

        sampling = config.sampling_defaults(reasoning_effort)
        payload = build_chat_payload(
            model=LAUNCH.served_model_name,
            prompt=prompt,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            top_k=int(sampling["top_k"]),
            presence_penalty=sampling["presence_penalty"],
        )
        headers = {}
        if key := os.environ.get("OPENAI_API_KEY", "").strip():
            headers["Authorization"] = f"Bearer {key}"
        response = httpx.post(
            f"http://127.0.0.1:{DEFAULT_PORT}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=600.0,
        )
        response.raise_for_status()
        return response.json()


@app.local_entrypoint()
def main(
    prompt: str = "What is 15% of 240? Show a concise step-by-step calculation.",
    system_prompt: str = "",
    reasoning_effort: str = config.DEFAULT_REASONING_EFFORT,
    max_tokens: int = 1024,
) -> None:
    """End-to-end smoke test: `modal run app.py`."""
    result = Qwen4Uncensored().chat.remote(
        prompt,
        system_prompt=system_prompt,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
    )
    message = (result.get("choices") or [{}])[0].get("message") or {}
    if reasoning := message.get("reasoning_content"):
        print(f"<thinking>\n{reasoning}\n</thinking>\n")
    print(message.get("content") or "")
    usage = result.get("usage") or {}
    print(
        f"\nmodel={result.get('model')} "
        f"prompt_tokens={usage.get('prompt_tokens')} "
        f"completion_tokens={usage.get('completion_tokens')}"
    )
