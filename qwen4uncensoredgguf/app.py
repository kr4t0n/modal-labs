"""Qwen4-35B-A3B-UNCENSORED-GGUF on Modal, served via `llama-server` on an L4 GPU.

Budget-friendly sibling to `qwen4uncensored/` (`~$0.74/hr` on an NVIDIA L4 vs
`~$3.39/hr` on an RTX PRO 6000, with ~20-40s cold starts instead of ~4 min).
Serves `dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF` (`Q4_K_M` + lossless BF16
`mmproj` vision projector on CPU + lazy-mmap Engram/PLE) behind a standard
OpenAI-compatible endpoint (`/v1/chat/completions`, `/v1/models`, SSE
streaming, reasoning, vision, and tool calling).

Only the Modal object graph lives here; the `llama-server` flag recipe is in
`config.py` and the shared supervisor/image/fetcher live in `llm_modal`.

    modal secret create llm-api-key OPENAI_API_KEY=sk-...   # reuse existing secret
    modal run qwen4uncensoredgguf/app.py::download_models             # one-off, ~36 GB into Volume
    modal deploy qwen4uncensoredgguf/app.py                           # OpenAI-compatible endpoint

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
from llm_modal.service import HOST, LLAMA_DEFAULT_PORT, LLAMA_SERVER_BIN, MODELS_DIR  # noqa: E402

APP_NAME = "qwen4uncensoredgguf-llm"
MODEL_DIR = f"{MODELS_DIR}/{config.MODEL_SUBDIR}"

# --- Deploy-time configuration ----------------------------------------------
SETTINGS = service.Settings.from_env(
    "QWEN4UNCENSOREDGGUF",
    gpu=config.DEFAULT_GPU,
    scaledown_window=180,
    concurrent_inputs=8,
)
LAUNCH = config.LaunchConfig.from_env("QWEN4UNCENSOREDGGUF")
MEMORY_MB = int(os.environ.get("QWEN4UNCENSOREDGGUF_MEMORY_MB", str(config.DEFAULT_MEMORY_MB)))
REQUIRED_FILES = config.required_model_files(LAUNCH)

# --- Weights ----------------------------------------------------------------
# Ungated on Hugging Face, pinned by commit SHA. `allow_patterns` downloads only
# the active quant + optional vision/draft GGUFs (~36 GB for Q4_K_M + mmproj)
# instead of all 250+ GB of quantizations in the repository.
MODEL_REPO = weights.HuggingFaceRepo(
    repo_id=config.REPO_ID,
    revision=config.REPO_REVISION,
    destination=config.MODEL_SUBDIR,
    gated=False,
    allow_patterns=config.download_allow_patterns(LAUNCH),
)

models_volume = modal.Volume.from_name("qwen4uncensoredgguf-models", create_if_missing=True)

image = service.build_llama_cpp_image(["config", "llm_modal"])

app = modal.App(APP_NAME, image=image)

_SERVING_SECRETS = (
    [modal.Secret.from_name(SETTINGS.api_key_secret, required_keys=["OPENAI_API_KEY"])]
    if SETTINGS.require_api_key
    else []
)


@app.function(volumes={MODELS_DIR: models_volume}, timeout=7200)
def download_models(force: bool = False) -> str:
    """Populate the weights Volume with the configured GGUF files at the pinned SHA."""
    written = weights.download_repo(
        MODEL_REPO,
        MODELS_DIR,
        required_files=REQUIRED_FILES,
        force=force,
    )
    models_volume.commit()
    return written


@app.cls(
    gpu=SETTINGS.gpu,
    memory=MEMORY_MB,
    volumes={MODELS_DIR: models_volume.read_only()},
    secrets=_SERVING_SECRETS,
    timeout=3600,
    startup_timeout=600,
    scaledown_window=SETTINGS.scaledown_window,
    min_containers=SETTINGS.min_containers,
    max_containers=SETTINGS.max_containers,
)
@modal.concurrent(max_inputs=SETTINGS.concurrent_inputs, target_inputs=SETTINGS.concurrent_inputs)
class Qwen4UncensoredGguf:
    """A container running `llama-server`, serving OpenAI-compatible HTTP directly."""

    @modal.enter()
    def start_llama(self) -> None:
        api_key = service.resolve_api_key(require_api_key=SETTINGS.require_api_key)
        cmd = config.build_launch_command(
            MODEL_DIR,
            LAUNCH,
            host=HOST,
            port=LLAMA_DEFAULT_PORT,
            server_bin=LLAMA_SERVER_BIN,
        )
        self.process = service.launch_llama_server(
            cmd,
            model_dir=MODEL_DIR,
            required_files=REQUIRED_FILES,
            api_key=api_key,
        )
        service.wait_for_llama_server(
            self.process, f"http://127.0.0.1:{LLAMA_DEFAULT_PORT}", timeout=600.0
        )

    @modal.exit()
    def stop_llama(self) -> None:
        service.stop_llama_server(self.process)

    @modal.web_server(
        LLAMA_DEFAULT_PORT,
        startup_timeout=600,
        requires_proxy_auth=SETTINGS.require_proxy_auth,
    )
    def web(self) -> None:
        # `llama-server` is already listening on 0.0.0.0:8080 and verified
        # healthy in `start_llama`; Modal forwards traffic straight to the port.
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
        """Direct call path, so `modal run qwen4uncensoredgguf/app.py` smoke-tests without a client."""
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
            f"http://127.0.0.1:{LLAMA_DEFAULT_PORT}/v1/chat/completions",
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
    """End-to-end smoke test: `modal run qwen4uncensoredgguf/app.py`."""
    result = Qwen4UncensoredGguf().chat.remote(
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
