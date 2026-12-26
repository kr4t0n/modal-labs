"""Modal-side plumbing shared by every OpenAI-compatible LLM service.

The Modal decorators live in each service's `app.py` — Modal discovers them at
module scope in the file you deploy — while everything they call lives here:
the pinned inference server images (SGLang and llama.cpp), deploy-time
settings, fail-closed API-key resolution, and the subprocess supervisors.
"""

from __future__ import annotations

import os
import secrets
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import modal

# Pinned SGLang release (CUDA 13.4, native Qwen4 MoE + modelopt_mixed + DFlash2
# + qwen4 reasoning/tool parsers). Never float `:latest` or nightly tags.
SGLANG_IMAGE_TAG = "lmsysorg/sglang:v1.0.1"
# Pinned llama.cpp CUDA 12.8 server build (Qwen4-35B-A3B hybrid GDN/QSA +
# `--lazy-mode` Engram mmap + `draft-mtp` / `draft-dflash2` + `mmproj`).
LLAMA_CPP_IMAGE_TAG = "ghcr.io/ggml-org/llama.cpp:server-cuda-b13719"
LLAMA_SERVER_BIN = "/app/llama-server"
# Modal Image Builder <= 2024.10 (especially the legacy 2023.12 default on
# older workspaces) pip-installs Modal's own requirements into the base image's
# Python environment, downgrading `pydantic` to 1.x and `fastapi` to 0.88 inside
# `/opt/sglang` and breaking SGLang/compressed_tensors at import time. Builder
# 2025.06+ mounts Modal's runtime out-of-band without mutating the base image.
MIN_IMAGE_BUILDER_VERSION = "2025.06"
MODELS_DIR = "/root/models"

HOST = "0.0.0.0"
DEFAULT_PORT = 30000
LLAMA_DEFAULT_PORT = 8080
DEFAULT_API_KEY_SECRET = "llm-api-key"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"


def env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in {"0", "false", "no", ""}


@dataclass(frozen=True)
class Settings:
    """Deploy-time configuration, read from `<PREFIX>_*` environment variables.

    Modal evaluates `app.py` at deploy time, so changes require re-deploying.
    """

    gpu: str
    min_containers: int
    max_containers: int
    scaledown_window: int
    concurrent_inputs: int
    # OpenAI-standard Bearer auth (via SGLang's `--api-key`, backed by a Modal
    # Secret) is on by default so standard OpenAI SDKs and GUIs work drop-in
    # without needing Modal-specific headers.
    require_api_key: bool
    api_key_secret: str
    # Modal Proxy Auth (`Modal-Key` / `Modal-Secret`) is off by default for the
    # same reason, and stays toggleable for defence-in-depth when callers can
    # send custom headers.
    require_proxy_auth: bool

    @classmethod
    def from_env(
        cls,
        prefix: str,
        *,
        gpu: str,
        max_containers: int = 1,
        scaledown_window: int = 300,
        concurrent_inputs: int = 32,
        api_key_secret: str = DEFAULT_API_KEY_SECRET,
    ) -> Settings:
        def value(name: str, default: str) -> str:
            return os.environ.get(f"{prefix}_{name}", default)

        return cls(
            gpu=value("GPU", gpu),
            min_containers=int(value("MIN_CONTAINERS", "0")),
            # Unlike ComfyUI, an OpenAI LLM server is stateless per request, so
            # raising this scales horizontally cleanly. Defaulting to 1 keeps
            # GPU spend predictable until concurrency warrants extra replicas.
            max_containers=int(value("MAX_CONTAINERS", str(max_containers))),
            scaledown_window=int(value("SCALEDOWN_WINDOW", str(scaledown_window))),
            # SGLang continuously batches in-flight requests on one GPU.
            concurrent_inputs=int(value("CONCURRENT_INPUTS", str(concurrent_inputs))),
            require_api_key=env_flag(f"{prefix}_REQUIRE_API_KEY", "1"),
            api_key_secret=value("API_KEY_SECRET", api_key_secret),
            require_proxy_auth=env_flag(f"{prefix}_REQUIRE_PROXY_AUTH", "0"),
        )


def build_image(
    python_sources: Sequence[str], *, registry_tag: str = SGLANG_IMAGE_TAG
) -> modal.Image:
    """The container image: official pinned SGLang image plus local sources."""
    # Opt into a builder that mounts Modal's client runtime out-of-band rather
    # than pip-installing legacy dependencies into `/opt/sglang`, while still
    # respecting any explicit `MODAL_IMAGE_BUILDER_VERSION` override.
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", MIN_IMAGE_BUILDER_VERSION)
    return (
        modal.Image.from_registry(registry_tag)
        # Silence the upstream image's interactive banner on container boot.
        .entrypoint([])
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "PYTHONUNBUFFERED": "1",
                # SGLang's `/health` runs a 1-token dummy generation by default;
                # disabling that keeps readiness probes cheap and avoids burning
                # compute on health checks.
                "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            }
        )
        .add_local_python_source(*python_sources)
    )


def build_llama_cpp_image(
    python_sources: Sequence[str], *, registry_tag: str = LLAMA_CPP_IMAGE_TAG
) -> modal.Image:
    """The container image: official pinned llama.cpp CUDA server + Python 3.12."""
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", MIN_IMAGE_BUILDER_VERSION)
    return (
        modal.Image.from_registry(registry_tag, add_python="3.12")
        # Clear the upstream image's default `llama-server` entrypoint so Modal
        # can run our Python lifecycle hooks and supervise the subprocess.
        .entrypoint([])
        .pip_install("huggingface_hub[hf_transfer]==1.29.0", "httpx==0.28.1")
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        .add_local_python_source(*python_sources)
    )


def resolve_api_key(*, require_api_key: bool, env_var: str = DEFAULT_API_KEY_ENV) -> str | None:
    """Read the Bearer API key from the container environment, failing closed.

    When `require_api_key` is True (the default), a missing or blank secret
    refuses to boot rather than silently exposing an unauthenticated GPU server.
    """
    if not require_api_key:
        return None
    key = os.environ.get(env_var, "").strip()
    if not key:
        raise RuntimeError(
            f"{env_var} is missing or empty while require_api_key is enabled. "
            f"Create the Modal Secret (`modal secret create {DEFAULT_API_KEY_SECRET} "
            f"{env_var}=sk-...`) before deploying."
        )
    return key


def assert_snapshot_present(model_dir: str, required_files: Sequence[str]) -> None:
    """Refuse to launch SGLang unless the Volume holds the expected checkpoint."""
    root = Path(model_dir)
    missing = [name for name in required_files if not (root / name).is_file()]
    if missing:
        raise RuntimeError(
            f"weights Volume at {model_dir} is missing "
            + ", ".join(missing)
            + " — run `modal run app.py::download_models` first"
        )


def redact_command(cmd: Sequence[str]) -> list[str]:
    """Return a log-safe copy of an argv list with secret flag values masked."""
    secret_flags = {"--api-key", "--admin-api-key"}
    redacted: list[str] = []
    mask_next = False
    for token in cmd:
        if mask_next:
            redacted.append("***")
            mask_next = False
            continue
        matched_eq = next((flag for flag in secret_flags if token.startswith(f"{flag}=")), None)
        if matched_eq is not None:
            redacted.append(f"{matched_eq}=***")
            continue
        redacted.append(token)
        if token in secret_flags:
            mask_next = True
    return redacted


def launch_sglang(
    cmd: Sequence[str],
    *,
    model_dir: str,
    required_files: Sequence[str],
    api_key: str | None = None,
    admin_api_key: str | None = None,
) -> subprocess.Popen:
    """Verify weights, lock down admin routes, and launch SGLang."""
    assert_snapshot_present(model_dir, required_files)

    full_cmd = list(cmd)
    env = os.environ.copy()
    if api_key is not None:
        full_cmd.extend(["--api-key", api_key])
        # Without a distinct admin key, SGLang lets `--api-key` callers hit
        # control routes like `/flush_cache` and `/abort_request`. Generating a
        # per-container ephemeral admin key locks those routes away from normal
        # inference clients without needing a second secret to manage.
        env.setdefault("SGLANG_ADMIN_API_KEY", admin_api_key or secrets.token_urlsafe(32))
    elif admin_api_key is not None:
        env["SGLANG_ADMIN_API_KEY"] = admin_api_key

    print("launching SGLang:", " ".join(redact_command(full_cmd)), flush=True)
    return subprocess.Popen(full_cmd, env=env)


def launch_llama_server(
    cmd: Sequence[str],
    *,
    model_dir: str,
    required_files: Sequence[str],
    api_key: str | None = None,
) -> subprocess.Popen:
    """Verify GGUF files on the Volume and launch `llama-server`."""
    assert_snapshot_present(model_dir, required_files)

    full_cmd = list(cmd)
    if api_key is not None:
        full_cmd.extend(["--api-key", api_key])

    print("launching llama-server:", " ".join(redact_command(full_cmd)), flush=True)
    return subprocess.Popen(full_cmd)


def wait_for_http_health(
    process: subprocess.Popen,
    url: str,
    *,
    name: str = "server",
    timeout: float = 900.0,
) -> None:
    """Block until `{url}/health` returns 200, failing fast if the child exits."""
    import httpx

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (code := process.poll()) is not None:
            raise RuntimeError(f"{name} exited during startup with code {code}")
        try:
            if httpx.get(f"{url}/health", timeout=5.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"{name} did not become ready within {timeout}s")


def wait_for_sglang(process: subprocess.Popen, url: str, timeout: float = 900.0) -> None:
    """Block until SGLang's `/health` returns 200, failing fast if it exits."""
    wait_for_http_health(process, url, name="SGLang", timeout=timeout)


def wait_for_llama_server(process: subprocess.Popen, url: str, timeout: float = 600.0) -> None:
    """Block until `llama-server`'s `/health` returns 200, failing fast on exit."""
    wait_for_http_health(process, url, name="llama-server", timeout=timeout)


def stop_process(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()


def stop_sglang(process: subprocess.Popen) -> None:
    stop_process(process)


def stop_llama_server(process: subprocess.Popen) -> None:
    stop_process(process)
