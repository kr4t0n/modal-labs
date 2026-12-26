"""Qwen4-35B-A3B-UNCENSORED-GGUF serving recipe for `llama-server` on Modal.

Pure configuration and command-assembly logic — no Modal imports, so the whole
flag matrix and selective file inventory are tested offline before any container
starts.

Tuned for an NVIDIA L4 (24 GB VRAM, ~$0.74/hr on Modal):
* `Q4_K_M` (`~20.6 GiB` active VRAM with `--load-mode mmap --lazy-mode on`,
  keeping the 20B Engram/PLE table lazily memory-mapped rather than in VRAM)
* `q8_0` KV cache (`~340 MiB` at `32768` context across Qwen4's 10 QSA layers)
* Vision projector (`mmproj-Qwen4-35B-A3B-BF16.gguf`, 861 MB) kept on CPU by
  default (`--no-mmproj-offload`) so vision stays available at 0 MiB VRAM cost
* Overridable for larger GPUs (`QWEN4UNCENSOREDGGUF_GPU=L40S`, `QWEN4UNCENSOREDGGUF_QUANT=Q6_K`,
  `QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE=dflash2`, `QWEN4UNCENSOREDGGUF_MMPROJ_OFFLOAD=1`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
DEFAULT_SERVER_BIN = "/app/llama-server"


def _env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in {"0", "false", "no", ""}


# --- Pinned upstream artifact -----------------------------------------------
REPO_ID = "dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF"
# Pinned commit SHA so upstream re-uploads cannot silently alter GGUF weights,
# embedded Jinja templates, or companion draft/vision artifacts.
REPO_REVISION = "28cd45fe7ea4330d153cb520c9ea0c1e8835ac09"
MODEL_SUBDIR = "qwen4-35b-a3b-uncensored-gguf"
SERVED_MODEL_NAME = "qwen4-35b-a3b-uncensored-gguf"

# Exact filenames in the pinned repository.
QUANT_FILES: dict[str, str] = {
    "Q4_K_M": "Qwen4-35B-A3B-Q4_K_M.gguf",
    "IQ2_XXS": "Qwen4-35B-A3B-IQ2_XXS.gguf",
    "Q6_K": "Qwen4-35B-A3B-Q6_K.gguf",
    "Q8_0": "Qwen4-35B-A3B-Q8_0.gguf",
}
MTP_FILES: dict[str, str] = {
    "Q4_K_M": "mtp-Qwen4-35B-A3B-Q4_K_M.gguf",
    "IQ2_XXS": "mtp-Qwen4-35B-A3B-Q4_K_M.gguf",
    "Q6_K": "mtp-Qwen4-35B-A3B-Q8_0.gguf",
    "Q8_0": "mtp-Qwen4-35B-A3B-Q8_0.gguf",
}
DFLASH2_FILES: dict[str, str] = {
    "Q8_0": "dflash2/Qwen4-35B-A3B-Dflash2-Q8_0.gguf",
    "BF16": "dflash2/Qwen4-35B-A3B-Dflash2-BF16.gguf",
}
MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"
LICENSE_FILES = ("LICENSE", "LICENSE.upstream")

# --- Hardware & runtime defaults (L4 24 GB) ---------------------------------
DEFAULT_GPU = "L4"
# 24 GiB host RAM comfortably holds hot Engram/PLE mmap pages + the 861 MB CPU
# vision projector without page-cache thrashing on Modal's FUSE Volume.
DEFAULT_MEMORY_MB = 24576
DEFAULT_QUANT = "Q4_K_M"
VALID_QUANTS = tuple(QUANT_FILES)

# On a 24 GB L4 (22.49 GiB usable), Q4_K_M active weights (~20.6 GiB) + 32K
# q8_0 KV (~0.33 GiB) + compute buffers (~0.5 GiB) leave ~1.0 GiB headroom.
# Defaulting speculative decoding to `none` guarantees clean startup on L4; set
# `dflash2` (412 MB Q8_0 draft) or `mtp` on L40S (or with IQ2_XXS on L4).
DEFAULT_SPECULATIVE_MODE = "none"
VALID_SPECULATIVE_MODES = ("none", "dflash2", "mtp")
DEFAULT_DFLASH2_QUANT = "Q8_0"
VALID_DFLASH2_QUANTS = tuple(DFLASH2_FILES)

MAX_CONTEXT_LENGTH = 1_048_576
DEFAULT_CONTEXT_LENGTH = 32_768
DEFAULT_KV_CACHE_TYPE = "q8_0"
VALID_KV_CACHE_TYPES = (
    "f16",
    "bf16",
    "f8_e4m3",
    "q8_0",
    "q5_1",
    "q5_0",
    "q4_1",
    "q4_0",
    "iq4_nl",
)
DEFAULT_PARALLEL = 1
DEFAULT_GPU_LAYERS = 999
DEFAULT_ENABLE_VISION = True
# Offload the 861 MB BF16 vision projector to CPU on 24 GB L4 so it consumes
# 0 MiB of VRAM; set QWEN4UNCENSOREDGGUF_MMPROJ_OFFLOAD=1 on 48 GB+ GPUs like L40S.
DEFAULT_MMPROJ_OFFLOAD = False

# --- Sampling & reasoning defaults ------------------------------------------
# Identical to Qwen4's official generation_config.json. Avoid greedy temp=0.0
# during long thinking chains.
DEFAULT_REASONING_EFFORT = "high"
VALID_REASONING_EFFORTS = ("off", "low", "high", "xhigh")

THINKING_SAMPLING: dict[str, float | int] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.0,
}

NON_THINKING_SAMPLING: dict[str, float | int] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
}


class ConfigError(ValueError):
    """Raised when deploy-time `llama-server` parameters are invalid."""


def sampling_defaults(reasoning_effort: str = DEFAULT_REASONING_EFFORT) -> dict[str, float | int]:
    """Return Qwen4's recommended sampling recipe for the chosen reasoning effort."""
    if reasoning_effort not in VALID_REASONING_EFFORTS:
        raise ConfigError(
            f"unknown reasoning_effort {reasoning_effort!r}; "
            f"expected one of {VALID_REASONING_EFFORTS}"
        )
    recipe = NON_THINKING_SAMPLING if reasoning_effort == "off" else THINKING_SAMPLING
    return dict(recipe)


@dataclass(frozen=True)
class LaunchConfig:
    """Validated `llama-server` configuration for Qwen4-35B-A3B-UNCENSORED-GGUF."""

    served_model_name: str = SERVED_MODEL_NAME
    quant: str = DEFAULT_QUANT
    speculative_mode: str = DEFAULT_SPECULATIVE_MODE
    dflash2_quant: str = DEFAULT_DFLASH2_QUANT
    context_length: int = DEFAULT_CONTEXT_LENGTH
    kv_cache_type: str = DEFAULT_KV_CACHE_TYPE
    parallel: int = DEFAULT_PARALLEL
    gpu_layers: int = DEFAULT_GPU_LAYERS
    enable_vision: bool = DEFAULT_ENABLE_VISION
    mmproj_offload: bool = DEFAULT_MMPROJ_OFFLOAD

    def __post_init__(self) -> None:
        if not self.served_model_name.strip():
            raise ConfigError("served_model_name must not be empty")
        if self.quant not in QUANT_FILES:
            raise ConfigError(f"unknown quant {self.quant!r}; expected one of {VALID_QUANTS}")
        if self.speculative_mode not in VALID_SPECULATIVE_MODES:
            raise ConfigError(
                f"unknown speculative_mode {self.speculative_mode!r}; "
                f"expected one of {VALID_SPECULATIVE_MODES}"
            )
        if self.dflash2_quant not in DFLASH2_FILES:
            raise ConfigError(
                f"unknown dflash2_quant {self.dflash2_quant!r}; "
                f"expected one of {VALID_DFLASH2_QUANTS}"
            )
        if not 1024 <= self.context_length <= MAX_CONTEXT_LENGTH:
            raise ConfigError(
                f"context_length must be between 1024 and {MAX_CONTEXT_LENGTH}, "
                f"got {self.context_length}"
            )
        if self.kv_cache_type not in VALID_KV_CACHE_TYPES:
            raise ConfigError(
                f"unknown kv_cache_type {self.kv_cache_type!r}; "
                f"expected one of {VALID_KV_CACHE_TYPES}"
            )
        if self.parallel < 1:
            raise ConfigError(f"parallel must be at least 1, got {self.parallel}")
        if self.gpu_layers < 0:
            raise ConfigError(f"gpu_layers must be non-negative, got {self.gpu_layers}")

    @classmethod
    def from_env(cls, prefix: str = "QWEN4UNCENSOREDGGUF") -> LaunchConfig:
        def value(name: str, default: str) -> str:
            return os.environ.get(f"{prefix}_{name}", default)

        return cls(
            served_model_name=value("SERVED_MODEL", SERVED_MODEL_NAME).strip(),
            quant=value("QUANT", DEFAULT_QUANT).strip().upper(),
            speculative_mode=value("SPECULATIVE_MODE", DEFAULT_SPECULATIVE_MODE).strip().lower(),
            dflash2_quant=value("DFLASH2_QUANT", DEFAULT_DFLASH2_QUANT).strip().upper(),
            context_length=int(value("CONTEXT_LENGTH", str(DEFAULT_CONTEXT_LENGTH))),
            kv_cache_type=value("KV_CACHE_TYPE", DEFAULT_KV_CACHE_TYPE).strip().lower(),
            parallel=int(value("PARALLEL", str(DEFAULT_PARALLEL))),
            gpu_layers=int(value("GPU_LAYERS", str(DEFAULT_GPU_LAYERS))),
            enable_vision=_env_flag(
                f"{prefix}_ENABLE_VISION", "1" if DEFAULT_ENABLE_VISION else "0"
            ),
            mmproj_offload=_env_flag(
                f"{prefix}_MMPROJ_OFFLOAD", "1" if DEFAULT_MMPROJ_OFFLOAD else "0"
            ),
        )


def model_filename(cfg: LaunchConfig) -> str:
    return QUANT_FILES[cfg.quant]


def draft_filename(cfg: LaunchConfig) -> str | None:
    if cfg.speculative_mode == "dflash2":
        return DFLASH2_FILES[cfg.dflash2_quant]
    if cfg.speculative_mode == "mtp":
        return MTP_FILES[cfg.quant]
    return None


def required_model_files(cfg: LaunchConfig) -> tuple[str, ...]:
    """GGUF files that must exist in the Volume before launching `llama-server`."""
    files = [model_filename(cfg)]
    if cfg.enable_vision:
        files.append(MMPROJ_FILE)
    if draft := draft_filename(cfg):
        files.append(draft)
    return tuple(files)


def download_allow_patterns(cfg: LaunchConfig) -> tuple[str, ...]:
    """Selective HF allow-list so we fetch only the active quant (~36 GB, not 250+ GB)."""
    return (*required_model_files(cfg), *LICENSE_FILES)


def build_launch_command(
    model_dir: str,
    cfg: LaunchConfig,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    server_bin: str = DEFAULT_SERVER_BIN,
) -> list[str]:
    """Assemble the `llama-server` argv list (without secrets).

    Load-bearing invariants pinned in `tests/test_config.py`:
    * `--load-mode mmap --lazy-mode on` keeps the 20B Engram/PLE table lazily
      memory-mapped rather than resident in VRAM — the only reason `Q4_K_M`
      fits on a 24 GB L4.
    * `-fa on` is required for quantized KV cache (`-ctk`/`-ctv q8_0`).
    * `--jinja` enables Qwen4's native template (`reasoning_effort` + tool
      calls), and `--reasoning-effort` is deliberately *omitted* at server level
      so per-request `"reasoning_effort": "off"` never conflicts with a server
      default (llama.cpp#33743).
    * `--no-webui` restricts the container to the OpenAI API surface.
    """
    base = model_dir.rstrip("/")
    cmd = [
        server_bin,
        "-m",
        f"{base}/{model_filename(cfg)}",
        "--alias",
        cfg.served_model_name,
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        str(cfg.gpu_layers),
        "-fa",
        "on",
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
        "-c",
        str(cfg.context_length),
        "-ctk",
        cfg.kv_cache_type,
        "-ctv",
        cfg.kv_cache_type,
        "--parallel",
        str(cfg.parallel),
        "--jinja",
        "--reasoning-format",
        "auto",
        "--temp",
        str(THINKING_SAMPLING["temperature"]),
        "--top-p",
        str(THINKING_SAMPLING["top_p"]),
        "--top-k",
        str(THINKING_SAMPLING["top_k"]),
        "--no-warmup",
        "--no-webui",
    ]

    if cfg.enable_vision:
        cmd.extend(["--mmproj", f"{base}/{MMPROJ_FILE}"])
        if not cfg.mmproj_offload:
            cmd.append("--no-mmproj-offload")

    if cfg.speculative_mode == "dflash2":
        cmd.extend(
            [
                "-md",
                f"{base}/{DFLASH2_FILES[cfg.dflash2_quant]}",
                "--spec-type",
                "draft-dflash2",
                # DFlash2 uses block_size=8 (7 draft tokens); llama-server
                # otherwise defaults to 3.
                "--spec-draft-n-max",
                "7",
            ]
        )
    elif cfg.speculative_mode == "mtp":
        cmd.extend(
            [
                "-md",
                f"{base}/{MTP_FILES[cfg.quant]}",
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
            ]
        )

    return cmd
