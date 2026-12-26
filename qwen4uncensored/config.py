"""Qwen4-35B-A3B-UNCENSORED-NVFP4 serving recipe for SGLang.

Pure configuration and command-assembly logic — no Modal imports, so the whole
flag matrix is tested offline before any container starts.

All defaults follow two primary sources:
* The model card (`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`)
* SGLang's official Qwen4-35B-A3B cookbook (RTX PRO 6000 Blackwell NVFP4 +
  DFlash2 recipe)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 30000


def _env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in {"0", "false", "no", ""}


# --- Pinned upstream artifact -----------------------------------------------
REPO_ID = "dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4"
# Pinned commit SHA so upstream re-uploads cannot silently alter weights or
# custom tokenizer code.
REPO_REVISION = "d5c7e9e04dd78be803bea6836f82159aa1dc822e"
MODEL_SUBDIR = "qwen4-35b-a3b-uncensored-nvfp4"
DFLASH2_SUBDIR = "dflash2"
SERVED_MODEL_NAME = "qwen4-35b-a3b-uncensored"

# --- Hardware & runtime defaults --------------------------------------------
# RTX PRO 6000 (96 GB Blackwell) is the price/perf sweet spot on Modal:
# native NVFP4 requires Blackwell, and the ~44 GiB checkpoint (including the
# ~19 GiB FP8 PLE table) plus the 790 MB DFlash2 draft model all stay resident
# in VRAM with ~48 GiB left for KV cache — at less than half the hourly rate of
# a B200. Overridable via QWEN4UNCENSORED_GPU=B200 / B200+ / B300.
DEFAULT_GPU = "RTX-PRO-6000"

DEFAULT_SPECULATIVE_MODE = "dflash2"
VALID_SPECULATIVE_MODES = ("dflash2", "mtp", "none")

# Native max is 1,048,576; 262,144 matches both the model card's verified
# long-context agentic run and a comfortable KV budget on 96 GB VRAM.
MAX_CONTEXT_LENGTH = 1_048_576
DEFAULT_CONTEXT_LENGTH = 262_144

DEFAULT_MEM_FRACTION_STATIC = 0.85
DEFAULT_CHUNKED_PREFILL_SIZE = 8192
DEFAULT_KV_CACHE_DTYPE = "bf16"
DEFAULT_QSA_INDEXER_DTYPE = "fp8_e4m3"
DEFAULT_PLE_OFFLOAD = False

# --- Sampling & reasoning defaults ------------------------------------------
# Taken from the checkpoint's generation_config.json and SGLang's Qwen4
# cookbook §3.3. Avoid greedy temperature=0.0 during long thinking chains.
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

# Files that must exist in the Volume before launching SGLang.
BASE_REQUIRED_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer_config.json",
    "tokenization_qwen4.py",
)
DFLASH2_REQUIRED_FILES = (
    f"{DFLASH2_SUBDIR}/config.json",
    f"{DFLASH2_SUBDIR}/model.safetensors",
)


class ConfigError(ValueError):
    """Raised when deploy-time SGLang parameters are invalid."""


def sampling_defaults(reasoning_effort: str = DEFAULT_REASONING_EFFORT) -> dict[str, float | int]:
    """Return Qwen4's recommended sampling recipe for the chosen reasoning effort."""
    if reasoning_effort not in VALID_REASONING_EFFORTS:
        raise ConfigError(
            f"unknown reasoning_effort {reasoning_effort!r}; "
            f"expected one of {VALID_REASONING_EFFORTS}"
        )
    recipe = NON_THINKING_SAMPLING if reasoning_effort == "off" else THINKING_SAMPLING
    return dict(recipe)


def gpu_count_from_spec(gpu: str) -> int:
    """Parse Modal's `TYPE:N` GPU count suffix (e.g. `B200:2` -> 2, `B200` -> 1)."""
    if ":" not in gpu:
        return 1
    _, _, count_str = gpu.rpartition(":")
    try:
        count = int(count_str)
    except ValueError as exc:
        raise ConfigError(f"invalid GPU count in {gpu!r}") from exc
    if count < 1:
        raise ConfigError(f"GPU count must be at least 1, got {gpu!r}")
    return count


def required_model_files(speculative_mode: str = DEFAULT_SPECULATIVE_MODE) -> tuple[str, ...]:
    if speculative_mode not in VALID_SPECULATIVE_MODES:
        raise ConfigError(
            f"unknown speculative_mode {speculative_mode!r}; "
            f"expected one of {VALID_SPECULATIVE_MODES}"
        )
    if speculative_mode == "dflash2":
        return BASE_REQUIRED_FILES + DFLASH2_REQUIRED_FILES
    return BASE_REQUIRED_FILES


@dataclass(frozen=True)
class LaunchConfig:
    """Validated SGLang server configuration for Qwen4-35B-A3B-UNCENSORED-NVFP4."""

    served_model_name: str = SERVED_MODEL_NAME
    speculative_mode: str = DEFAULT_SPECULATIVE_MODE
    context_length: int = DEFAULT_CONTEXT_LENGTH
    mem_fraction_static: float = DEFAULT_MEM_FRACTION_STATIC
    chunked_prefill_size: int = DEFAULT_CHUNKED_PREFILL_SIZE
    kv_cache_dtype: str = DEFAULT_KV_CACHE_DTYPE
    qsa_indexer_dtype: str = DEFAULT_QSA_INDEXER_DTYPE
    ple_offload: bool = DEFAULT_PLE_OFFLOAD
    tp: int = 1

    def __post_init__(self) -> None:
        if not self.served_model_name.strip():
            raise ConfigError("served_model_name must not be empty")
        if self.speculative_mode not in VALID_SPECULATIVE_MODES:
            raise ConfigError(
                f"unknown speculative_mode {self.speculative_mode!r}; "
                f"expected one of {VALID_SPECULATIVE_MODES}"
            )
        if not 1024 <= self.context_length <= MAX_CONTEXT_LENGTH:
            raise ConfigError(
                f"context_length must be between 1024 and {MAX_CONTEXT_LENGTH}, "
                f"got {self.context_length}"
            )
        if not 0.1 <= self.mem_fraction_static <= 0.98:
            raise ConfigError(
                f"mem_fraction_static must be between 0.1 and 0.98, got {self.mem_fraction_static}"
            )
        if self.chunked_prefill_size < 1 and self.chunked_prefill_size != -1:
            raise ConfigError("chunked_prefill_size must be positive or -1 to disable")
        if self.tp < 1:
            raise ConfigError(f"tp must be at least 1, got {self.tp}")

    @classmethod
    def from_env(cls, prefix: str = "QWEN4UNCENSORED", *, gpu: str = DEFAULT_GPU) -> LaunchConfig:
        def value(name: str, default: str) -> str:
            return os.environ.get(f"{prefix}_{name}", default)

        default_tp = str(gpu_count_from_spec(gpu))
        return cls(
            served_model_name=value("SERVED_MODEL", SERVED_MODEL_NAME).strip(),
            speculative_mode=value("SPECULATIVE_MODE", DEFAULT_SPECULATIVE_MODE).strip().lower(),
            context_length=int(value("CONTEXT_LENGTH", str(DEFAULT_CONTEXT_LENGTH))),
            mem_fraction_static=float(
                value("MEM_FRACTION_STATIC", str(DEFAULT_MEM_FRACTION_STATIC))
            ),
            chunked_prefill_size=int(
                value("CHUNKED_PREFILL_SIZE", str(DEFAULT_CHUNKED_PREFILL_SIZE))
            ),
            kv_cache_dtype=value("KV_CACHE_DTYPE", DEFAULT_KV_CACHE_DTYPE).strip(),
            qsa_indexer_dtype=value("QSA_INDEXER_DTYPE", DEFAULT_QSA_INDEXER_DTYPE).strip(),
            ple_offload=_env_flag(f"{prefix}_PLE_OFFLOAD", "1" if DEFAULT_PLE_OFFLOAD else "0"),
            tp=int(value("TP", default_tp)),
        )


def build_launch_command(
    model_dir: str,
    cfg: LaunchConfig,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    python_executable: str = "python3",
) -> list[str]:
    """Assemble the `sglang.launch_server` argv list (without secrets).

    Three invariants are load-bearing and pinned in tests:
    * `--trust-remote-code` is mandatory for the native `Qwen4Tokenizer`; the
      compatibility Jinja template produces different token IDs.
    * `--quantization` is deliberately *omitted*: SGLang auto-resolves ModelOpt
      NVFP4 + FP8 PLE exports to `modelopt_mixed`.
    * `--reasoning-parser qwen4` and `--tool-call-parser qwen4` keep special
      tokens intact so `</think>` is never stripped and Qwen4's native XML tool
      calls parse cleanly.
    """
    cmd = [
        python_executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_dir,
        "--served-model-name",
        cfg.served_model_name,
        "--host",
        host,
        "--port",
        str(port),
        "--trust-remote-code",
        "--tp",
        str(cfg.tp),
        "--context-length",
        str(cfg.context_length),
        "--kv-cache-dtype",
        cfg.kv_cache_dtype,
        "--mem-fraction-static",
        str(cfg.mem_fraction_static),
        "--chunked-prefill-size",
        str(cfg.chunked_prefill_size),
        "--linear-attn-prefill-backend",
        "flashinfer",
        "--linear-attn-decode-backend",
        "flashinfer",
        "--mamba-ssm-dtype",
        "bfloat16",
        "--ple-offload-embedding" if cfg.ple_offload else "--no-ple-offload-embedding",
        "--reasoning-parser",
        "qwen4",
        "--tool-call-parser",
        "qwen4",
    ]

    if cfg.qsa_indexer_dtype:
        cmd.extend(["--qsa-indexer-dtype", cfg.qsa_indexer_dtype])

    if cfg.speculative_mode == "dflash2":
        cmd.extend(
            [
                "--speculative-algorithm",
                "DFLASH",
                "--speculative-draft-model-path",
                f"{model_dir.rstrip('/')}/{DFLASH2_SUBDIR}",
                "--speculative-dflash-block-size",
                "8",
                "--speculative-draft-kv-cache-dtype",
                "bf16",
                "--speculative-use-block-verification",
            ]
        )
    elif cfg.speculative_mode == "mtp":
        cmd.extend(
            [
                "--speculative-algorithm",
                "NEXTN",
                "--speculative-num-steps",
                "3",
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                "4",
            ]
        )

    return cmd
