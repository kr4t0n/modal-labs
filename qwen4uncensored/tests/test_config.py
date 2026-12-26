"""Offline unit tests for Qwen4-35B-A3B-UNCENSORED-NVFP4 SGLang configuration."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _shared in ("config", "app"):
    sys.modules.pop(_shared, None)

import config  # noqa: E402


def flag_value(cmd: list[str], flag: str) -> str:
    idx = cmd.index(flag)
    return cmd[idx + 1]


def test_suite_imported_this_projects_config():
    """Guards the cross-project module-name collision."""
    assert Path(config.__file__).resolve().parent == Path(__file__).resolve().parents[1]


def test_config_has_no_modal_dependency():
    """Pure config/CLI modules must be importable outside a Modal environment."""
    source = Path(config.__file__).read_text(encoding="utf-8")
    assert "import modal" not in source
    assert "llm_modal.service" not in source


def test_upstream_repo_is_pinned_to_a_full_commit_sha():
    assert config.REPO_ID == "dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4"
    assert re.fullmatch(r"[0-9a-f]{40}", config.REPO_REVISION)


def test_default_gpu_is_blackwell_price_perf_pick():
    assert config.DEFAULT_GPU == "RTX-PRO-6000"


def test_default_command_carries_the_verified_qwen4_dflash2_recipe():
    cmd = config.build_launch_command("/root/models/qwen4", config.LaunchConfig())

    assert flag_value(cmd, "--model-path") == "/root/models/qwen4"
    assert flag_value(cmd, "--served-model-name") == config.SERVED_MODEL_NAME
    assert "--trust-remote-code" in cmd
    # ModelOpt MIXED_PRECISION is auto-resolved; passing --quantization breaks loading.
    assert "--quantization" not in cmd

    assert flag_value(cmd, "--context-length") == str(config.DEFAULT_CONTEXT_LENGTH)
    assert flag_value(cmd, "--kv-cache-dtype") == "bf16"
    assert flag_value(cmd, "--mem-fraction-static") == "0.85"
    assert flag_value(cmd, "--chunked-prefill-size") == "8192"
    assert flag_value(cmd, "--qsa-indexer-dtype") == "fp8_e4m3"
    assert flag_value(cmd, "--linear-attn-prefill-backend") == "flashinfer"
    assert flag_value(cmd, "--linear-attn-decode-backend") == "flashinfer"
    assert flag_value(cmd, "--mamba-ssm-dtype") == "bfloat16"
    assert "--no-ple-offload-embedding" in cmd
    assert "--ple-offload-embedding" not in cmd

    # Dedicated Qwen4 parsers keep </think> intact and parse native XML tools.
    assert flag_value(cmd, "--reasoning-parser") == "qwen4"
    assert flag_value(cmd, "--tool-call-parser") == "qwen4"

    # Bundled DFlash2 block-8 speculative decoding is the default.
    assert flag_value(cmd, "--speculative-algorithm") == "DFLASH"
    assert flag_value(cmd, "--speculative-draft-model-path") == "/root/models/qwen4/dflash2"
    assert flag_value(cmd, "--speculative-dflash-block-size") == "8"
    assert flag_value(cmd, "--speculative-draft-kv-cache-dtype") == "bf16"
    assert "--speculative-use-block-verification" in cmd
    # Never mix DFLASH with NEXTN draft-token flags.
    assert "--speculative-num-draft-tokens" not in cmd


def test_mtp_mode_emits_nextn_flags_without_dflash_draft_path():
    cfg = config.LaunchConfig(speculative_mode="mtp")
    cmd = config.build_launch_command("/root/models/qwen4", cfg)

    assert flag_value(cmd, "--speculative-algorithm") == "NEXTN"
    assert flag_value(cmd, "--speculative-num-steps") == "3"
    assert flag_value(cmd, "--speculative-eagle-topk") == "1"
    assert flag_value(cmd, "--speculative-num-draft-tokens") == "4"
    assert "--speculative-draft-model-path" not in cmd
    assert "--speculative-dflash-block-size" not in cmd


def test_none_speculative_mode_omits_all_speculative_flags():
    cfg = config.LaunchConfig(speculative_mode="none")
    cmd = config.build_launch_command("/root/models/qwen4", cfg)
    assert not any(arg.startswith("--speculative") for arg in cmd)


def test_ple_offload_flag_switches_cleanly():
    cfg = config.LaunchConfig(ple_offload=True)
    cmd = config.build_launch_command("/root/models/qwen4", cfg)
    assert "--ple-offload-embedding" in cmd
    assert "--no-ple-offload-embedding" not in cmd


def test_env_overrides_are_respected_and_tp_follows_gpu_count(monkeypatch):
    monkeypatch.setenv("QWEN4UNCENSORED_SPECULATIVE_MODE", "mtp")
    monkeypatch.setenv("QWEN4UNCENSORED_CONTEXT_LENGTH", "524288")
    monkeypatch.setenv("QWEN4UNCENSORED_PLE_OFFLOAD", "1")
    monkeypatch.delenv("QWEN4UNCENSORED_TP", raising=False)

    cfg = config.LaunchConfig.from_env("QWEN4UNCENSORED", gpu="B200:2")
    assert cfg.speculative_mode == "mtp"
    assert cfg.context_length == 524288
    assert cfg.ple_offload is True
    assert cfg.tp == 2


@pytest.mark.parametrize(
    ("spec", "expected"),
    [("RTX-PRO-6000", 1), ("B200:2", 2), ("B300:4", 4)],
)
def test_gpu_count_from_spec(spec, expected):
    assert config.gpu_count_from_spec(spec) == expected


@pytest.mark.parametrize("bad", ["B200:0", "B200:abc"])
def test_invalid_gpu_count_rejected(bad):
    with pytest.raises(config.ConfigError):
        config.gpu_count_from_spec(bad)


def test_invalid_launch_config_rejected():
    with pytest.raises(config.ConfigError, match="speculative_mode"):
        config.LaunchConfig(speculative_mode="bogus")
    with pytest.raises(config.ConfigError, match="context_length"):
        config.LaunchConfig(context_length=2_000_000)
    with pytest.raises(config.ConfigError, match="mem_fraction_static"):
        config.LaunchConfig(mem_fraction_static=1.2)


def test_required_files_include_dflash2_when_enabled():
    dflash = config.required_model_files("dflash2")
    mtp = config.required_model_files("mtp")
    assert "dflash2/model.safetensors" in dflash
    assert "dflash2/config.json" in dflash
    assert "dflash2/model.safetensors" not in mtp
    assert "tokenization_qwen4.py" in mtp


def test_sampling_defaults_match_qwen4_thinking_and_non_thinking_recipes():
    thinking = config.sampling_defaults("high")
    non_thinking = config.sampling_defaults("off")
    assert thinking == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
    assert non_thinking == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    with pytest.raises(config.ConfigError):
        config.sampling_defaults("turbo")
