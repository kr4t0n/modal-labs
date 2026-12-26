"""Offline unit tests for Qwen4-35B-A3B-UNCENSORED-GGUF `llama-server` configuration."""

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
    assert config.REPO_ID == "dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF"
    assert re.fullmatch(r"[0-9a-f]{40}", config.REPO_REVISION)


def test_defaults_are_sized_for_24gb_l4():
    assert config.DEFAULT_GPU == "L4"
    assert config.DEFAULT_QUANT == "Q4_K_M"
    assert config.DEFAULT_CONTEXT_LENGTH == 32_768
    assert config.DEFAULT_KV_CACHE_TYPE == "q8_0"
    assert config.DEFAULT_SPECULATIVE_MODE == "none"
    assert config.DEFAULT_ENABLE_VISION is True
    assert config.DEFAULT_MMPROJ_OFFLOAD is False


def test_default_command_carries_the_verified_l4_lazy_mmap_recipe():
    cmd = config.build_launch_command("/root/models/qwen4-gguf", config.LaunchConfig())

    assert cmd[0] == config.DEFAULT_SERVER_BIN
    assert flag_value(cmd, "-m") == "/root/models/qwen4-gguf/Qwen4-35B-A3B-Q4_K_M.gguf"
    assert flag_value(cmd, "--alias") == config.SERVED_MODEL_NAME
    assert flag_value(cmd, "-ngl") == "999"
    assert flag_value(cmd, "-fa") == "on"
    assert flag_value(cmd, "--load-mode") == "mmap"
    assert flag_value(cmd, "--lazy-mode") == "on"
    assert flag_value(cmd, "-c") == "32768"
    assert flag_value(cmd, "-ctk") == "q8_0"
    assert flag_value(cmd, "-ctv") == "q8_0"
    assert flag_value(cmd, "--parallel") == "1"
    assert "--jinja" in cmd
    # Never hardcode --reasoning-effort on the server CLI (llama.cpp#33743).
    assert "--reasoning-effort" not in cmd
    assert "--no-warmup" in cmd
    assert "--no-webui" in cmd

    # Vision stays enabled on CPU (`--no-mmproj-offload`) to cost 0 MiB VRAM on L4.
    assert flag_value(cmd, "--mmproj") == "/root/models/qwen4-gguf/mmproj-Qwen4-35B-A3B-BF16.gguf"
    assert "--no-mmproj-offload" in cmd

    # No speculative flags in default `none` mode.
    assert "-md" not in cmd
    assert "--spec-type" not in cmd


def test_dflash2_mode_emits_block8_flags_with_n_max_7():
    cfg = config.LaunchConfig(speculative_mode="dflash2", dflash2_quant="Q8_0")
    cmd = config.build_launch_command("/root/models/qwen4-gguf", cfg)

    assert (
        flag_value(cmd, "-md") == "/root/models/qwen4-gguf/dflash2/Qwen4-35B-A3B-Dflash2-Q8_0.gguf"
    )
    assert flag_value(cmd, "--spec-type") == "draft-dflash2"
    assert flag_value(cmd, "--spec-draft-n-max") == "7"


def test_mtp_mode_picks_matching_draft_head_per_quant():
    q4_cmd = config.build_launch_command(
        "/root/models/q", config.LaunchConfig(quant="Q4_K_M", speculative_mode="mtp")
    )
    assert flag_value(q4_cmd, "-md") == "/root/models/q/mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
    assert flag_value(q4_cmd, "--spec-type") == "draft-mtp"
    assert flag_value(q4_cmd, "--spec-draft-n-max") == "3"

    q6_cmd = config.build_launch_command(
        "/root/models/q", config.LaunchConfig(quant="Q6_K", speculative_mode="mtp")
    )
    assert flag_value(q6_cmd, "-md") == "/root/models/q/mtp-Qwen4-35B-A3B-Q8_0.gguf"


def test_vision_toggle_and_gpu_offload_flags():
    gpu_vis = config.build_launch_command(
        "/root/models/q", config.LaunchConfig(enable_vision=True, mmproj_offload=True)
    )
    assert "--mmproj" in gpu_vis
    assert "--no-mmproj-offload" not in gpu_vis

    no_vis = config.build_launch_command("/root/models/q", config.LaunchConfig(enable_vision=False))
    assert "--mmproj" not in no_vis
    assert "--no-mmproj-offload" not in no_vis


def test_download_allow_patterns_stays_selective():
    """Never download all 250+ GB of GGUF variants when only one quant is configured."""
    patterns = config.download_allow_patterns(config.LaunchConfig())
    assert "Qwen4-35B-A3B-Q4_K_M.gguf" in patterns
    assert "mmproj-Qwen4-35B-A3B-BF16.gguf" in patterns
    assert "LICENSE" in patterns
    assert "Qwen4-35B-A3B-Q8_0.gguf" not in patterns
    assert "Qwen4-35B-A3B-Q6_K.gguf" not in patterns
    assert not any(p.startswith("dflash2/") for p in patterns)

    dflash_patterns = config.download_allow_patterns(
        config.LaunchConfig(speculative_mode="dflash2", dflash2_quant="BF16")
    )
    assert "dflash2/Qwen4-35B-A3B-Dflash2-BF16.gguf" in dflash_patterns


def test_env_overrides_are_respected(monkeypatch):
    monkeypatch.setenv("QWEN4UNCENSOREDGGUF_QUANT", "q6_k")
    monkeypatch.setenv("QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE", "dflash2")
    monkeypatch.setenv("QWEN4UNCENSOREDGGUF_DFLASH2_QUANT", "bf16")
    monkeypatch.setenv("QWEN4UNCENSOREDGGUF_CONTEXT_LENGTH", "131072")
    monkeypatch.setenv("QWEN4UNCENSOREDGGUF_KV_CACHE_TYPE", "q4_0")
    monkeypatch.setenv("QWEN4UNCENSOREDGGUF_MMPROJ_OFFLOAD", "1")

    cfg = config.LaunchConfig.from_env("QWEN4UNCENSOREDGGUF")
    assert cfg.quant == "Q6_K"
    assert cfg.speculative_mode == "dflash2"
    assert cfg.dflash2_quant == "BF16"
    assert cfg.context_length == 131072
    assert cfg.kv_cache_type == "q4_0"
    assert cfg.mmproj_offload is True


def test_invalid_launch_config_rejected():
    with pytest.raises(config.ConfigError, match="quant"):
        config.LaunchConfig(quant="Q5_K_M")
    with pytest.raises(config.ConfigError, match="speculative_mode"):
        config.LaunchConfig(speculative_mode="eagle")
    with pytest.raises(config.ConfigError, match="kv_cache_type"):
        config.LaunchConfig(kv_cache_type="int2")
    with pytest.raises(config.ConfigError, match="context_length"):
        config.LaunchConfig(context_length=512)


def test_sampling_defaults_match_qwen4_recipes():
    assert config.sampling_defaults("high") == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
    }
    assert config.sampling_defaults("off") == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
    }
    with pytest.raises(config.ConfigError):
        config.sampling_defaults("medium")
