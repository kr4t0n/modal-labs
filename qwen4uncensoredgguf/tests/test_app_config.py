"""Checks on the `qwen4uncensoredgguf` Modal app definition that need no Modal credentials."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _shared in ("config", "app"):
    sys.modules.pop(_shared, None)

import app  # noqa: E402
import config  # noqa: E402
from llm_modal import service  # noqa: E402


def test_app_name_and_volume_are_distinct():
    assert app.APP_NAME == "qwen4uncensoredgguf-llm"
    assert app.app.name == app.APP_NAME


def test_model_repo_matches_config_and_uses_selective_allow_patterns():
    assert app.MODEL_REPO.repo_id == config.REPO_ID
    assert app.MODEL_REPO.revision == config.REPO_REVISION
    assert app.MODEL_REPO.destination == config.MODEL_SUBDIR
    assert app.MODEL_REPO.gated is False
    assert "Qwen4-35B-A3B-Q4_K_M.gguf" in app.MODEL_REPO.allow_patterns
    assert "Qwen4-35B-A3B-Q8_0.gguf" not in app.MODEL_REPO.allow_patterns


def test_defaults_use_l4_q4km_and_shared_openai_bearer_auth():
    assert app.SETTINGS.gpu == "L4"
    assert app.SETTINGS.scaledown_window == 180
    assert app.SETTINGS.require_api_key is True
    assert app.SETTINGS.require_proxy_auth is False
    assert app.SETTINGS.api_key_secret == service.DEFAULT_API_KEY_SECRET
    assert app.LAUNCH.quant == "Q4_K_M"
    assert app.MEMORY_MB == config.DEFAULT_MEMORY_MB
    assert "Qwen4-35B-A3B-Q4_K_M.gguf" in app.REQUIRED_FILES
    assert "mmproj-Qwen4-35B-A3B-BF16.gguf" in app.REQUIRED_FILES


def test_serving_secrets_attached_when_api_key_required():
    assert len(app._SERVING_SECRETS) == 1
