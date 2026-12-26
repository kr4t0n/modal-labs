"""Checks on the Modal app definition that need no Modal credentials."""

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
    assert app.APP_NAME == "qwen4uncensored-llm"
    assert app.app.name == app.APP_NAME


def test_model_repo_matches_config_and_is_ungated():
    assert app.MODEL_REPO.repo_id == config.REPO_ID
    assert app.MODEL_REPO.revision == config.REPO_REVISION
    assert app.MODEL_REPO.destination == config.MODEL_SUBDIR
    assert app.MODEL_REPO.gated is False


def test_defaults_use_rtx_pro_6000_dflash2_and_openai_bearer_auth():
    assert app.SETTINGS.gpu == "RTX-PRO-6000"
    assert app.SETTINGS.require_api_key is True
    assert app.SETTINGS.require_proxy_auth is False
    assert app.SETTINGS.api_key_secret == service.DEFAULT_API_KEY_SECRET
    assert app.LAUNCH.speculative_mode == "dflash2"
    assert "dflash2/model.safetensors" in app.REQUIRED_FILES


def test_serving_secrets_attached_when_api_key_required():
    assert len(app._SERVING_SECRETS) == 1
