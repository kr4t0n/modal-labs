"""Tests for the shared `llm_modal` package (service, weights, CLI, stub)."""

from __future__ import annotations

import base64
import re
from pathlib import Path

import httpx
import pytest

from llm_modal import cli, service, weights
from llm_modal.testing import make_stub_sglang

# --- Settings & fail-closed auth --------------------------------------------


def test_settings_defaults_and_env_overrides(monkeypatch):
    for key in (
        "DEMO_GPU",
        "DEMO_REQUIRE_API_KEY",
        "DEMO_REQUIRE_PROXY_AUTH",
        "DEMO_MAX_CONTAINERS",
        "DEMO_CONCURRENT_INPUTS",
    ):
        monkeypatch.delenv(key, raising=False)

    defaults = service.Settings.from_env("DEMO", gpu="RTX-PRO-6000")
    assert defaults.gpu == "RTX-PRO-6000"
    assert defaults.require_api_key is True
    assert defaults.require_proxy_auth is False
    assert defaults.max_containers == 1
    assert defaults.concurrent_inputs == 32

    monkeypatch.setenv("DEMO_GPU", "B200")
    monkeypatch.setenv("DEMO_REQUIRE_API_KEY", "0")
    monkeypatch.setenv("DEMO_REQUIRE_PROXY_AUTH", "1")
    monkeypatch.setenv("DEMO_MAX_CONTAINERS", "3")
    custom = service.Settings.from_env("DEMO", gpu="RTX-PRO-6000")
    assert (
        custom.gpu,
        custom.require_api_key,
        custom.require_proxy_auth,
        custom.max_containers,
    ) == (
        "B200",
        False,
        True,
        3,
    )


def test_resolve_api_key_fails_closed_when_required(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        service.resolve_api_key(require_api_key=True)

    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        service.resolve_api_key(require_api_key=True)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-123")
    assert service.resolve_api_key(require_api_key=True) == "sk-secret-123"
    assert service.resolve_api_key(require_api_key=False) is None


def test_redact_command_masks_both_flag_spellings():
    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--api-key",
        "sk-top-secret",
        "--admin-api-key=adm-secret",
        "--port",
        "30000",
    ]
    redacted = service.redact_command(cmd)
    assert "sk-top-secret" not in redacted
    assert "adm-secret" not in " ".join(redacted)
    assert redacted == [
        "python3",
        "-m",
        "sglang.launch_server",
        "--api-key",
        "***",
        "--admin-api-key=***",
        "--port",
        "30000",
    ]


def test_assert_snapshot_present_names_missing_files(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match=re.escape("dflash2/model.safetensors")):
        service.assert_snapshot_present(str(tmp_path), ("config.json", "dflash2/model.safetensors"))


def test_launch_sglang_injects_api_key_and_ephemeral_admin_key(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    recorded: dict = {}

    class FakeProc:
        pass

    def fake_popen(cmd, *, env):
        recorded["cmd"] = cmd
        recorded["env"] = env
        return FakeProc()

    monkeypatch.setattr(service.subprocess, "Popen", fake_popen)
    service.launch_sglang(
        ["python3", "-m", "sglang.launch_server"],
        model_dir=str(tmp_path),
        required_files=("config.json",),
        api_key="sk-inference-key",
    )

    assert recorded["cmd"][-2:] == ["--api-key", "sk-inference-key"]
    admin = recorded["env"].get("SGLANG_ADMIN_API_KEY", "")
    assert len(admin) >= 20
    assert admin != "sk-inference-key"


def test_build_image_opts_into_modern_image_builder_by_default(monkeypatch):
    monkeypatch.delenv("MODAL_IMAGE_BUILDER_VERSION", raising=False)
    service.build_image(["llm_modal"])
    assert service.os.environ["MODAL_IMAGE_BUILDER_VERSION"] == service.MIN_IMAGE_BUILDER_VERSION

    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2026.10")
    service.build_image(["llm_modal"])
    assert service.os.environ["MODAL_IMAGE_BUILDER_VERSION"] == "2026.10"


def test_build_llama_cpp_image_opts_into_modern_image_builder(monkeypatch):
    monkeypatch.delenv("MODAL_IMAGE_BUILDER_VERSION", raising=False)
    service.build_llama_cpp_image(["llm_modal"])
    assert service.os.environ["MODAL_IMAGE_BUILDER_VERSION"] == service.MIN_IMAGE_BUILDER_VERSION


def test_launch_llama_server_appends_api_key_and_verifies_files(tmp_path, monkeypatch):
    (tmp_path / "model.gguf").write_text("gguf", encoding="utf-8")
    recorded: dict = {}

    class FakeProc:
        pass

    def fake_popen(cmd):
        recorded["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr(service.subprocess, "Popen", fake_popen)
    service.launch_llama_server(
        ["/app/llama-server", "-m", str(tmp_path / "model.gguf")],
        model_dir=str(tmp_path),
        required_files=("model.gguf",),
        api_key="sk-llama-key",
    )
    assert recorded["cmd"][-2:] == ["--api-key", "sk-llama-key"]


# --- Weight snapshots -------------------------------------------------------


def test_download_repo_is_idempotent_by_revision(tmp_path, monkeypatch):
    import sys
    import types

    calls: list[dict] = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        dest = Path(kwargs["local_dir"])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text("{}", encoding="utf-8")
        return str(dest)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = fake_snapshot_download
    fake_errors = types.ModuleType("huggingface_hub.errors")
    fake_errors.GatedRepoError = type("GatedRepoError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", fake_errors)

    repo_v1 = weights.HuggingFaceRepo("org/model", "a" * 40, "model")
    path = weights.download_repo(repo_v1, str(tmp_path), required_files=("config.json",))
    assert len(calls) == 1
    assert (Path(path) / weights.REVISION_MARKER).read_text(encoding="utf-8").strip() == "a" * 40

    # Same revision skips download.
    weights.download_repo(repo_v1, str(tmp_path), required_files=("config.json",))
    assert len(calls) == 1

    # Bumping the pinned revision triggers a fresh fetch.
    repo_v2 = weights.HuggingFaceRepo("org/model", "b" * 40, "model")
    weights.download_repo(repo_v2, str(tmp_path), required_files=("config.json",))
    assert len(calls) == 2
    assert (Path(path) / weights.REVISION_MARKER).read_text(encoding="utf-8").strip() == "b" * 40


# --- CLI & OpenAI contract against stub SGLang ------------------------------


def test_cli_auth_headers_and_chat_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.delenv("MODAL_KEY", raising=False)
    monkeypatch.delenv("MODAL_SECRET", raising=False)
    assert cli.auth_headers() == {"Authorization": "Bearer sk-env"}
    assert cli.auth_headers("sk-cli") == {"Authorization": "Bearer sk-cli"}

    img = tmp_path / "sample.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    data_url = cli.encode_image_data_url(img)
    assert data_url == "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()

    payload = cli.build_chat_payload(
        model="demo-model",
        prompt="describe",
        system_prompt="sys",
        image_data_urls=[data_url],
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        presence_penalty=0.0,
        max_tokens=256,
        reasoning_effort="high",
    )
    assert payload["model"] == "demo-model"
    assert payload["messages"][0] == {"role": "system", "content": "sys"}
    assert payload["messages"][1]["content"][0]["image_url"]["url"] == data_url
    assert payload["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_stub_sglang_enforces_bearer_auth_and_keeps_health_public():
    stub, state = make_stub_sglang("qwen4-35b-a3b-uncensored", expected_api_key="sk-test")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=stub), base_url="http://sglang"
    ) as client:
        # /health is unauthenticated in SGLang.
        assert (await client.get("/health")).status_code == 200
        # OpenAI routes require Authorization: Bearer.
        assert (await client.get("/v1/models")).status_code == 401
        assert (
            await client.post(
                "/v1/chat/completions",
                json=cli.build_chat_payload(model="qwen4-35b-a3b-uncensored", prompt="hi"),
            )
        ).status_code == 401

        auth = {"Authorization": "Bearer sk-test"}
        models = await client.get("/v1/models", headers=auth)
        assert models.status_code == 200
        assert models.json()["data"][0]["id"] == "qwen4-35b-a3b-uncensored"

        reply = await client.post(
            "/v1/chat/completions",
            headers=auth,
            json=cli.build_chat_payload(
                model="qwen4-35b-a3b-uncensored", prompt="hi", reasoning_effort="high"
            ),
        )
        assert reply.status_code == 200
        msg = reply.json()["choices"][0]["message"]
        assert msg["content"] == "stub answer"
        assert msg["reasoning_content"] == "stub thought"
        assert len(state["requests"]) == 1
