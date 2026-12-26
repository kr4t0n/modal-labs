"""Shared CLI plumbing for OpenAI-compatible LLM deployments on Modal.

Mirrors `comfyui_modal/cli.py`: URL derivation from `MODAL_WORKSPACE`, clean
HTTP error handling, health/models checks, and OpenAI Chat Completions helpers
(including multimodal images, reasoning effort, and SSE streaming).
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import requests

# Every LLM service names its Modal app `<slug>-llm`, its web class lowercased
# `<slug>`, and its CLI/node variable `<SLUG>_MODAL_URL`. Asserted in
# `tests/test_endpoint_convention.py` so workspace derivation never drifts.
MODAL_URL_SUFFIX = "_MODAL_URL"
WORKSPACE_VAR = "MODAL_WORKSPACE"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
FALLBACK_API_KEY_ENV = "LLM_API_KEY"


def derive_url(env_var: str, workspace: str) -> str:
    """The deployed URL an LLM service gets, derived from `MODAL_WORKSPACE`."""
    if not env_var.endswith(MODAL_URL_SUFFIX):
        raise ValueError(f"cannot derive a URL from {env_var!r}")
    slug = env_var[: -len(MODAL_URL_SUFFIX)].lower()
    return f"https://{workspace}--{slug}-llm-{slug}-web.modal.run"


def endpoint(override: str | None, env_var: str) -> str:
    url = (override or os.environ.get(env_var, "")).strip().rstrip("/")
    workspace = os.environ.get(WORKSPACE_VAR, "").strip()
    if not url and workspace and env_var.endswith(MODAL_URL_SUFFIX):
        url = derive_url(env_var, workspace)
    if not url:
        sys.exit(f"set {env_var} or {WORKSPACE_VAR}, or pass --url")
    return url


def auth_headers(
    api_key: str | None = None,
    *,
    api_key_env: str = DEFAULT_API_KEY_ENV,
) -> dict[str, str]:
    """Build OpenAI Bearer auth headers, plus Modal Proxy Auth when configured."""
    result: dict[str, str] = {}
    resolved = (
        api_key or os.environ.get(api_key_env, "") or os.environ.get(FALLBACK_API_KEY_ENV, "")
    ).strip()
    if resolved:
        result["Authorization"] = f"Bearer {resolved}"

    key, secret = os.environ.get("MODAL_KEY"), os.environ.get("MODAL_SECRET")
    if key and secret:
        result["Modal-Key"] = key
        result["Modal-Secret"] = secret
    return result


def check(response: requests.Response) -> requests.Response:
    if response.status_code >= 400:
        sys.exit(f"HTTP {response.status_code}: {response.text[:4000]}")
    return response


def encode_image_data_url(path: Path) -> str:
    """Read a local image file and return an OpenAI `image_url` data URI."""
    mime, _ = mimetypes.guess_type(path.name)
    mime = mime or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_chat_payload(
    *,
    model: str,
    prompt: str,
    system_prompt: str = "",
    image_data_urls: Sequence[str] = (),
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    """Build an OpenAI `/v1/chat/completions` request body."""
    messages: list[dict[str, Any]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})

    if image_data_urls:
        parts: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": url}} for url in image_data_urls
        ]
        parts.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if seed is not None:
        payload["seed"] = seed
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if preserve_thinking is not None:
        payload["chat_template_kwargs"] = {"preserve_thinking": preserve_thinking}
    return payload


def cmd_health(url: str, *, api_key: str | None = None, timeout: float = 600.0) -> None:
    response = check(requests.get(f"{url}/health", headers=auth_headers(api_key), timeout=timeout))
    print(f"OK ({response.status_code}) {url}/health")


def cmd_models(url: str, *, api_key: str | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = check(
        requests.get(f"{url}/v1/models", headers=auth_headers(api_key), timeout=timeout)
    ).json()
    print(json.dumps(data, indent=2))
    return data


def cmd_validate(
    url: str, expected_model: str, *, api_key: str | None = None, timeout: float = 600.0
) -> None:
    """Confirm `/health` is 200 and `/v1/models` advertises the expected model."""
    headers = auth_headers(api_key)
    check(requests.get(f"{url}/health", headers=headers, timeout=timeout))
    body = check(requests.get(f"{url}/v1/models", headers=headers, timeout=timeout)).json()
    ids = [entry.get("id") for entry in body.get("data", [])]
    if expected_model not in ids:
        sys.exit(f"FAIL model {expected_model!r} not in deployed /v1/models: {ids}")
    print(f"OK — /health 200 and /v1/models serves {expected_model!r}")


def cmd_chat(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 900.0,
    show_reasoning: bool = False,
) -> dict[str, Any] | None:
    """POST `/v1/chat/completions`, printing either streamed deltas or the final answer."""
    headers = auth_headers(api_key)
    if payload.get("stream"):
        with requests.post(
            f"{url}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=timeout,
            stream=True,
        ) as response:
            check(response)
            in_reasoning = False
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                chunk_str = raw_line[len("data:") :].strip()
                if chunk_str == "[DONE]":
                    break
                chunk = json.loads(chunk_str)
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                reasoning_piece = delta.get("reasoning_content")
                if reasoning_piece and show_reasoning:
                    if not in_reasoning:
                        print("<thinking>", flush=True)
                        in_reasoning = True
                    print(reasoning_piece, end="", flush=True)
                content_piece = delta.get("content")
                if content_piece:
                    if in_reasoning:
                        print("\n</thinking>\n", flush=True)
                        in_reasoning = False
                    print(content_piece, end="", flush=True)
            print()
        return None

    result = check(
        requests.post(f"{url}/v1/chat/completions", json=payload, headers=headers, timeout=timeout)
    ).json()
    message = (result.get("choices") or [{}])[0].get("message") or {}
    reasoning = message.get("reasoning_content")
    if show_reasoning and reasoning:
        print(f"<thinking>\n{reasoning}\n</thinking>\n")
    print(message.get("content") or "")
    return result


def build_parser(description: str, env_var: str):
    """A parser carrying --url, --api-key, and health/models/validate subcommands."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", help=f"defaults to ${env_var} or ${WORKSPACE_VAR}")
    parser.add_argument("--api-key", help=f"OpenAI Bearer key; defaults to ${DEFAULT_API_KEY_ENV}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("health", "ping /health on the deployment"),
        ("models", "list models from /v1/models"),
        ("validate", "check /health and /v1/models against expectations"),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument(
            "--timeout",
            type=float,
            default=600.0,
            help="request timeout in seconds (allows for cold container startup)",
        )
    return parser, subparsers
