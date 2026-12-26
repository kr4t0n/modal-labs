"""A stub OpenAI-compatible SGLang server for offline testing.

Mirrors SGLang's real authentication contract: `/health` is reachable without a
token, while `/v1/models` and `/v1/chat/completions` require `Authorization:
Bearer <api_key>` whenever an API key is configured.
"""

from __future__ import annotations

import secrets
from typing import Any

from fastapi import FastAPI, HTTPException, Request


def make_stub_sglang(
    served_model: str, *, expected_api_key: str | None = None
) -> tuple[FastAPI, dict[str, Any]]:
    """Return a fake SGLang OpenAI server plus a dict recording received calls."""
    stub = FastAPI()
    state: dict[str, Any] = {"requests": [], "headers": []}

    def _require_auth(request: Request) -> None:
        if expected_api_key is None:
            return
        auth = request.headers.get("authorization", "")
        expected = f"Bearer {expected_api_key}"
        if not secrets.compare_digest(auth, expected):
            raise HTTPException(401, "Invalid API key")

    @stub.get("/health")
    async def health():
        # Unauthenticated by design in SGLang.
        return {"status": "ok"}

    @stub.get("/v1/models")
    async def models(request: Request):
        _require_auth(request)
        return {"object": "list", "data": [{"id": served_model, "object": "model"}]}

    @stub.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        _require_auth(request)
        body = await request.json()
        state["requests"].append(body)
        state["headers"].append(dict(request.headers))
        reasoning_off = body.get("reasoning_effort") == "off"
        return {
            "id": "chatcmpl-stub",
            "object": "chat.completion",
            "model": body.get("model", served_model),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "stub answer",
                        "reasoning_content": None if reasoning_off else "stub thought",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
        }

    return stub, state
