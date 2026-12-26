"""Qwen4-35B-A3B-UNCENSORED-NVFP4 LLM/VLM node via a Modal OpenAI endpoint."""

from __future__ import annotations

import time
from typing import Any

from ._runtime import (
    endpoint,
    endpoint_inputs,
    from_tensor,
    post_openai,
)

ENV_URL = "QWEN4UNCENSORED_MODAL_URL"
CATEGORY = "Qwen4 Uncensored (Modal)"

# Hand-maintained mirror of qwen4uncensored/config.py (this package runs
# standalone inside the user's ComfyUI). tests/test_node_runtime.py asserts
# these stay identical to the service's config.
DEFAULT_MODEL = "qwen4-35b-a3b-uncensored"
REASONING_EFFORTS = ["high", "low", "off", "xhigh"]

THINKING_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.0,
}
NON_THINKING_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
}
MAX_IMAGES = 4


class Qwen4UncensoredModal:
    """Chat, prompt expansion, or image captioning on the Modal Qwen4 LLM."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Expand this into a detailed photographic prompt: a rainy neon alley in Kyoto at midnight.",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Optional system instructions (e.g. 'Output only the final image prompt.').",
                    },
                ),
                "reasoning_effort": (
                    REASONING_EFFORTS,
                    {
                        "default": "high",
                        "tooltip": "Thinking depth. 'off' disables thinking and uses Qwen4's non-thinking sampling recipe.",
                    },
                ),
                "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 32768}),
                "override_sampling": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Off applies Qwen4's recommended sampling for the "
                            "chosen reasoning_effort (1.0/0.95/0.0 when thinking, "
                            "0.7/0.8/1.5 when off)."
                        ),
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 20, "min": 1, "max": 200}),
                "presence_penalty": (
                    "FLOAT",
                    {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05},
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0x7FFFFFFF,
                        "control_after_generate": True,
                        "tooltip": "0 leaves sampling unseeded; any positive value is forwarded as OpenAI seed.",
                    },
                ),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional image(s) for vision captioning or analysis "
                            "(up to 4 frames). Leave unconnected for text-only."
                        ),
                    },
                ),
                "model": (
                    "STRING",
                    {
                        "default": DEFAULT_MODEL,
                        "tooltip": "Model id advertised on /v1/models.",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Overrides OPENAI_API_KEY. Leave blank to keep keys out of saved workflows.",
                    },
                ),
                **endpoint_inputs(ENV_URL),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "reasoning", "info")
    FUNCTION = "generate"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Run Qwen4-35B-A3B-UNCENSORED-NVFP4 on Modal via its OpenAI-compatible API. "
        "Supports text generation, reasoning, and optional vision inputs."
    )

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        reasoning_effort: str,
        max_tokens: int,
        override_sampling: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        seed: int = 0,
        image=None,
        model: str = DEFAULT_MODEL,
        api_key: str = "",
        endpoint: str = "",
        timeout_s: float = 900.0,
        unique_id: str | None = None,
    ):
        url = _endpoint_url(endpoint)
        messages: list[dict[str, Any]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})

        if image is not None and len(image):
            encoded = from_tensor(image[:MAX_IMAGES])
            parts: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                for b64 in encoded
            ]
            parts.append({"type": "text", "text": prompt})
            messages.append({"role": "user", "content": parts})
        else:
            messages.append({"role": "user", "content": prompt})

        sampling = (
            {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "presence_penalty": presence_penalty,
            }
            if override_sampling
            else dict(NON_THINKING_SAMPLING if reasoning_effort == "off" else THINKING_SAMPLING)
        )

        payload: dict[str, Any] = {
            "model": model.strip() or DEFAULT_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            **sampling,
        }
        if seed > 0:
            payload["seed"] = seed

        started = time.monotonic()
        result = post_openai(
            url,
            "/v1/chat/completions",
            payload,
            timeout_s,
            api_key=api_key,
        )
        elapsed = round(time.monotonic() - started, 2)

        choice = (result.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        usage = result.get("usage") or {}
        finish = choice.get("finish_reason") or "unknown"
        info = (
            f"model={result.get('model', payload['model'])} "
            f"effort={reasoning_effort} finish={finish} "
            f"tokens={usage.get('prompt_tokens', '?')}+{usage.get('completion_tokens', '?')} "
            f"in {elapsed}s"
        )
        return (text, reasoning, info)


def _endpoint_url(override: str) -> str:
    """The widget arg shadows the imported `endpoint`, hence the indirection."""
    return endpoint(override, ENV_URL, service_kind="llm")


NODE_CLASS_MAPPINGS = {"Qwen4UncensoredModal": Qwen4UncensoredModal}

NODE_DISPLAY_NAME_MAPPINGS = {"Qwen4UncensoredModal": "Qwen4 35B Uncensored (Modal)"}
