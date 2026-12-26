"""Qwen4-35B-A3B-UNCENSORED-GGUF LLM/VLM node via a Modal `llama-server` endpoint."""

from __future__ import annotations

from typing import Any

from ._runtime import endpoint, endpoint_inputs
from .nodes_qwen4uncensored import (
    NON_THINKING_SAMPLING,
    REASONING_EFFORTS,
    THINKING_SAMPLING,
    Qwen4UncensoredModal,
)

ENV_URL = "QWEN4UNCENSOREDGGUF_MODAL_URL"
CATEGORY = "Qwen4 Uncensored GGUF (Modal)"
# Hand-maintained mirror of qwen4uncensoredgguf/config.py; pinned by tests/test_node_runtime.py.
DEFAULT_MODEL = "qwen4-35b-a3b-uncensored-gguf"


class Qwen4UncensoredGgufModal(Qwen4UncensoredModal):
    """Budget L4 GGUF sibling to `Qwen4UncensoredModal` (same OpenAI contract)."""

    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Run Qwen4-35B-A3B-UNCENSORED-GGUF on Modal (llama-server on L4) via its "
        "OpenAI-compatible API. Supports text generation, reasoning, and optional vision inputs."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        schema = super().INPUT_TYPES()
        optional = dict(schema["optional"])
        optional["model"] = (
            "STRING",
            {
                "default": DEFAULT_MODEL,
                "tooltip": "Model id advertised on /v1/models.",
            },
        )
        optional.update(endpoint_inputs(ENV_URL))
        schema["optional"] = optional
        return schema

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
        timeout_s: float = 600.0,
        unique_id: str | None = None,
    ):
        return super().generate(
            prompt=prompt,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            override_sampling=override_sampling,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
            image=image,
            model=model.strip() or DEFAULT_MODEL,
            api_key=api_key,
            endpoint=_endpoint_url(endpoint),
            timeout_s=timeout_s,
            unique_id=unique_id,
        )


def _endpoint_url(override: str) -> str:
    """The widget arg shadows the imported `endpoint`, hence the indirection."""
    return endpoint(override, ENV_URL, service_kind="llm")


NODE_CLASS_MAPPINGS = {"Qwen4UncensoredGgufModal": Qwen4UncensoredGgufModal}

NODE_DISPLAY_NAME_MAPPINGS = {"Qwen4UncensoredGgufModal": "Qwen4 35B Uncensored GGUF (Modal)"}

__all__ = [
    "DEFAULT_MODEL",
    "ENV_URL",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "NON_THINKING_SAMPLING",
    "REASONING_EFFORTS",
    "THINKING_SAMPLING",
    "Qwen4UncensoredGgufModal",
]
