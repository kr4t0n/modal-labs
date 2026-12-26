"""Shared machinery for serving an OpenAI-compatible LLM on Modal.

Sibling of `comfyui_modal`. Each LLM service supplies only what is genuinely
model-specific — its pinned checkpoint, SGLang tuning recipe, and sampling
defaults. The container image, SGLang process supervisor, fail-closed Bearer
authentication, Volume snapshot fetcher, CLI transport, and test doubles live
here so fixes land once.
"""
