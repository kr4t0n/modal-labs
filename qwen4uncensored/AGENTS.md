# AGENTS.md — Qwen4-35B-A3B-UNCENSORED-NVFP4 on Modal

Context for anyone changing this deployment. Repository-level design principles
live in the root [`AGENTS.md`](../AGENTS.md). This file covers the decisions
specific to serving Qwen4-35B-A3B NVFP4 with SGLang.

## Why SGLang via `llm_modal`, not ComfyUI or a custom loop

Same reasoning as `comfyui_modal`: Qwen4-35B-A3B is a hybrid Gated DeltaNet +
Qwen Sparse Attention + 256-expert MoE + PLE/Engram + DFlash2 architecture with
a custom `Qwen4Tokenizer` and XML tool-call grammar. Running upstream
**SGLang `v1.0.1`** directly (`lmsysorg/sglang:v1.0.1`, CUDA 13.4) keeps all of
those kernels, parsers, and the OpenAI API wire protocol upstream.

Everything generic (image builder, fail-closed Bearer key resolution, admin
route lockdown, subprocess supervisor, pinned HF snapshot fetcher, CLI helpers,
and offline test stub) lives in [`../llm_modal/`](../llm_modal/). This directory
owns only the Qwen4 recipe (`config.py`), Modal wiring (`app.py`), and CLI entry
(`client.py`).

## Load-bearing SGLang flags (do not "tidy" away)

Every one of these comes from the model card and SGLang's official Qwen4-35B-A3B
cookbook, and each fails quietly or catastrophically if altered carelessly. All
are pinned in `tests/test_config.py`:

- **No `--quantization` flag.** This checkpoint is a ModelOpt `MIXED_PRECISION`
  export (NVFP4 routed experts, FP8 PLE table, BF16 everything else). SGLang
  auto-resolves it to `modelopt_mixed`; forcing `--quantization fp8` or `fp4`
  breaks loading.
- **`--trust-remote-code` is mandatory.** The repo ships a native
  `Qwen4Tokenizer` (`tokenization_qwen4.py`) that builds prompts in token space
  so literal control tokens in user messages cannot spoof `<think>` or
  `<tool_call>`. Falling back to `tokenizer-compat/` Jinja files produces
  different token IDs.
- **`--reasoning-parser qwen4` and `--tool-call-parser qwen4`.** Do not swap in
  `qwen3` / `qwen3-thinking`: in Qwen4 `</think>` is a special token, and the
  `qwen4` parser keeps special tokens intact (`skip_special_tokens=False`) so
  the end of thinking is never stripped.
- **GDN + QSA stack**: `--linear-attn-prefill-backend flashinfer`,
  `--linear-attn-decode-backend flashinfer`, `--mamba-ssm-dtype bfloat16`, and
  `--qsa-indexer-dtype fp8_e4m3` (valid on SM90/SM100/SM120 — all Blackwell GPUs
  supported here).
- **`--no-ple-offload-embedding` by default.** On 96 GB+ GPUs (`RTX-PRO-6000`,
  `B200`, `B300`), keeping the ~19 GiB FP8 PLE table in VRAM avoids host-RAM
  transfers and fits comfortably beside the ~25 GiB NVFP4 experts + KV pool.
  Expose `QWEN4UNCENSORED_PLE_OFFLOAD=1` for smaller cards.
- **DFlash2 flag set**: `--speculative-algorithm DFLASH`,
  `--speculative-draft-model-path <model_dir>/dflash2`,
  `--speculative-dflash-block-size 8`,
  `--speculative-draft-kv-cache-dtype bf16`,
  `--speculative-use-block-verification`. Do not mix with NEXTN's
  `--speculative-num-draft-tokens`.

## Authentication & security model

- **OpenAI-standard Bearer auth is the default** (`require_api_key=True`,
  `require_proxy_auth=False`) so every standard OpenAI SDK and GUI works
  drop-in with `base_url=<url>/v1` and `api_key=<OPENAI_API_KEY>`.
- **Fail closed**: `llm_modal.service.resolve_api_key` refuses to boot the
  container if `require_api_key=True` and `OPENAI_API_KEY` is missing/empty.
- **Admin route isolation**: in SGLang 1.0, passing `--api-key` without
  `--admin-api-key` allows inference callers to hit `/flush_cache` and
  `/abort_request`. `llm_modal.service.launch_sglang` injects an ephemeral
  per-container `SGLANG_ADMIN_API_KEY` into the subprocess environment whenever
  `api_key` is set, isolating admin endpoints automatically.
- **Redacted logs**: `launch_sglang` logs `redact_command(cmd)` so `--api-key`
  never appears in Modal container logs.
- **Health probes**: `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false` is baked
  into the image env so `/health` returns 200 without running a 1-token dummy
  generation.

## Hardware & speculative defaults

- **`RTX-PRO-6000` (96 GB Blackwell)** is the default GPU: cheapest Blackwell
  option on Modal (~$3.39/hr), directly covered by SGLang's verified cookbook
  recipe (§2.5). `B200`, `B200+`, and `B300` work via `QWEN4UNCENSORED_GPU`, and
  multi-GPU specs like `B200:2` auto-derive `--tp 2` unless `QWEN4UNCENSORED_TP`
  is explicitly set.
- **`dflash2`** is the default speculative mode because the 790 MB RadixArk
  draft model is already bundled inside the pinned HF repo (`dflash2/`) and
  delivers roughly double the decode speed of `mtp` (`NEXTN` 3/1/4). Both
  `download_models` and `required_model_files("dflash2")` ensure `dflash2/` is
  on the Volume even if you deploy in `mtp` or `none` mode.

## Naming convention & URL derivation

Just like ComfyUI services use `<slug>-comfyui`, LLM services use `<slug>-llm`:

- Directory: `qwen4uncensored`
- Modal App: `qwen4uncensored-llm`
- Web class: `Qwen4Uncensored` (lowercases to `qwen4uncensored`)
- Env var: `QWEN4UNCENSORED_MODAL_URL`
- Derived URL: `https://<workspace>--qwen4uncensored-llm-qwen4uncensored-web.modal.run`

Pinned across `llm_modal/cli.py`, `comfy_node/_runtime.py`, and
`tests/test_endpoint_convention.py`.

## Known gotchas

- **Sampling defaults differ by reasoning mode.** Thinking mode (`low`/`high`/
  `xhigh`) uses `temperature=1.0`, `top_p=0.95`, `top_k=20`,
  `presence_penalty=0.0`; non-thinking (`off`) uses `0.7 / 0.8 / 20 / 1.5`.
  Greedy `temperature=0.0` degrades long thinking chains. Both `client.py` and
  `comfy_node/nodes_qwen4uncensored.py` apply the matching recipe automatically
  unless the caller overrides it.
- **License constraint (`dealignai-community-v0.3`)**: Personal, research, and
  internal business use on Modal is permitted; operating a third-party hosted
  inference service is not. Never deploy this service unauthenticated on a
  public URL.
- **Cold-start timing**: Loading 47 GB from a Modal Volume plus CUDA graph
  capture takes a few minutes on a cold container (`startup_timeout=900`). Keep
  `min_containers=1` only if you want warm latency and accept idle GPU billing.
- **Legacy Modal Image Builders (`<= 2024.10`, especially `2023.12`)**: Older
  Modal workspaces default to Image Builder `2023.12`, which pip-installs
  Modal's legacy container requirements (`pydantic==1.10.x`, `fastapi==0.88`)
  directly into `/opt/sglang`, crashing `compressed_tensors` at import time
  (`cannot import name 'GetCoreSchemaHandler' from 'pydantic'`).
  `llm_modal.service.build_image` therefore sets
  `MODAL_IMAGE_BUILDER_VERSION=2025.06` via `os.environ.setdefault`, which
  mounts Modal's runtime out-of-band and leaves `/opt/sglang` untouched. Do not
  remove this guard.
