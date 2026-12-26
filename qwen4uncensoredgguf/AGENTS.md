# AGENTS.md — Qwen4-35B-A3B-UNCENSORED-GGUF on Modal (`llama-server`)

Context for anyone changing this deployment. Repository-level design principles
live in the root [`AGENTS.md`](../AGENTS.md); the Blackwell SGLang sibling lives
in [`../qwen4uncensored/`](../qwen4uncensored/).

## Why `llama-server` + GGUF alongside SGLang + NVFP4

`qwen4uncensored/` runs SGLang + NVFP4 on `RTX-PRO-6000` (`~$3.39/hr`, ~4 min
cold start) for peak throughput and multi-user batching. For light or personal
interactive use, most of a Modal bill comes from cold-start time and the idle
scaledown tail rather than active decode seconds.

`qwen4uncensoredgguf/` runs upstream **`llama.cpp` (`llama-server`)** directly from the
pinned official CUDA image (`ghcr.io/ggml-org/llama.cpp:server-cuda-b13719`)
via `llm_modal`. Because `llama.cpp` lazily memory-maps Qwen4's 20B Engram/PLE
table (`--load-mode mmap --lazy-mode on`) and skips multi-minute CUDA/TileLang
graph compilation, `Q4_K_M` fits comfortably on a **24 GB NVIDIA L4 (`~$0.74/hr`)**
with ~20–40s cold starts while still speaking the native OpenAI `/v1/*` API.

## L4 (24 GB) VRAM budget & load-bearing flags (do not "tidy" away)

An NVIDIA L4 exposes `23,034 MiB` (~`22.49 GiB`) of usable VRAM. Every default
in `config.py` is sized around that ceiling and pinned in `tests/test_config.py`:

- **`--load-mode mmap --lazy-mode on` (mandatory on L4).** `Qwen4-35B-A3B-Q4_K_M.gguf`
  is `35 GiB` on disk, of which `~14.4 GiB` is the embedded `Q5_1` Engram/PLE
  table. Lazy mmap keeps that table in the OS page cache instead of GPU VRAM,
  bringing active GPU weights down to `~20.6 GiB`. Container host RAM defaults
  to `24576 MiB` (`QWEN4UNCENSOREDGGUF_MEMORY_MB`) so Modal's FUSE Volume page cache stays
  warm without thrashing.
- **`-fa on -ctk q8_0 -ctv q8_0 -c 32768 --parallel 1`.** Only 10 of Qwen4's 41
  layers build a KV cache (`~10.6 KiB/tok` at `q8_0`), so 32K context takes only
  `~340 MiB`. Dropping `-fa on` breaks quantized KV cache; bumping `-c 131072`
  with `bf16` KV (`~2.56 GiB`) will OOM an L4.
- **`--mmproj ... --no-mmproj-offload` by default.** Keeps lossless BF16 vision
  working while holding the 861 MB projector in CPU RAM (`0 MiB` VRAM). Set
  `QWEN4UNCENSOREDGGUF_MMPROJ_OFFLOAD=1` on 48 GB+ GPUs like `L40S`.
- **`speculative_mode="none"` by default on L4.** With `~20.6 GiB` active
  weights + `~0.33 GiB` KV + `~0.5 GiB` compute scratch, leaving `~1.0 GiB`
  margin avoids borderline OOMs. On `L40S` (or `IQ2_XXS` on L4), set
  `QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE=dflash2` (`--spec-type draft-dflash2 --spec-draft-n-max 7`)
  or `mtp` (`--spec-type draft-mtp --spec-draft-n-max 3`). Always pass
  `--spec-draft-n-max 7` for DFlash2 (block size 8) — `llama-server` defaults
  to 3 otherwise.
- **`--jinja` and NO server-level `--reasoning-effort`.** `--jinja` is required
  for Qwen4's native reasoning and tool-calling template. Do not pass a fixed
  `--reasoning-effort` on the server CLI: in `llama.cpp`, a server default can
  conflict with per-request `"reasoning_effort": "off"` / `enable_thinking=false`
  (see `ggml-org/llama.cpp#33743`). Clients pass top-level `"reasoning_effort"`
  (`off` / `low` / `high` / `xhigh`).
- **`--no-warmup` and `--no-webui`.** Skipping startup warmup shaves seconds off
  cold starts; `--no-webui` exposes only the authenticated OpenAI API surface.

## Selective Volume downloads

`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF` contains >250 GB across 4 quants, 4
standalone Engram tables, 3 MTP heads, 2 DFlash2 drafts, and demo videos.
`config.download_allow_patterns(LAUNCH)` restricts `weights.download_repo` to
just the active quant + optional `mmproj` + optional draft + `LICENSE*`
(`~36 GB` for default `Q4_K_M + mmproj`). Because `weights.is_snapshot_ready`
verifies every file in `REQUIRED_FILES`, changing `QWEN4UNCENSOREDGGUF_QUANT` or
`QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE` and re-running `download_models` fetches only the
missing file(s).

## Authentication & naming convention

- **OpenAI Bearer auth** via `llama-server --api-key` backed by the shared
  `llm-api-key` Modal Secret (`OPENAI_API_KEY`), failing closed via
  `llm_modal.service.resolve_api_key`. `GET /health` remains unauthenticated in
  `llama-server` for readiness probes; all `/v1/*` routes return `401` without
  a valid Bearer token.
- Naming convention pinned by `tests/test_endpoint_convention.py`:
  - Directory: `qwen4uncensoredgguf`
  - Modal App: `qwen4uncensoredgguf-llm`
  - Web class: `Qwen4UncensoredGguf`
  - Env var: `QWEN4UNCENSOREDGGUF_MODAL_URL`
  - Derived URL: `https://<workspace>--qwen4uncensoredgguf-llm-qwen4uncensoredgguf-web.modal.run`

## Known gotchas

- **Legacy Modal Image Builders (`<= 2024.10`)**: `llm_modal.service.build_llama_cpp_image`
  sets `MODAL_IMAGE_BUILDER_VERSION=2025.06` via `setdefault` so Modal mounts
  its client runtime out-of-band without mutating the container's Python packages.
- **Per-request `reasoning_effort` in `llama-server`**: Pass top-level
  `"reasoning_effort": "off"` (not only inside `chat_template_kwargs`), or pass
  `{"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"}}`.
  Do not send `"medium"` — Qwen4's template only defines `off`, `low`, `high`,
  and `xhigh`.
- **Sampling defaults**: Avoid greedy `temperature=0.0` during thinking chains
  (especially on `IQ2_XXS`, where greedy decoding triggers repetition loops).
