# Qwen4-35B-A3B-UNCENSORED-GGUF on Modal (`llama-server` / L4)

Low-cost serverless GPU deployment of
[`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF)
backed by upstream **`llama.cpp` (`llama-server`, pinned CUDA build `b13719`)**,
exposing a drop-in **OpenAI-compatible API** (`/v1/chat/completions`,
`/v1/models`, SSE streaming, reasoning, vision, and tool calling) on an
**NVIDIA L4 (24 GB, ~$0.74/hr)**.

Compared to [`../qwen4uncensored/`](../qwen4uncensored/) (SGLang + NVFP4 on
`RTX-PRO-6000` at `~$3.39/hr`):

- **~78% lower hourly GPU rate** (`L4` at `$0.74/hr` vs `RTX-PRO-6000` at `$3.39/hr`).
- **Much faster cold starts** (~20–40s vs ~4 min, because `llama-server` skips SGLang's CUDA/TileLang graph compilation).
- **Fits `Q4_K_M` (`93.04%` top-1 fidelity vs BF16)** on a 24 GB GPU using `--load-mode mmap --lazy-mode on` (keeping the 20B Engram/PLE table lazily memory-mapped rather than resident in VRAM) and `--no-mmproj-offload` (keeping the 861 MB BF16 vision projector on CPU at 0 MiB VRAM cost).
- **Same OpenAI auth & client interface**: reuses the `llm-api-key` Modal Secret (`Authorization: Bearer <OPENAI_API_KEY>`).

## Setup

From the repository root:

```bash
uv sync --all-groups
uv run modal setup
```

### 1. Create the API key secret (skip if already created for `qwen4uncensored`)

```bash
uv run modal secret create llm-api-key OPENAI_API_KEY=sk-replace-me
```

The Hugging Face repository is ungated, so no `HF_TOKEN` secret is required.

### 2. Populate the weights Volume (~36 GB for `Q4_K_M` + `mmproj`, one-off)

```bash
uv run modal run qwen4uncensoredgguf/app.py::download_models
```

This selectively snapshots only the configured quant (`Qwen4-35B-A3B-Q4_K_M.gguf`),
the BF16 vision projector (`mmproj-Qwen4-35B-A3B-BF16.gguf`), any configured
speculative draft GGUF, and the license files at pinned commit
`28cd45fe7ea4330d153cb520c9ea0c1e8835ac09` into the `qwen4uncensoredgguf-models` Volume —
skipping the other 200+ GB of quantizations in the repo. Re-running after
switching `QWEN4UNCENSOREDGGUF_QUANT` or `QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE` fetches only the
newly required file(s).

### 3. Deploy

```bash
uv run modal deploy qwen4uncensoredgguf/app.py
```

Modal prints the endpoint URL:

```
https://<workspace>--qwen4uncensoredgguf-llm-qwen4uncensoredgguf-web.modal.run
```

Or run an end-to-end smoke test without setting local client env vars:

```bash
uv run modal run qwen4uncensoredgguf/app.py --prompt "What is 15% of 240?"
```

## Using the endpoint

### Standard OpenAI Python SDK

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://<workspace>--qwen4uncensoredgguf-llm-qwen4uncensoredgguf-web.modal.run/v1",
    api_key=os.environ["OPENAI_API_KEY"],
    timeout=600.0,
)

# Thinking mode (default). Avoid greedy temperature=0.0 during thinking.
response = client.chat.completions.create(
    model="qwen4-35b-a3b-uncensored-gguf",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    reasoning_effort="high",  # "off" | "low" | "high" | "xhigh"
    temperature=1.0,
    top_p=0.95,
    extra_body={"top_k": 20},
)
msg = response.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Answer:", msg.content)
```

For **non-thinking mode** (`reasoning_effort="off"`), use `temperature=0.7`,
`top_p=0.8`, `presence_penalty=1.5`, `top_k=20`.

### CLI client

```bash
export MODAL_WORKSPACE=your-workspace   # or QWEN4UNCENSOREDGGUF_MODAL_URL=https://...modal.run
export OPENAI_API_KEY=sk-replace-me

uv run qwen4uncensoredgguf/client.py health
uv run qwen4uncensoredgguf/client.py models
uv run qwen4uncensoredgguf/client.py validate
uv run qwen4uncensoredgguf/client.py chat "Write a concise prompt for a misty harbor at dawn"
uv run qwen4uncensoredgguf/client.py chat "Describe this photo" --image photo.png --reasoning-effort low
uv run qwen4uncensoredgguf/client.py chat "Explain Gated DeltaNet" --stream --show-reasoning
```

### ComfyUI node

Included in the shared [`../comfy_node/`](../comfy_node/) package as
**Qwen4 35B Uncensored GGUF (Modal)** (`Qwen4UncensoredGgufModal`). Set `OPENAI_API_KEY`
and `MODAL_WORKSPACE` (or `QWEN4UNCENSOREDGGUF_MODAL_URL`) in `comfy_node/.env`.

## Quantizations, GPUs & Presets

| Preset | Env overrides | Active VRAM | Modal rate | Notes |
| --- | --- | --- | --- | --- |
| **Budget L4 (default)** | `Q4_K_M`, `L4`, `32768` `q8_0` KV | `~21.5 GiB` | `~$0.74/hr` | Best cost for personal chat; CPU `mmproj` |
| **Long-context L4** | `QWEN4UNCENSOREDGGUF_KV_CACHE_TYPE=q4_0 QWEN4UNCENSOREDGGUF_CONTEXT_LENGTH=131072` | `~21.8 GiB` | `~$0.74/hr` | 131K context on L4 via `q4_0` KV |
| **Fast L4 (`IQ2_XXS` + `DFlash2`)** | `QWEN4UNCENSOREDGGUF_QUANT=IQ2_XXS QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE=dflash2` | `~11.5 GiB` | `~$0.74/hr` | Extra VRAM headroom; lower fidelity (`85.9%` top-1) |
| **High-quality L40S** | `QWEN4UNCENSOREDGGUF_GPU=L40S QWEN4UNCENSOREDGGUF_QUANT=Q6_K QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE=dflash2 QWEN4UNCENSOREDGGUF_MMPROJ_OFFLOAD=1 QWEN4UNCENSOREDGGUF_CONTEXT_LENGTH=131072` | `~31 GiB` | `~$1.99/hr` | Near-lossless `Q6_K` (`95.4%` top-1) + DFlash2 + GPU vision |

Whenever you change `QWEN4UNCENSOREDGGUF_QUANT` or `QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE`, run
`download_models` with the same environment variables before deploying so the
Volume contains the new `.gguf` file(s):

```bash
QWEN4UNCENSOREDGGUF_GPU=L40S QWEN4UNCENSOREDGGUF_QUANT=Q6_K QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE=dflash2 \
  uv run modal run qwen4uncensoredgguf/app.py::download_models
QWEN4UNCENSOREDGGUF_GPU=L40S QWEN4UNCENSOREDGGUF_QUANT=Q6_K QWEN4UNCENSOREDGGUF_SPECULATIVE_MODE=dflash2 \
  QWEN4UNCENSOREDGGUF_MMPROJ_OFFLOAD=1 QWEN4UNCENSOREDGGUF_CONTEXT_LENGTH=131072 \
  uv run modal deploy qwen4uncensoredgguf/app.py
```

## Configuration

All deploy-time knobs are documented in [`.env.example`](.env.example).

## Testing

```bash
uv run pytest qwen4uncensoredgguf/tests -q
```

## License & Attribution

- Model weights: **DealignAI Community Model License v0.3**
  ([`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF)),
  derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  under **Apache License 2.0**.
- Personal, research, and internal business deployments on Modal are permitted;
  operating a third-party hosted inference service requires a separate written
  agreement with DealignAI. Keep API key authentication enabled.
- Credit: [DealignAI](https://huggingface.co/dealignai).
