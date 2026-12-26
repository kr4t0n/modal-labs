# Qwen4-35B-A3B-UNCENSORED-NVFP4 on Modal (SGLang / OpenAI API)

Serverless GPU deployment of
[`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4)
backed by **SGLang `v1.0.1`**, exposing a drop-in **OpenAI-compatible API**
(`/v1/chat/completions`, `/v1/models`, SSE streaming, reasoning, vision/video,
and native Qwen4 tool calling).

- **Model**: `Qwen4-35B-A3B` (`56.8B` total incl. PLE/Engram, `3B` active MoE)
  quantized with ModelOpt `MIXED_PRECISION` — NVFP4 (W4A4) routed experts,
  FP8-E4M3 PLE table, and lossless BF16 vision/video (`model.visual.*`) + native
  MTP head.
- **Speculative decoding**: **RadixArk `DFlash2` block-8** (bundled in the same
  repo under `dflash2/`) enabled by default; switchable at deploy time to native
  MTP (`NEXTN`) or `none`.
- **Auth**: OpenAI-standard `Authorization: Bearer <OPENAI_API_KEY>` enforced
  by SGLang (`--api-key`) from a Modal Secret, failing closed if missing.
  SGLang's admin endpoints (`/flush_cache`, `/update_weights_from_disk`, etc.)
  are locked behind an ephemeral per-container admin key so inference callers
  cannot reach them.

## Setup

From the repository root:

```bash
uv sync --all-groups
uv run modal setup
```

### 1. Create the API key secret

Pick a strong API key (any `sk-...` string you want your OpenAI clients to send):

```bash
uv run modal secret create llm-api-key OPENAI_API_KEY=sk-replace-me
```

The Hugging Face checkpoint is ungated, so no `HF_TOKEN` secret is required.

### 2. Populate the weights Volume (~48 GB, one-off)

```bash
uv run modal run qwen4uncensored/app.py::download_models
```

This snapshots commit `d5c7e9e04dd78be803bea6836f82159aa1dc822e` (all 11 shards
plus the bundled `dflash2/` draft model and license files) into the
`qwen4uncensored-models` Volume. Re-running is a no-op unless you pass `--force`
or bump `REPO_REVISION`.

### 3. Deploy

```bash
uv run modal deploy qwen4uncensored/app.py
```

Modal prints the endpoint URL:

```
https://<workspace>--qwen4uncensored-llm-qwen4uncensored-web.modal.run
```

Or run an end-to-end smoke test without setting client env vars:

```bash
uv run modal run qwen4uncensored/app.py --prompt "What is 15% of 240?"
```

## Using the endpoint

### Standard OpenAI Python SDK

Point any OpenAI-compatible SDK or UI at `<URL>/v1` with your `OPENAI_API_KEY`:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<workspace>--qwen4uncensored-llm-qwen4uncensored-web.modal.run/v1",
    api_key="sk-replace-me",
)

# Thinking mode (default). Use Qwen4's recommended sampling — avoid temp=0.0.
response = client.chat.completions.create(
    model="qwen4-35b-a3b-uncensored",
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

For **non-thinking mode** (`reasoning_effort="off"`), Qwen4's cookbook recommends
`temperature=0.7`, `top_p=0.8`, `presence_penalty=1.5`, `top_k=20`.

### CLI client

```bash
export MODAL_WORKSPACE=your-workspace   # or QWEN4UNCENSORED_MODAL_URL=https://...modal.run
export OPENAI_API_KEY=sk-replace-me

uv run qwen4uncensored/client.py health
uv run qwen4uncensored/client.py models
uv run qwen4uncensored/client.py validate
uv run qwen4uncensored/client.py chat "Write a detailed prompt for a misty harbor at dawn"
uv run qwen4uncensored/client.py chat "Describe this photo" --image photo.png --reasoning-effort low
uv run qwen4uncensored/client.py chat "Explain Gated DeltaNet" --stream --show-reasoning
```

The CLI automatically applies Qwen4's thinking vs. non-thinking sampling
defaults based on `--reasoning-effort` unless you pass explicit `--temperature`
/ `--top-p` / `--presence-penalty` flags.

### ComfyUI node

Installed automatically with the shared [`../comfy_node/`](../comfy_node/)
package as **Qwen4 35B Uncensored (Modal)**. Set `OPENAI_API_KEY` (and
`MODAL_WORKSPACE` or `QWEN4UNCENSORED_MODAL_URL`) in `comfy_node/.env`.

- Outputs `(text, reasoning, info)` — wire `text` straight into any image node's
  `prompt` input for prompt expansion or rewriting.
- Connect the optional `image` input to caption or analyze an image inside a
  ComfyUI graph using Qwen4's lossless BF16 vision tower.

## Choosing a GPU

NVFP4 requires **Blackwell** (`RTX-PRO-6000`, `B200`, `B200+`, or `B300`).
Hopper/Ada/Ampere GPUs (`H100`, `L40S`, `A100`) do not support native NVFP4.

- **`RTX-PRO-6000` (96 GB, default, ~$3.39/hr)** — Best price/perf on Modal.
  All ~44 GiB of weights (including the ~19 GiB FP8 PLE table) plus the 790 MB
  `DFlash2` draft model stay resident in VRAM (`--no-ple-offload-embedding`,
  `--mem-fraction-static 0.85`), leaving ~48 GiB for KV cache. Cheaper per hour
  than an H100.
- **`B200` / `B200+` (180 GB, ~$7.49/hr)** or **`B300` (288 GB, ~$8.99/hr)** —
  Higher HBM bandwidth and room for full `1048576`-token context or high
  concurrency:

```bash
QWEN4UNCENSORED_GPU=B200+ QWEN4UNCENSORED_CONTEXT_LENGTH=524288 uv run modal deploy qwen4uncensored/app.py
```

## Speculative decoding modes

- **`dflash2` (default)** — Bundled RadixArk `DFlash2` block-8 draft model
  (`--speculative-algorithm DFLASH`, `--speculative-use-block-verification`).
  Highest decode throughput (~2× faster than MTP on single-stream and
  multi-stream workloads).
- **`mtp`** — In-checkpoint lossless BF16 MTP head (`NEXTN` 3/1/4). Lighter
  startup and zero draft-KV overhead if you prefer a smaller footprint.
- **`none`** — Standard autoregressive decoding for baseline comparisons or
  debugging.

Switch at deploy time via `QWEN4UNCENSORED_SPECULATIVE_MODE=mtp` (or `none`).

## Configuration

All knobs are read at deploy time from `QWEN4UNCENSORED_*` environment
variables; see [`.env.example`](.env.example) for the complete list.

## Testing

```bash
uv run pytest qwen4uncensored/tests -q
```

## License & Attribution

- Model weights: **DealignAI Community Model License v0.3**
  ([`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4)),
  derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  under **Apache License 2.0**.
- Personal, research, and internal business deployments on cloud infrastructure
  (including Modal) are permitted. Operating a third-party hosted inference
  service requires a separate written agreement with DealignAI. Keep API key
  authentication enabled so the endpoint stays private to your own use.
- Credit: [DealignAI](https://huggingface.co/dealignai).
