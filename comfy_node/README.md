# ComfyUI nodes for Modal-hosted models

One package, every deployment. Each node renders on a remote Modal endpoint and
returns an ordinary `IMAGE` tensor, so it drops into an existing local workflow
like any other image source. No weights, no GPU, no ComfyUI-side model
management — it runs unchanged on a CPU-only install.

| Node | Category |
| --- | --- |
| **FLUX.2 klein (Modal)** | FLUX.2 klein (Modal) |
| **ULTRA / Krea 2 (Modal)** | ULTRA / Krea 2 (Modal) |
| **Z-Image Turbo Stable Yogi (Modal)** | Z-Image Turbo Stable Yogi (Modal) |
| **FinePorn v4 / Krea 2 (Modal)** | FinePorn v4 / Krea 2 (Modal) |
| **RedGPT2 GPT / Krea 2 (Modal)** | RedGPT2 / Krea 2 (Modal) |
| **RedCraft v3 / Krea 2 (Modal)** | RedCraft v3 / Krea 2 (Modal) |
| **Dark Beast v3 / Krea 2 (Modal)** | Dark Beast v3 / Krea 2 (Modal) |
| **Qwen4 35B Uncensored (Modal)** | Qwen4 Uncensored (Modal) |
| **Qwen4 35B Uncensored GGUF (Modal)** | Qwen4 Uncensored GGUF (Modal) |

Nodes whose endpoint is unconfigured simply raise a clear error when run, so
installing the package without deploying every service is fine.

## Install

```bash
cp -r comfy_node /path/to/ComfyUI/custom_nodes/comfyui-modal-remote
cd /path/to/ComfyUI/custom_nodes/comfyui-modal-remote
cp .env.example .env    # then fill in the endpoint URLs and your Modal token
```

Restart ComfyUI — it only scans `custom_nodes/` at startup. Everything the
package imports (`torch`, `numpy`, `PIL`, `requests`, `aiohttp`) already ships
with ComfyUI.

Settings are read from the process environment first, then from `.env` in this
directory. Nothing is stored in the workflow JSON, so exported workflows are
safe to share.

### One variable for every service

Instead of a `<SERVICE>_MODAL_URL` per deployment, set your workspace once:

```
MODAL_WORKSPACE=your-workspace
MODAL_KEY=wk-...
MODAL_SECRET=ws-...
```

Modal composes endpoint hostnames deterministically, so each node derives its
own URL from that — including services added later, with no new variable.

A per-service `<SERVICE>_MODAL_URL` still wins when set, which is what you want
for a second deployment of one service, or to point a node at an ephemeral
`modal serve` URL.

Derivation is a convenience, not a guarantee: Modal truncates or hashes
hostnames past the DNS label limit, and a non-default Modal environment inserts
a suffix. The URL printed by `modal deploy` is authoritative — set the explicit
variable if they ever disagree.

### Migrating from the per-service packages

Earlier revisions shipped `comfyui-ideogram4-modal` and
`comfyui-flux2klein-modal` separately. Remove them when installing this one, or
ComfyUI will register the same node ids twice:

```bash
rm -rf /path/to/ComfyUI/custom_nodes/comfyui-ideogram4-modal
rm -rf /path/to/ComfyUI/custom_nodes/comfyui-flux2klein-modal
```

Node ids and widget names are unchanged, so **saved workflows keep working** —
`tests/test_node_runtime.py` pins them precisely so that stays true.

## Nodes

**Ideogram 4 (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

Prompt, preset (`Turbo`/`Default`/`Quality`), aspect ratio or explicit
width/height, batch size, seed and CFG.

Ideogram 4 is trained on **structured JSON captions**, and this is not optional
in practice — plain text tends to produce an image with little relation to what
you asked for. Paste a caption into the prompt box and anything starting with
`{` is forwarded as a JSON prompt automatically. Use the caption-template node
to generate one.

**Ideogram 4 Caption Template (Modal)** → `STRING`

Fetches the magic-prompt template with your idea and target size filled in. Feed
it to any instruction-following LLM; paste the JSON it returns into the prompt
box of the generation node.

**FLUX.2 klein (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

Natural-language prompt — no structured caption needed. A negative prompt is
genuinely supported because that graph encodes it separately.

| Variant | Steps | CFG | Notes |
| --- | --- | --- | --- |
| `base` | 20 | 5.0 | Undistilled. Responds to CFG and negative prompts. |
| `distilled` | 4 | 1.0 | Guidance-distilled. Ignores CFG and negative prompts. |
| `ponpoke-uncensored` | 20 | 5.0 | As `base`, but with an abliterated text encoder — no prompt-stage safety filtering. |

Leave `override_sampler` off and the server applies those defaults. Pushing the
distilled variant above cfg 1 degrades it rather than sharpening it.

`lora` layers an adapter onto the transformer — `none` for the plain variant.
Adapters are model-only, so they compose with any variant including
`ponpoke-uncensored`. The dropdown mirrors the deployment's registry; `GET
/variants` is authoritative if they diverge.

Leave `override_lora_strength` off and the server applies whatever strength the
adapter's author recommends, the same way `override_sampler` defers to the
variant. That matters because the recommendations run in both directions — one
adapter wants 0.5–0.9, another 1.0–1.25 — so the `lora_strength` widget's 1.0 is
not a safe universal default. Turn the toggle on to send the widget value
verbatim.

> Workflows saved before this toggle existed load with it **off**, so they now
> use the recommended strength rather than the 1.0 they used to send. Turn it on
> to restore the old behaviour exactly.

`reference_image` is an **optional** `IMAGE` input. Connect anything producing
an image and the node switches from text-to-image to **image edit** — the
reference conditions the render and the prompt says what to change. Leave it
unconnected and nothing changes, so saved workflows keep working.

Three things shift once it is connected: the output size follows the reference
rather than the width/height widgets, `batch_size` is forced to 1, and the
`distilled` variant is rejected by the server (no upstream edit recipe exists
for it). An input batch longer than 4 is truncated, which is the server's limit.

**WAI-illustrious (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

Danbooru tags rather than prose: `1girl, solo, silver hair, masterpiece`. Full
SDXL sampler controls — `steps`, `cfg`, `sampler_name`, `scheduler` and
`clip_skip`. Leave `clip_skip` at `-2`: booru-tagged SDXL finetunes are trained
against the penultimate CLIP layer, and `-1` quietly degrades prompt adherence
rather than erroring. The negative prompt is pre-filled with the standard
Danbooru negative; clear it if you do not want it.

**ULTRA / Krea 2 (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

Natural-language prompts. Defaults to Krea 2 turbo's 8 steps at cfg 1, where the
negative prompt has no effect — the node says so in its `info` output if you fill
one in anyway. Raise `cfg` to make it active.

**Z-Image Turbo Stable Yogi (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

A community finetune, not Alibaba's stock Z-Image Turbo.

Natural-language prompts at 8 steps, cfg 1, `res_multistep`. The `shift` widget
drives `ModelSamplingAuraFlow`; leave it at 3.0 unless you know why you are
changing it — the underlying node's own default of 1.73 gives a different noise
schedule. As with ULTRA, the negative prompt is inert at cfg 1.

**FinePorn v4 / Krea 2 (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

The same Krea 2 base as ULTRA, a different merge. Defaults to `euler` + `beta`
at 10 steps, cfg 1 — the pairing its model card names for v4, not the `simple`
scheduler ULTRA takes from ComfyUI's template. The negative prompt is inert at
cfg 1, as there.

Two widgets differ from every other node here. `width` and `height` default to
**1280**, not 1024, because the card reports standard Krea 2 resolutions
underperform on this merge; dropping them back to 1024 is a quality regression
with no error to notice. And its prompt wants a smartphone-snapshot opener —
"this is a casual, low-quality photo" or similar — which the node's default
prompt demonstrates and the tooltip explains.

**RedGPT2 GPT / Krea 2 (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

The third Krea 2 finetune here, and the lightest. Defaults to the same turbo
template settings as ULTRA — `euler` + `simple`, 8 steps, cfg 1 — because its
upstream publishes no sampler recipe. Deliberately *not* FinePorn's
`euler`/`beta`: that pairing is its author's recommendation, not a Krea 2 one.
Negative prompt is inert at cfg 1, as with the other two.

This is the single-model edition. The Civitai listing is titled "Alternating
Evaluation" and a different version there uses two checkpoints sampled
alternately; that build would need its own node and endpoint.

**RedCraft v3 / Krea 2 (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

The fourth Krea 2 finetune here, and the only one whose author publishes a
recipe: `euler` + `simple` at 10 steps, cfg 1, from version notes reading
"ER_SDE / Euler | Simple | CFG =1 | 8-12 Steps". The dropdown offers `er_sde`
too — the card treats the two as interchangeable — but `euler` is the default
because `er_sde` is absent from some ComfyUI builds and a default that fails to
resolve would break every render.

Do not sync its settings with RedGPT2's: that edition publishes none and falls
back to a template. `GET /defaults` on each says which it is.

**Dark Beast v3 / Krea 2 (Modal)** → `IMAGE`, `INT` (seed), `STRING` (info)

The fifth Krea 2 finetune here. Defaults to the turbo template — `euler` +
`simple`, 8 steps, cfg 1 — because this version publishes no recipe of its own.

Its Civitai listing is headlined by a *video* model ("H3 Director Edition") and
quotes 6-10 steps; that belongs to a different base model on the same page and
does not apply. This node renders stills.

**Qwen4 35B Uncensored (Modal)** / **Qwen4 35B Uncensored GGUF (Modal)** → `STRING` (text), `STRING` (reasoning), `STRING` (info)

Calls the remote OpenAI-compatible API (`/v1/chat/completions`) — backed by
SGLang on Blackwell (`qwen4uncensored/`) or `llama-server` on an L4
(`qwen4uncensoredgguf/`) — for prompt expansion, rewriting, chat, or image captioning.
Wire `text` directly into any image node's `prompt` input.

Connect the optional `image` input (up to 4 frames) to describe or analyze
images using Qwen4's lossless BF16 vision tower. Leave `override_sampling` off
and the node applies Qwen4's official sampling recipe for the chosen
`reasoning_effort` (`1.0 / 0.95 / top_k 20 / presence_penalty 0.0` when
thinking, `0.7 / 0.8 / top_k 20 / presence_penalty 1.5` when `off`). Set
`OPENAI_API_KEY` in `.env` (or the environment) rather than pasting it into the
`api_key` widget so exported workflows stay free of credentials.

Every render node except **FLUX.2 klein** now has an optional `source_image` input and
a `denoise` widget for **img2img**: connect an image and the sampler starts from
it rather than an empty latent, with `denoise` deciding how much survives.
Unconnected, nothing changes — `denoise` is not even sent, since below 1 against
an empty latent it would only underbake.

klein's input is called `reference_image` rather than `source_image` on purpose.
It *conditions* generation from an empty latent, so `denoise` does not apply;
the others *start* from the encoded image. Same widget shape, different
mechanism.

In both cases the output size follows the supplied image and `batch_size` drops
to 1.

For all render nodes, set `aspect_ratio` to `custom` to use the width/height
widgets, and use the optional `endpoint` widget to override the environment if
you run more than one deployment of a service.

## Progress

Every render node reports the remote sampler's progress on its own local
progress bar. The node sends a client id with the request and subscribes to the
deployment's websocket with the same id, so ComfyUI's per-step progress events
come back and drive `comfy.utils.ProgressBar`.

On a clustered install this also keeps the browser's websocket alive: each
update makes your ComfyUI push a frame to the tab, so the connection never sits
idle for the length of a render.

Progress is cosmetic and fails safe. If the websocket cannot be reached the
render proceeds normally, just without a moving bar.

## Install on a Kubernetes ComfyUI

Credentials come from the process environment, so wire them through a Secret
rather than the `.env` file:

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: modal-endpoints
type: Opaque
stringData:
  IDEOGRAM4_MODAL_URL: https://<workspace>--ideogram4-comfyui-ideogram4-web.modal.run
  FLUX2KLEIN_MODAL_URL: https://<workspace>--flux2klein-comfyui-flux2klein-web.modal.run
  WAIILLUSTRIOUS_MODAL_URL: https://<workspace>--waiillustrious-comfyui-waiillustrious-web.modal.run
  MODAL_KEY: wk-...
  MODAL_SECRET: ws-...
---
# in the ComfyUI Deployment's container spec
envFrom:
  - secretRef:
      name: modal-endpoints
```

Get the package into `custom_nodes/` by whichever route matches your build:

- **Baked in** (preferred for immutable deploys) — `COPY comfy_node
  <comfyui>/custom_nodes/comfyui-modal-remote` in your Dockerfile.
- **On a volume** — if `custom_nodes/` is a PVC, copy the directory in once and
  restart the pods.

Two things the pods need from the cluster:

- **Egress to `*.modal.run` on 443.** The call is outbound from the ComfyUI pod,
  so an ingress timeout does not apply to it — but an egress policy or proxy does.
- **A generous websocket idle timeout on the ingress.** Progress mirroring keeps
  the browser socket busy, but confirm the timeout exceeds a single sampler step.

## Notes

- A cold deployment takes minutes to answer the first request. Raise `timeout_s`
  rather than assuming it hung.
- Errors from the deployment are surfaced verbatim in the ComfyUI error dialog.
