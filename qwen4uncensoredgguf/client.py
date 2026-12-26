#!/usr/bin/env python3
"""Command-line client for the deployed Qwen4-35B-A3B-UNCENSORED-GGUF API.

export MODAL_WORKSPACE=your-workspace   # or QWEN4UNCENSOREDGGUF_MODAL_URL=https://...modal.run
export OPENAI_API_KEY=sk-...

uv run qwen4uncensoredgguf/client.py health
uv run qwen4uncensoredgguf/client.py models
uv run qwen4uncensoredgguf/client.py validate
uv run qwen4uncensoredgguf/client.py chat "Write a concise photographic prompt for a rainy Kyoto alley"
uv run qwen4uncensoredgguf/client.py chat "Describe this image in detail" --image photo.png --reasoning-effort low
uv run qwen4uncensoredgguf/client.py chat "Explain sparse attention" --stream --show-reasoning
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from llm_modal import cli

ENV_URL = "QWEN4UNCENSOREDGGUF_MODAL_URL"


def main() -> None:
    parser, subparsers = cli.build_parser(__doc__, ENV_URL)

    chat = subparsers.add_parser("chat", help="send a /v1/chat/completions request")
    chat.add_argument("prompt")
    chat.add_argument("--system", default="", help="optional system prompt")
    chat.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="PATH",
        help="image file to attach (repeatable; uses Qwen4's lossless BF16 mmproj)",
    )
    chat.add_argument(
        "--model",
        default=config.SERVED_MODEL_NAME,
        help=f"model id (default {config.SERVED_MODEL_NAME})",
    )
    chat.add_argument(
        "--reasoning-effort",
        choices=list(config.VALID_REASONING_EFFORTS),
        default=config.DEFAULT_REASONING_EFFORT,
        help="off | low | high (default) | xhigh",
    )
    chat.add_argument("--max-tokens", type=int, default=2048)
    chat.add_argument("--temperature", type=float, help="defaults to Qwen4's mode recipe")
    chat.add_argument("--top-p", type=float, help="defaults to Qwen4's mode recipe")
    chat.add_argument("--top-k", type=int, help="defaults to Qwen4's mode recipe")
    chat.add_argument("--presence-penalty", type=float, help="defaults to Qwen4's mode recipe")
    chat.add_argument("--seed", type=int)
    chat.add_argument("--stream", action="store_true", help="stream SSE tokens as they arrive")
    chat.add_argument(
        "--show-reasoning", action="store_true", help="print reasoning_content before the answer"
    )
    chat.add_argument("--timeout", type=float, default=600.0)

    args = parser.parse_args()
    url = cli.endpoint(args.url, ENV_URL)

    if args.command == "health":
        cli.cmd_health(url, api_key=args.api_key, timeout=args.timeout)
        return

    if args.command == "models":
        cli.cmd_models(url, api_key=args.api_key, timeout=args.timeout)
        return

    if args.command == "validate":
        cli.cmd_validate(url, config.SERVED_MODEL_NAME, api_key=args.api_key, timeout=args.timeout)
        return

    defaults = config.sampling_defaults(args.reasoning_effort)
    image_urls = [cli.encode_image_data_url(Path(p)) for p in args.image]
    payload = cli.build_chat_payload(
        model=args.model,
        prompt=args.prompt,
        system_prompt=args.system,
        image_data_urls=image_urls,
        temperature=(
            args.temperature if args.temperature is not None else float(defaults["temperature"])
        ),
        top_p=args.top_p if args.top_p is not None else float(defaults["top_p"]),
        top_k=args.top_k if args.top_k is not None else int(defaults["top_k"]),
        presence_penalty=(
            args.presence_penalty
            if args.presence_penalty is not None
            else float(defaults["presence_penalty"])
        ),
        max_tokens=args.max_tokens,
        seed=args.seed,
        reasoning_effort=args.reasoning_effort,
        stream=args.stream,
    )
    cli.cmd_chat(
        url,
        payload,
        api_key=args.api_key,
        timeout=args.timeout,
        show_reasoning=args.show_reasoning,
    )


if __name__ == "__main__":
    main()
