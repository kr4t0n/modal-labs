"""Fetching pinned Hugging Face model snapshots into a Modal Volume.

Unlike single-file diffusion checkpoints, a sharded LLM repository ships tens
of files (safetensors shards, index JSON, custom tokenizer Python files,
optional speculative draft subdirectory, and upstream LICENSE files). Fetching
the whole repository at a pinned commit SHA into a Volume keeps serving
containers offline at cold start and guarantees every replica loads the exact
same revision.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

REVISION_MARKER = ".revision"


@dataclass(frozen=True)
class HuggingFaceRepo:
    """A Hugging Face model repository pinned to an exact git commit SHA."""

    repo_id: str
    # Always pin a commit SHA rather than floating `main`: an upstream re-upload
    # would otherwise change weights or tokenizer code silently on next fetch.
    revision: str
    destination: str
    gated: bool = False
    allow_patterns: tuple[str, ...] = ()
    ignore_patterns: tuple[str, ...] = ()


def is_snapshot_ready(target: Path, expected_revision: str, required_files: Sequence[str]) -> bool:
    marker = target / REVISION_MARKER
    if not marker.is_file():
        return False
    if marker.read_text(encoding="utf-8").strip() != expected_revision:
        return False
    return all((target / rel).is_file() for rel in required_files)


def download_repo(
    repo: HuggingFaceRepo,
    models_dir: str,
    *,
    required_files: Sequence[str] = ("config.json",),
    force: bool = False,
) -> str:
    """Snapshot `repo` into `{models_dir}/{repo.destination}`, idempotently."""
    target = Path(models_dir, repo.destination)
    if not force and is_snapshot_ready(target, repo.revision, required_files):
        print(f"have {repo.destination} @ {repo.revision[:12]}, skipping")
        return str(target)

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    target.mkdir(parents=True, exist_ok=True)
    # Remove any stale marker before fetching so an interrupted download never
    # masquerades as complete on the next run.
    (target / REVISION_MARKER).unlink(missing_ok=True)

    print(f"fetching {repo.repo_id} @ {repo.revision[:12]} -> {target} ...")
    kwargs: dict = {
        "repo_id": repo.repo_id,
        "revision": repo.revision,
        "local_dir": str(target),
        "force_download": force,
    }
    if repo.allow_patterns:
        kwargs["allow_patterns"] = list(repo.allow_patterns)
    if repo.ignore_patterns:
        kwargs["ignore_patterns"] = list(repo.ignore_patterns)

    try:
        snapshot_download(**kwargs)
    except GatedRepoError as exc:
        raise RuntimeError(
            f"{repo.repo_id} is gated. Accept the licence at "
            f"https://huggingface.co/{repo.repo_id} using the account that owns "
            "HF_TOKEN, then re-run."
        ) from exc

    missing = [name for name in required_files if not (target / name).is_file()]
    if missing:
        raise RuntimeError(
            f"snapshot of {repo.repo_id} @ {repo.revision} finished without expected files: "
            + ", ".join(missing)
        )

    (target / REVISION_MARKER).write_text(f"{repo.revision}\n", encoding="utf-8")
    return str(target)
