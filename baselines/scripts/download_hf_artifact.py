"""Resumable Hugging Face artifact downloader for HAP baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--repo-type", choices=("model", "dataset"), required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument(
        "--scene-count",
        type=int,
        default=0,
        help="For SAGE-10K, download the first N sorted scene zip archives plus kits.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    allow_patterns: list[str] | None = None

    if args.scene_count:
        if args.repo_id != "nvidia/SAGE-10k" or args.repo_type != "dataset":
            raise ValueError("--scene-count is only supported for nvidia/SAGE-10k")
        repo_files = HfApi().list_repo_files(args.repo_id, repo_type=args.repo_type)
        scene_archives = sorted(
            path for path in repo_files if path.startswith("scenes/") and path.endswith(".zip")
        )
        if len(scene_archives) < args.scene_count:
            raise RuntimeError(
                f"Requested {args.scene_count} scenes, but only found {len(scene_archives)} archives"
            )
        allow_patterns = ["README.md", "kits/**", *scene_archives[: args.scene_count]]
        print(
            f"Selected {args.scene_count} deterministic SAGE scene archives "
            f"from {len(scene_archives)} available archives.",
            flush=True,
        )

    args.destination.mkdir(parents=True, exist_ok=True)
    result = snapshot_download(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        local_dir=args.destination,
        allow_patterns=allow_patterns,
        max_workers=args.max_workers,
    )
    print(f"DOWNLOAD_COMPLETE {args.repo_id} {result}", flush=True)


if __name__ == "__main__":
    main()
