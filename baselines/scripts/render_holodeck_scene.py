"""Load and render a native Holodeck scene with its released AI2-THOR path."""

from __future__ import annotations

import argparse
from pathlib import Path

import compress_json

from ai2holodeck.generation.utils import get_top_down_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene = compress_json.load(str(args.scene))
    image = get_top_down_frame(scene, str(args.asset_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"SCENE_JSON={args.scene}")
    print(f"TOP_DOWN_IMAGE={args.output}")


if __name__ == "__main__":
    main()
