"""Verify and record one newly generated Holodeck-Qwen native scene."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--marker", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--enable-thinking", required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-p", type=float, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    marker_time = args.marker.stat().st_mtime_ns
    scenes = sorted(
        (
            path
            for path in args.output_dir.rglob("*.json")
            if not path.name.endswith(".run.json")
            and path.stat().st_mtime_ns > marker_time
        ),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if not scenes:
        raise RuntimeError(
            "Holodeck returned without creating a new scene JSON; inspect the "
            "preceding upstream error"
        )

    scene_path = scenes[0]
    image_path = scene_path.with_suffix(".png")
    if not image_path.is_file() or image_path.stat().st_mtime_ns <= marker_time:
        raise RuntimeError(f"New native render is missing for {scene_path}")

    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    objects = scene.get("objects")
    if not isinstance(objects, list) or not objects:
        raise RuntimeError(f"Generated scene has no objects: {scene_path}")
    required = {"assetId", "position", "rotation"}
    invalid = [index for index, obj in enumerate(objects) if not required <= obj.keys()]
    if invalid:
        raise RuntimeError(
            f"Generated objects lack native pose fields at indices {invalid}: {scene_path}"
        )

    metadata_path = scene_path.with_suffix(".run.json")
    metadata_path.write_text(
        json.dumps(
            {
                "variant": "Holodeck-Qwen3.7-Max",
                "provider": "Alibaba Cloud Model Studio",
                "model": args.model,
                "base_url": args.base_url,
                "enable_thinking": args.enable_thinking.lower() == "true",
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": 2048,
                "layout_solver": "released DFS",
                "scene_json": str(scene_path),
                "top_down_image": str(image_path),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"NATIVE_SCENE_JSON={scene_path}")
    print(f"NATIVE_TOP_DOWN_IMAGE={image_path}")
    print(f"RUN_METADATA={metadata_path}")


if __name__ == "__main__":
    main()
