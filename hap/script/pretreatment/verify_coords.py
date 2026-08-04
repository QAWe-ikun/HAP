#!/usr/bin/env python3
"""Verify HAP-100K v2 camera/heatmap alignment from completed metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def verify_split(data_dir: Path, split: str, limit: int | None = None) -> dict:
    split_dir = data_dir / split
    metadata_path = split_dir / "metadata.jsonl"
    records = []
    with open(metadata_path, "r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("generation_status") == "complete":
                records.append(record)
            if limit is not None and len(records) >= limit:
                break
    errors = []
    peak_errors = []
    for record in records:
        heatmap_path = split_dir / record["paths"]["heatmap"]
        before_path = split_dir / record["paths"]["before_rgb"]
        heatmap = np.asarray(Image.open(heatmap_path).convert("L"), dtype=np.float32) / 255.0
        before = Image.open(before_path)
        expected = tuple(record["heatmap"]["resolution_hw"])[::-1]
        if heatmap.shape[::-1] != expected or before.size != expected:
            errors.append((record["sample_id"], "resolution"))
            continue
        if float(heatmap.max()) <= 0:
            errors.append((record["sample_id"], "empty_heatmap"))
            continue
        row, col = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        u, v = record["heatmap"]["projected_peak_uv"]
        peak_errors.append(float(np.hypot(col - u, row - v)))
    return {
        "split": split,
        "checked": len(records),
        "errors": errors,
        "mean_peak_error_px": float(np.mean(peak_errors)) if peak_errors else None,
        "max_peak_error_px": float(np.max(peak_errors)) if peak_errors else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    reports = [
        verify_split(args.data_dir, split.strip(), args.limit)
        for split in args.splits.split(",") if split.strip()
    ]
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    if any(report["errors"] for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
