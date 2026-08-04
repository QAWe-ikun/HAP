"""Atomic HAP-100K v2 Phase-1 sample persistence."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image


class SampleSaver:
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.sample_counter = 0
        self.completed_ids = {
            split: self._read_jsonl_ids(self.output_dir / split / "metadata.pending.jsonl")
            for split in ("train", "val", "test")
        }

    @staticmethod
    def _read_jsonl_ids(path: Path) -> set:
        result = set()
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if record.get("sample_id"):
                        result.add(record["sample_id"])
        return result

    @staticmethod
    def _atomic_image(path: Path, array: np.ndarray):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        Image.fromarray(array).save(temporary, format="PNG")
        os.replace(temporary, path)

    @staticmethod
    def _append_jsonl(path: Path, record: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def save_scene_snapshot(self, scene_name: str, source_path: Path) -> tuple[str, str]:
        source = Path(source_path)
        payload = source.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        relative = Path("scenes") / f"{scene_name}.json"
        destination = self.output_dir / relative
        if not destination.exists() or hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".tmp")
            temporary.write_bytes(payload)
            os.replace(temporary, destination)
        return relative.as_posix(), digest

    def has_pending_sample(self, split: str, sample_id: str) -> bool:
        return sample_id in self.completed_ids[split]

    def save_pending_sample(
        self,
        split: str,
        scene_name: str,
        sample_id: str,
        before_image: np.ndarray,
        after_image: np.ndarray,
        object_image: np.ndarray,
        heatmap: np.ndarray,
        valid_mask: np.ndarray,
        metadata: dict,
    ) -> bool:
        if self.has_pending_sample(split, sample_id):
            return False
        scene_dir = self.output_dir / split / scene_name
        filenames = {
            "before_rgb": f"before_images/{sample_id}.png",
            "after_rgb": f"after_images/{sample_id}.png",
            "object_rgb": f"object_images/{sample_id}.png",
            "heatmap": f"heatmaps/{sample_id}.png",
            "valid_mask": f"valid_masks/{sample_id}.png",
        }
        arrays = {
            "before_rgb": np.asarray(before_image, dtype=np.uint8),
            "after_rgb": np.asarray(after_image, dtype=np.uint8),
            "object_rgb": np.asarray(object_image, dtype=np.uint8),
            "heatmap": np.clip(np.asarray(heatmap) * 255.0, 0, 255).astype(np.uint8),
            "valid_mask": (np.asarray(valid_mask) > 0).astype(np.uint8) * 255,
        }
        paths = {}
        for key, relative in filenames.items():
            self._atomic_image(scene_dir / relative, arrays[key])
            paths[key] = f"{scene_name}/{relative}"
        record = dict(metadata)
        record.update({
            "schema_version": "2.1",
            "sample_id": sample_id,
            "generation_status": "text_pending",
            "split": split,
            "scene_name": scene_name,
            "paths": paths,
        })
        self._append_jsonl(self.output_dir / split / "metadata.pending.jsonl", record)
        self.completed_ids[split].add(sample_id)
        self.sample_counter += 1
        return True

    def write_manifest(self, manifest: dict):
        output_path = self.output_dir / "manifest.json"
        temporary = output_path.with_name(output_path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, output_path)

    def write_scene_splits(self, scenes_by_split: Dict[str, List[str]]):
        split_dir = self.output_dir / "splits"
        split_dir.mkdir(parents=True, exist_ok=True)
        for split, scenes in scenes_by_split.items():
            output_path = split_dir / f"{split}_scenes.txt"
            temporary = output_path.with_name(output_path.name + ".tmp")
            with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
                handle.writelines(f"{scene}\n" for scene in scenes)
            os.replace(temporary, output_path)
