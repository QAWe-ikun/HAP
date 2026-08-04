"""PyTorch dataset for completed HAP-100K v2 samples."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class HeatmapPlacementDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        image_size: int = 512,
        mask_size: int = 512,
        normalize: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.split_dir = self.data_dir / split
        self.image_size = int(image_size)
        self.mask_size = int(mask_size)
        self.normalize = bool(normalize)
        metadata_path = self.split_dir / "metadata.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"completed HAP-100K metadata is missing: {metadata_path}")
        self.samples = []
        with open(metadata_path, "r", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("generation_status") == "complete" and record.get("validation", {}).get("vlm_contract_valid"):
                    self.samples.append(record)

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_rgb(path: Path, size: int) -> np.ndarray:
        image = Image.open(path).convert("RGB")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32)

    @staticmethod
    def _load_heatmap(path: Path, size: int) -> np.ndarray:
        image = Image.open(path).convert("L")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0

    def __getitem__(self, index: int) -> Dict:
        sample = self.samples[index]
        room = self._load_rgb(self.split_dir / sample["paths"]["before_rgb"], self.image_size)
        obj = self._load_rgb(self.split_dir / sample["paths"]["object_rgb"], self.image_size)
        heatmap = self._load_heatmap(self.split_dir / sample["paths"]["heatmap"], self.mask_size)
        if self.normalize:
            room = room / 127.5 - 1.0
            obj = obj / 127.5 - 1.0
        return {
            "room_image": torch.from_numpy(room.transpose(2, 0, 1)).float(),
            "object_image": torch.from_numpy(obj.transpose(2, 0, 1)).float(),
            "mask": torch.from_numpy(heatmap).float().unsqueeze(0),
            "object_desc": sample["text"]["instruction"],
            "sample_id": sample["sample_id"],
            "scene_name": sample["scene_name"],
            "camera": sample["camera"],
            "support": sample["support"],
            "target": sample["target"],
        }


def collate_fn(batch: List[Dict]) -> Dict:
    return {
        "room_image": torch.stack([item["room_image"] for item in batch]),
        "object_image": torch.stack([item["object_image"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "object_desc": [item["object_desc"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
        "scene_name": [item["scene_name"] for item in batch],
        "camera": [item["camera"] for item in batch],
        "support": [item["support"] for item in batch],
        "target": [item["target"] for item in batch],
    }
