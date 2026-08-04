"""Cache the two released Holodeck retrieval encoders without generating a scene."""

from __future__ import annotations

import json
import os
from importlib.metadata import version
from pathlib import Path

import open_clip
from sentence_transformers import SentenceTransformer


def main() -> None:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    torch_home = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch"))
    print(f"HF_HOME={hf_home}")
    print(f"TORCH_HOME={torch_home}")

    print("Caching OpenCLIP ViT-L-14 / laion2b_s32b_b82k...")
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="laion2b_s32b_b82k", device="cpu"
    )
    del model

    print("Caching sentence-transformers/all-mpnet-base-v2...")
    model = SentenceTransformer("all-mpnet-base-v2", device="cpu")
    del model

    model_root = Path(
        os.environ.get(
            "HAP_BASELINE_MODEL_ROOT", "/mnt/f/models/HAP/baselines"
        )
    ) / "holodeck"
    model_root.mkdir(parents=True, exist_ok=True)
    metadata_path = model_root / "retrieval_encoders.json"
    metadata_path.write_text(
        json.dumps(
            {
                "open_clip": {
                    "architecture": "ViT-L-14",
                    "pretrained": "laion2b_s32b_b82k",
                    "package_version": version("open-clip-torch"),
                },
                "sentence_transformer": {
                    "model": "sentence-transformers/all-mpnet-base-v2",
                    "package_version": version("sentence-transformers"),
                },
                "hf_home": str(hf_home),
                "torch_home": str(torch_home),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"MODEL_METADATA={metadata_path}")
    print("Holodeck retrieval encoders are cached.")


if __name__ == "__main__":
    main()
