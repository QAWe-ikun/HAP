#!/usr/bin/env python3
"""Report SAGE dependency readiness without importing heavyweight models."""

from importlib.util import find_spec
import os
from pathlib import Path


GROUPS = {
    "client": {
        "openai": "openai",
        "mcp": "mcp",
        "anthropic": "anthropic",
        "dotenv": "python-dotenv",
        "PIL": "pillow",
        "loguru": "loguru",
        "requests": "requests",
    },
    "scene-server": {
        "numpy": "numpy",
        "scipy": "scipy",
        "cv2": "opencv-python-headless",
        "torch": "torch",
        "torchvision": "torchvision",
        "trimesh": "trimesh",
        "shapely": "shapely",
        "rtree": "rtree",
        "open3d": "open3d",
        "open_clip": "open-clip-torch",
        "sentence_transformers": "sentence-transformers",
        "compress_json": "compress-json",
        "compress_pickle": "compress-pickle",
        "editdistance": "editdistance",
        "plyfile": "plyfile",
        "xatlas": "xatlas",
        "manifold3d": "manifold3d",
        "pygltflib": "pygltflib",
    },
    "matfuse": {
        "einops": "einops",
        "omegaconf": "omegaconf",
        "extcolors": "extcolors",
        "Pylette": "Pylette",
        "pytorch_lightning": "pytorch-lightning",
        "torchmetrics": "torchmetrics",
        "torch_fidelity": "torch-fidelity",
        "webdataset": "webdataset",
        "wandb": "wandb",
        "kornia": "kornia",
        "clip": "openai-clip",
    },
    "compiled-3d": {
        "pytorch3d": "pytorch3d",
        "nvdiffrast": "nvdiffrast",
    },
}


missing = []
for group, modules in GROUPS.items():
    print(f"\n[{group}]")
    for module, package in modules.items():
        available = find_spec(module) is not None
        print(f"{'OK  ' if available else 'MISS'} {module}")
        if not available:
            missing.append(package)

print("\n[matfuse-source]")
taming_dir = Path(
    os.getenv(
        "TAMING_TRANSFORMERS_DIR",
        "/mnt/f/models/SAGE/sources/taming-transformers",
    )
) / "taming"
print(f"{'OK  ' if taming_dir.is_dir() else 'MISS'} taming-transformers source: {taming_dir.parent}")
if not taming_dir.is_dir():
    missing.append("taming-transformers-source")
print("\nMissing dependencies:")
print(" ".join(dict.fromkeys(missing)) if missing else "none")
print("\n[optional-rendering]")
print(f"{'OK  ' if find_spec('bpy') is not None else 'SKIP'} bpy (only required by offline Blender evaluation/render scripts)")
raise SystemExit(bool(missing))
