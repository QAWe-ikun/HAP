"""Verify that the unified workspace resolves every required HAP model locally."""

from __future__ import annotations

import os
import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
HAP_SOURCE_ROOT = WORKSPACE_ROOT / "hap"
HAP_MODEL_ROOT = Path(os.environ.get("HAP_MODEL_ROOT", "/mnt/f/models/HAP")).expanduser()
os.environ.setdefault("HAP_MODEL_ROOT", str(HAP_MODEL_ROOT))
os.environ.setdefault("HAP_CHECKPOINT_ROOT", str(HAP_MODEL_ROOT / "checkpoints"))
os.environ.setdefault(
    "HAP_SIGLIP_MODEL",
    str(HAP_MODEL_ROOT / "ckpt" / "google" / "siglip-so400m-patch14-384"),
)
os.environ.setdefault(
    "HAP_DINOV2_MODEL",
    str(HAP_MODEL_ROOT / "ckpt" / "facebook" / "dinov2-base"),
)
os.environ.setdefault(
    "HAP_CHECKPOINT",
    str(HAP_MODEL_ROOT / "checkpoints" / "heatmap_dinov2_twoway_hd256" / "best_peak.pth"),
)
sys.path.insert(0, str(HAP_SOURCE_ROOT))

from utils.placement_heatmap import resolve_dinov2_model, resolve_siglip_model


def require_path(label: str, value: str | None, *, directory: bool) -> Path:
    if not value:
        raise RuntimeError(f"{label} is not configured")
    path = Path(value).expanduser()
    valid = path.is_dir() if directory else path.is_file()
    if not valid:
        raise FileNotFoundError(f"{label} is missing: {path}")
    print(f"[ok] {label}: {path}")
    return path


def main() -> None:
    require_path("HAP_MODEL_ROOT", os.environ.get("HAP_MODEL_ROOT"), directory=True)
    require_path("SigLIP", resolve_siglip_model(), directory=True)
    require_path("DINOv2", resolve_dinov2_model(), directory=True)
    require_path("HAP checkpoint", os.environ.get("HAP_CHECKPOINT"), directory=False)


if __name__ == "__main__":
    main()
