"""Create a tiny deterministic drop-and-settle fixture for Isaac Sim 6.x.

The fixture contains a static floor box and a dynamic 10 cm cube released
25 cm above it.  It is intentionally independent of the training dataset so
that a new Windows Isaac Sim installation can be checked before queue jobs are
submitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


BOX_FACES = np.asarray(
    [
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
        [0, 5, 1],
        [0, 4, 5],
        [1, 6, 2],
        [1, 5, 6],
        [2, 7, 3],
        [2, 6, 7],
        [3, 4, 0],
        [3, 7, 4],
    ],
    dtype=np.int64,
)


def _box_vertices(minimum: tuple[float, float, float], maximum: tuple[float, float, float]) -> np.ndarray:
    x0, y0, z0 = minimum
    x1, y1, z1 = maximum
    return np.asarray(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    geometry_path = output_dir / "geometry.npz"
    manifest_path = output_dir / "manifest.json"
    np.savez_compressed(
        geometry_path,
        scene_vertices=_box_vertices((-1.0, -0.1, -1.0), (1.0, 0.0, 1.0)),
        scene_faces=BOX_FACES,
        target_vertices=_box_vertices((-0.05, 0.0, -0.05), (0.05, 0.1, 0.05)),
        target_faces=BOX_FACES,
        original_to_prepared=np.eye(4, dtype=np.float64),
    )
    manifest = {
        "schema": "hap_place_isaac_manifest_v2",
        "sample_id": "isaac-sim-6-smoke-cube",
        "geometry_npz": geometry_path.name,
        "result_json": "result.json",
        "debug_usd": "settled.usda",
        "release_bottom_world_xyz": [0.0, 0.25, 0.0],
        "simulation_seconds": 3.0,
        "physics_hz": 120.0,
        "stable_frames": 30,
        "support_frames": 30,
        "linear_velocity_threshold": 0.01,
        "angular_velocity_threshold": 0.05,
        "support_normal_min_dot": 0.7,
        "support_contact_height_tolerance": 0.03,
        "penetration_threshold": 0.005,
        "tilt_threshold_degrees": 15.0,
        "max_horizontal_displacement": 0.1,
        "mass": 0.1,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
