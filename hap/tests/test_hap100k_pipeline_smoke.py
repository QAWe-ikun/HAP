import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import trimesh
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "script"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pretreatment.data_generator import HeatmapDataGenerator  # noqa: E402
from pretreatment.dataset import HeatmapPlacementDataset  # noqa: E402


def _write_asset(root: Path, asset_id: str, extents):
    asset_dir = root / asset_id
    asset_dir.mkdir(parents=True)
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation([0.0, extents[1] / 2, 0.0])
    mesh.export(asset_dir / "normalized_model.glb")


def test_phase1_writes_v2_pending_record_and_camera_aligned_assets():
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        scene_dir = root / "scenes"
        model_dir = root / "models"
        output_dir = root / "output"
        scene_dir.mkdir()
        _write_asset(model_dir, "chair_asset", [0.5, 0.8, 0.5])
        _write_asset(model_dir, "table_asset", [0.8, 0.7, 0.8])
        scene = {
            "bounds_bottom": [[0, 0, 0], [4, 0, 0], [4, 0, 4], [0, 0, 4]],
            "objects": [
                {"jid": "chair_asset", "desc": "chair", "pos": [1.0, 0.0, 1.0], "rot": [0, 0, 0, 1], "size": [0.5, 0.8, 0.5]},
                {"jid": "table_asset", "desc": "table", "pos": [3.0, 0.0, 3.0], "rot": [0, 0, 0, 1], "size": [0.8, 0.7, 0.8]},
            ],
        }
        with open(scene_dir / "scene_smoke.json", "w", encoding="utf-8") as handle:
            json.dump(scene, handle)
        config = {
            "data": {"scene_dir": str(scene_dir), "model_dir": str(model_dir), "output_dir": str(output_dir)},
            "generation": {
                "scene_image_size": 128,
                "object_image_size": 96,
                "heatmap_size": 128,
                "max_object_nums": 2,
                "max_scenes": 1,
                "target_samples": {"train": 4, "val": 0, "test": 0},
                "split_ratio": {"train": 1.0, "val": 0.0, "test": 0.0},
                "trajectory": {"min_removed_objects": 2, "order": "support_dag_footprint_desc"},
                "augmentation": {"translations_per_object": 0},
                "heatmap": {
                    "radius_m": 1.0,
                    "truncate_sigma": 3.0,
                    "validity_grid_size": 12,
                    "visibility_tolerance_m": 0.15,
                },
                "vlm": {"backend": "api", "cache_enabled": False},
            },
        }
        counts = HeatmapDataGenerator(config).run_phase1()
        assert counts["train"] > 0
        pending_path = output_dir / "train" / "metadata.pending.jsonl"
        records = [json.loads(line) for line in pending_path.read_text(encoding="utf-8").splitlines()]
        record = records[0]
        assert record["schema_version"] == "2.0"
        assert record["generation_status"] == "text_pending"
        assert record["camera"]["projection"] == "perspective"
        assert record["heatmap"]["source_space"] == "3d_support_plane"
        assert record["heatmap"]["resolution_hw"] == [128, 128]
        assert record["heatmap"]["diameter_m"] == 2.0
        assert record["heatmap"]["radius_m"] == 1.0
        assert record["heatmap"]["sigma_world_m"] == 1.0 / 3.0
        assert record["validation"]["target_anchor_unoccluded"] is True
        assert record["augmentation"]["rotation_changed"] is False
        for relative in record["paths"].values():
            assert (output_dir / "train" / relative).exists()
        assert Image.open(output_dir / "train" / record["paths"]["before_rgb"]).size == (128, 128)
        assert Image.open(output_dir / "train" / record["paths"]["object_rgb"]).size == (96, 96)
        assert Image.open(output_dir / "train" / record["paths"]["heatmap"]).size == (128, 128)

        class FakeVLMClient:
            api_model = "qwen3.7-max-test"

            def _load_model(self):
                return None

            def get_cached_or_generate_structured_batch(self, items):
                return [
                    {
                        "instruction": "Please place the target on its specified support.",
                        "expressed_relations": [
                            [
                                item["instruction_spec"]["support"]["relation"],
                                item["instruction_spec"]["support"]["reference_id"],
                            ],
                            *[
                            [relation["type"], relation["reference_id"]]
                            for relation in item["instruction_spec"]["relations"]
                            ],
                        ],
                        "mentioned_reference_ids": item["instruction_spec"]["mentioned_reference_ids"],
                    }
                    for item in items
                ]

        generator = HeatmapDataGenerator(config)
        generator.vlm_client = FakeVLMClient()
        totals = generator.run_phase2(vlm_batch_size=2, splits=["train"])
        assert totals["complete"] == counts["train"]
        completed = HeatmapPlacementDataset(output_dir, split="train", image_size=64, mask_size=64)
        assert len(completed) == counts["train"]
        item = completed[0]
        assert item["room_image"].shape == (3, 64, 64)
        assert item["mask"].shape == (1, 64, 64)
