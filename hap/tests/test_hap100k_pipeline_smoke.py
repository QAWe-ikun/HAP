import json
import hashlib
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
        _write_asset(model_dir, "stool_asset", [0.45, 0.5, 0.45])
        _write_asset(model_dir, "cabinet_asset", [0.6, 0.9, 0.5])
        scene = {
            "bounds_bottom": [[0, 0, 0], [4, 0, 0], [4, 0, 4], [0, 0, 4]],
            "objects": [
                {"jid": "chair_asset", "desc": "chair", "pos": [1.0, 0.0, 1.0], "rot": [0, 0, 0, 1], "size": [0.5, 0.8, 0.5]},
                {"jid": "table_asset", "desc": "table", "pos": [3.0, 0.0, 3.0], "rot": [0, 0, 0, 1], "size": [0.8, 0.7, 0.8]},
                {"jid": "stool_asset", "desc": "stool", "pos": [1.0, 0.0, 3.0], "rot": [0, 0, 0, 1], "size": [0.45, 0.5, 0.45]},
                {"jid": "cabinet_asset", "desc": "cabinet", "pos": [3.0, 0.0, 1.0], "rot": [0, 0, 0, 1], "size": [0.6, 0.9, 0.5]},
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
                "min_scene_objects": 2,
                "min_remaining_objects": 2,
                "max_scenes": 1,
                "target_samples": {"train": 4, "val": 0, "test": 0},
                "split_ratio": {"train": 1.0, "val": 0.0, "test": 0.0},
                "trajectory": {"min_removed_objects": 2, "order": "support_dag_footprint_desc"},
                "augmentation": {"translations_per_object": 0},
                "camera": {
                    "variants_per_pose": 2,
                    "position_mode": "candidate_focus_large_orbit",
                    "min_view_angle_degrees": 60.0,
                    "failure_budget_multiplier": 2.0,
                    "focus_jitter_ratio": 0.02,
                },
                "heatmap": {
                    "radius_m": 1.0,
                    "truncate_sigma": 3.0,
                    "validity_grid_size": 12,
                    "visibility_tolerance_m": 0.15,
                },
                "relations": {"min_visible_pixels": 4},
                "vlm": {"backend": "api", "cache_enabled": False},
            },
        }
        phase1_generator = HeatmapDataGenerator(config)
        assert phase1_generator.max_camera_failures_per_pose == 4
        counts = phase1_generator.run_phase1()
        assert counts["train"] > 0
        manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["camera"]["sampling_policy"] == "stream_until_variants_or_failure_limit"
        assert manifest["camera"]["failure_budget_multiplier"] == 2.0
        assert manifest["camera"]["max_failed_view_samples_per_pose"] == 4
        assert manifest["camera"]["dataset_top_up_to_split_target"] is True
        pending_path = output_dir / "train" / "metadata.pending.jsonl"
        records = [json.loads(line) for line in pending_path.read_text(encoding="utf-8").splitlines()]
        record = records[0]
        assert record["schema_version"] == "2.1"
        assert record["generation_status"] == "text_pending"
        assert record["camera"]["projection"] == "perspective"
        assert record["camera"]["framing"]["mode"] == "candidate_focus_large_orbit"
        assert record["validation"]["camera_focus_mode"] == "candidate_bounds_center"
        assert record["validation"]["camera_view_angle_valid"] is True
        assert record["heatmap"]["source_space"] == "3d_support_plane"
        assert record["heatmap"]["resolution_hw"] == [128, 128]
        assert record["heatmap"]["diameter_m"] == 2.0
        assert record["heatmap"]["radius_m"] == 1.0
        assert record["heatmap"]["sigma_world_m"] == 1.0 / 3.0
        assert record["heatmap"]["mask_application"] == "collision_and_depth_first"
        assert record["heatmap"]["support_parser_mask"] == "none"
        assert record["heatmap"]["validity_grid_size"] == 12
        assert record["heatmap"]["validity_resampling"] == "four_corner_cell_and"
        assert record["validation"]["target_anchor_unoccluded"] is True
        assert record["validation"]["relation_references_visible"] is True
        assert all(
            pixels >= 4
            for pixels in record["validation"]["relation_reference_visible_pixels"].values()
        )
        assert {
            relation["reference_id"]
            for relation in record["instruction_spec"]["relations"]
        }.issubset(set(record["instruction_spec"]["visible_reference_ids"]))
        assert record["augmentation"]["rotation_changed"] is False
        assert record["trajectory"]["scene_object_count"] == 4
        assert record["trajectory"]["initial_remaining_object_count"] == 2
        assert record["trajectory"]["initial_remaining_object_count"] >= record["trajectory"]["min_remaining_object_count"]
        scene_state = record["scene_state"]
        scene_edit = record["scene_edit"]
        target_id = record["target"]["geom_name"]
        assert scene_edit["operation"] == "add_object"
        assert target_id not in scene_state["before"]["visible_object_ids"]
        assert target_id in scene_state["before"]["excluded_object_ids"]
        assert set(scene_state["after"]["visible_object_ids"]) == {
            *scene_state["before"]["visible_object_ids"],
            target_id,
        }
        assert scene_edit["object"]["geom_name"] == target_id
        assert scene_edit["object"]["translation_xyz"] == record["target"]["final_object_origin_xyz"]
        assert scene_edit["object"]["rotation_xyzw"] == record["target"]["rotation_xyzw"]
        assert scene_edit["object"]["transform_order"] == ["scale", "rotate", "translate"]
        asset_path = model_dir / scene_edit["object"]["asset_relative_path"]
        assert asset_path.exists()
        scene_snapshot = output_dir / scene_state["scene_ref"]
        assert scene_snapshot.exists()
        assert hashlib.sha256(scene_snapshot.read_bytes()).hexdigest() == scene_state["scene_sha256"]

        snapshot_data = json.loads(scene_snapshot.read_text(encoding="utf-8"))
        full_scene, rebuilt_objects = phase1_generator.scene_builder.build_scene(snapshot_data)
        before_ids = set(scene_state["before"]["visible_object_ids"])
        for rebuilt in rebuilt_objects:
            if rebuilt.geom_name not in before_ids:
                full_scene.delete_geometry(rebuilt.geom_name)
        rebuilt_target = next(item for item in rebuilt_objects if item.geom_name == target_id)
        rebuilt_after = phase1_generator._scene_with_candidate(
            full_scene,
            rebuilt_target,
            scene_edit["object"]["translation_xyz"],
        )
        assert target_id not in full_scene.geometry
        assert target_id in rebuilt_after.geometry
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
