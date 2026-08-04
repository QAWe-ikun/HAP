"""HAP-100K v2 two-phase dataset generator."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import warnings
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import tqdm
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from .components.conservative_sat import ConservativeSATValidator
from .components.perspective_renderer import PerspectiveRenderer
from .components.relation_structurer import RelationStructurer
from .components.sample_saver import SampleSaver
from .components.scene_builder import SceneBuilder
from .components.support_plane_heatmap import SupportPlaneHeatmapGenerator
from .components.support_resolver import SupportResolver
from .components.translation_augmenter import TranslationAugmenter
from .components.vlm_client import VLMClient

if not os.environ.get("PYOPENGL_PLATFORM"):
    os.environ["PYOPENGL_PLATFORM"] = "egl"

warnings.filterwarnings("ignore", category=UserWarning, module="trimesh")
warnings.filterwarnings("ignore", category=UserWarning, module="pyrender")

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = LOG_DIR / f"generate_hap100k_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logger = logging.getLogger("HAP100KDataGenerator")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(file_handler)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(console_handler)

SPLITS = ("train", "val", "test")


def _json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


class HeatmapDataGenerator:
    """Generate HAP-100K v2 geometry supervision and API-verbalized text."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        data = config.get("data", {})
        generation = config.get("generation", {})
        self.scene_dir = Path(data.get("scene_dir", ""))
        self.model_dir = Path(data.get("model_dir", ""))
        self.output_dir = Path(data.get("output_dir", ""))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            (self.output_dir / split).mkdir(parents=True, exist_ok=True)

        self.seed = int(generation.get("seed", 42))
        self.max_scenes = generation.get("max_scenes")
        self.max_object_nums = int(generation.get("max_object_nums", 5))
        self.min_scene_objects = max(2, int(generation.get("min_scene_objects", 2)))
        self.min_remaining_objects = max(2, int(generation.get("min_remaining_objects", 2)))
        legacy_image_size = generation.get("image_size")
        self.scene_image_size = int(
            generation.get("scene_image_size", legacy_image_size if legacy_image_size is not None else 512)
        )
        self.object_image_size = int(
            generation.get("object_image_size", legacy_image_size if legacy_image_size is not None else 384)
        )
        self.heatmap_size = int(
            generation.get("heatmap_size", legacy_image_size if legacy_image_size is not None else 512)
        )
        if self.heatmap_size != self.scene_image_size:
            raise ValueError(
                "heatmap_size must match scene_image_size for camera-aligned supervision"
            )
        self.target_samples = {
            key: int(generation.get("target_samples", {}).get(key, value))
            for key, value in {"train": 80000, "val": 10000, "test": 10000}.items()
        }
        self.phase1_reserve_factor = max(1.0, float(generation.get("phase1_reserve_factor", 1.10)))
        self.geometry_target_samples = {
            split: int(math.ceil(count * self.phase1_reserve_factor)) if count > 0 else 0
            for split, count in self.target_samples.items()
        }
        split_ratio = generation.get("split_ratio", {"train": 0.8, "val": 0.1, "test": 0.1})
        self.train_ratio = float(split_ratio.get("train", 0.8))
        self.val_ratio = float(split_ratio.get("val", 0.1))

        self.scene_builder = SceneBuilder(self.model_dir)
        support_cfg = generation.get("support", {})
        self.support_resolver = SupportResolver(
            room_height=support_cfg.get("room_height", 2.8),
            contact_tolerance=support_cfg.get("contact_tolerance", 0.08),
            wall_distance=support_cfg.get("wall_distance", 0.25),
            ceiling_contact_tolerance=support_cfg.get(
                "ceiling_contact_tolerance", 0.08
            ),
        )
        geometry_cfg = generation.get("geometry", {})
        self.validator = ConservativeSATValidator(
            collision_clearance=geometry_cfg.get("collision_clearance", 0.005),
            contact_tolerance=support_cfg.get("contact_tolerance", 0.08),
        )
        augmentation_cfg = generation.get("augmentation", {})
        self.augmenter = TranslationAugmenter(
            validator=self.validator,
            translations_per_object=augmentation_cfg.get("translations_per_object", 1),
            max_attempts=augmentation_cfg.get("max_attempts", 64),
            min_translation_m=augmentation_cfg.get("min_translation_m", 0.25),
            min_pair_distance_m=augmentation_cfg.get("min_pair_distance_m", 0.25),
        )
        camera_cfg = generation.get("camera", {})
        self.camera_variants = max(1, int(camera_cfg.get("variants_per_pose", 1)))
        self.min_view_angle_degrees = float(
            camera_cfg.get("min_view_angle_degrees", 60.0)
        )
        self.camera_failure_budget_multiplier = max(
            1.0, float(camera_cfg.get("failure_budget_multiplier", 2.0))
        )
        self.max_camera_failures_per_pose = max(
            1,
            int(math.ceil(
                self.camera_variants * self.camera_failure_budget_multiplier
            )),
        )
        if not 0.0 <= self.min_view_angle_degrees <= 180.0:
            raise ValueError("min_view_angle_degrees must be in [0, 180]")
        self.renderer = PerspectiveRenderer(
            image_size=self.scene_image_size,
            vertical_fov_degrees=camera_cfg.get("vertical_fov_degrees", 55.0),
            yaw_jitter_degrees=tuple(camera_cfg.get("yaw_jitter_degrees", [-8.0, 8.0])),
            pitch_jitter_degrees=tuple(camera_cfg.get("pitch_jitter_degrees", [-5.0, 5.0])),
            roll_jitter_degrees=tuple(camera_cfg.get("roll_jitter_degrees", [-2.0, 2.0])),
            zoom_jitter=tuple(camera_cfg.get("zoom_jitter", [0.9, 1.1])),
            room_height=support_cfg.get("room_height", 2.8),
            room_bbox_coverage_ratio=camera_cfg.get("room_bbox_coverage_ratio", 1.15),
            focus_jitter_ratio=camera_cfg.get("focus_jitter_ratio", 0.05),
            room_diagonal_margin_ratio=camera_cfg.get("room_diagonal_margin_ratio", 0.02),
            framing_mode=camera_cfg.get("position_mode", "candidate_focus_large_orbit"),
        )
        self.object_renderer = PerspectiveRenderer(image_size=self.object_image_size)
        heatmap_cfg = generation.get("heatmap", {})
        self.heatmap_generator = SupportPlaneHeatmapGenerator(
            heatmap_size=self.heatmap_size,
            radius_m=heatmap_cfg.get("radius_m", 1.0),
            truncate_sigma=heatmap_cfg.get("truncate_sigma", 3.0),
            validity_grid_size=heatmap_cfg.get("validity_grid_size", 64),
            visibility_tolerance_m=heatmap_cfg.get("visibility_tolerance_m", 0.08),
        )
        relation_cfg = generation.get("relations", {})
        self.relation_structurer = RelationStructurer(
            near_distance_m=relation_cfg.get("near_distance_m", 1.5),
            max_relations=relation_cfg.get("max_relations", 2),
        )
        self.min_reference_visible_pixels = max(
            1, int(relation_cfg.get("min_visible_pixels", 64))
        )
        self.sample_saver = SampleSaver(self.output_dir)
        self.phase1_counters = {
            split: {
                "scenes": 0,
                "support_ready": 0,
                "scene_object_filter_rejected": 0,
                "remaining_object_filter_rejected": 0,
                "geometry_ready": 0,
                "geometry_rejected": 0,
                "render_retry": 0,
                "heatmap_retry": 0,
                "occlusion_retry": 0,
                "out_of_frame_retry": 0,
                "reference_visibility_retry": 0,
                "camera_angle_retry": 0,
                "camera_framing_retry": 0,
                "camera_candidate_exhausted": 0,
                "text_pending": len(self.sample_saver.completed_ids[split]),
            }
            for split in SPLITS
        }

        trajectory = generation.get("trajectory", {})
        self.trajectory_min_objects = int(trajectory.get("min_removed_objects", 2))
        self.trajectory_order = trajectory.get("order", "support_dag_footprint_desc")

        vlm = generation.get("vlm", {})
        self.vlm_client = VLMClient(
            backend=vlm.get("backend", "api"),
            max_tokens=vlm.get("max_tokens", 256),
            temperature=vlm.get("temperature", 0.2),
            cache_enabled=vlm.get("cache_enabled", True),
            cache_path=self.output_dir / "cache" / "vlm_desc_cache.json",
            api_base_url=vlm.get("api_base_url") or None,
            api_key_env=vlm.get("api_key_env", "DASHSCOPE_API_KEY"),
            api_model=vlm.get("api_model", "qwen3.7-max-2026-06-08"),
            api_workers=vlm.get("api_workers", 8),
            api_timeout=vlm.get("api_timeout", 120),
            api_max_retries=vlm.get("api_max_retries", 5),
            api_image_size=vlm.get("api_image_size", 768),
            enable_thinking=vlm.get("enable_thinking", False),
            env_file=vlm.get("env_file") or None,
        )

    @staticmethod
    def _stable_seed(*parts) -> int:
        digest = hashlib.sha256(":".join(map(str, parts)).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little")

    @staticmethod
    def _view_angle_degrees(
        first_position: Sequence[float],
        second_position: Sequence[float],
        focus: Sequence[float],
    ) -> float:
        focus = np.asarray(focus, dtype=np.float64)
        first = np.asarray(first_position, dtype=np.float64) - focus
        second = np.asarray(second_position, dtype=np.float64) - focus
        first_norm = np.linalg.norm(first)
        second_norm = np.linalg.norm(second)
        if first_norm <= 1e-9 or second_norm <= 1e-9:
            return 0.0
        cosine = float(np.clip((first @ second) / (first_norm * second_norm), -1.0, 1.0))
        return float(np.degrees(np.arccos(cosine)))

    @staticmethod
    def _remove_objects_from_scene(scene: trimesh.Scene, objects: Iterable) -> trimesh.Scene:
        result = scene.copy()
        for obj in objects:
            if obj.geom_name in result.geometry:
                result.delete_geometry(obj.geom_name)
        return result

    @staticmethod
    def _remove_object_from_scene(scene: trimesh.Scene, obj) -> trimesh.Scene:
        return HeatmapDataGenerator._remove_objects_from_scene(scene, [obj])

    def _order_trajectory_objects(self, objects):
        ordered = list(objects)
        if self.trajectory_order in {"footprint_desc", "support_dag_footprint_desc"}:
            ordered.sort(key=lambda obj: float(obj.size[0]) * float(obj.size[2]), reverse=True)
        elif self.trajectory_order == "random":
            random.shuffle(ordered)
        else:
            raise ValueError(f"unsupported trajectory order: {self.trajectory_order}")
        return ordered

    def _order_support_dag(self, objects, support_by_id):
        remaining = {obj.geom_name: obj for obj in objects}
        output = []
        while remaining:
            ready = [
                obj for obj in remaining.values()
                if support_by_id[obj.geom_name][0].support_object_id not in remaining
            ]
            if not ready:
                ready = list(remaining.values())
            ready.sort(key=lambda obj: float(obj.size[0]) * float(obj.size[2]), reverse=True)
            for obj in ready:
                output.append(obj)
                remaining.pop(obj.geom_name)
        return output

    def _select_support_closed_objects(
        self,
        objects,
        support_by_id,
        max_removable: int,
        rng: np.random.Generator,
    ):
        """Randomly remove current DAG leaves so no retained object loses its support."""
        by_id = {
            obj.geom_name: obj
            for obj in objects
            if obj.geom_name in support_by_id
        }
        remaining = set(by_id)
        removal_order = []
        while remaining and len(removal_order) < max(0, int(max_removable)):
            parents_with_remaining_children = {
                support_by_id[child_id][0].support_object_id
                for child_id in remaining
                if support_by_id[child_id][0].support_object_id in remaining
            }
            leaves = sorted(
                remaining - parents_with_remaining_children
            )
            if not leaves:
                break
            selected_id = leaves[int(rng.integers(0, len(leaves)))]
            removal_order.append(by_id[selected_id])
            remaining.remove(selected_id)
        return self._order_support_dag(removal_order, support_by_id)

    def _build_trajectory_scenes(self, scene, selected_objects, step_index):
        if not 0 <= step_index < len(selected_objects):
            raise IndexError(f"trajectory step out of range: {step_index}")
        before = self._remove_objects_from_scene(scene, selected_objects[step_index:])
        after = self._remove_objects_from_scene(scene, selected_objects[step_index + 1:])
        return before, after

    def _scene_split(self, scene_name: str) -> str:
        """Assign a scene to a stable split independent of run size/order."""
        bucket = self._stable_seed(self.seed, scene_name, "split") / float(2 ** 64)
        if bucket < self.train_ratio:
            return "train"
        if bucket < self.train_ratio + self.val_ratio:
            return "val"
        return "test"

    @staticmethod
    def _candidate_mesh(target, position: Sequence[float]) -> trimesh.Trimesh:
        mesh = target.mesh.copy()
        rotation = np.asarray(target.rot, dtype=np.float64)
        if len(rotation) == 4:
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_quat(rotation).as_matrix()
            mesh.apply_transform(transform)
        mesh.apply_translation(np.asarray(position, dtype=np.float64))
        return mesh

    def _scene_with_candidate(self, before_scene, target, position):
        result = before_scene.copy()
        result.add_geometry(self._candidate_mesh(target, position), geom_name=target.geom_name)
        return result

    @staticmethod
    def _read_jsonl(path: Path) -> List[dict]:
        records = []
        if not path.exists():
            return records
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        return records

    @staticmethod
    def _write_jsonl_atomic(path: Path, records: Iterable[dict]):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(_json_ready(record), ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(temporary, path)

    @staticmethod
    def _write_json_atomic(path: Path, value: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(_json_ready(value), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)

    def _manifest(self) -> dict:
        return {
            "schema_version": "2.1",
            "dataset_name": "HAP-100K",
            "target_samples": self.target_samples,
            "phase1_geometry_targets": self.geometry_target_samples,
            "image": {
                "scene_resolution_hw": [self.scene_image_size, self.scene_image_size],
                "object_resolution_hw": [self.object_image_size, self.object_image_size],
                "heatmap_resolution_hw": [self.heatmap_size, self.heatmap_size],
                "color_space": "RGB",
            },
            "heatmap": {
                "coordinate_space": "camera_image",
                "source": "projected_3d_support_plane",
                "diameter_m": self.heatmap_generator.diameter_m,
                "radius_m": self.heatmap_generator.radius_m,
                "sigma_m": self.heatmap_generator.sigma_m,
                "truncate_sigma": self.heatmap_generator.truncate_sigma,
                "diameter_definition": "support_plane_metric_cutoff",
                "mask_application": "collision_and_depth_first",
                "support_parser_mask": "none",
                "valid_mask_usage": "heatmap_intersection",
                "validity_grid_size": self.heatmap_generator.validity_grid_size,
                "validity_resampling": "four_corner_cell_and",
                "normalization": "max",
                "storage": "uint8_png",
            },
            "camera": {
                "projection": "perspective",
                "variants_per_pose": self.camera_variants,
                "position_mode": self.renderer.framing_mode,
                "focus_target": "candidate_bounds_center",
                "min_view_angle_degrees": self.min_view_angle_degrees,
                "sampling_policy": "stream_until_variants_or_failure_limit",
                "failure_budget_multiplier": self.camera_failure_budget_multiplier,
                "max_failed_view_samples_per_pose": self.max_camera_failures_per_pose,
                "dataset_top_up_to_split_target": True,
                "room_bbox_coverage_ratio": self.renderer.room_bbox_coverage_ratio,
                "focus_jitter_ratio": self.renderer.focus_jitter_ratio,
                "room_diagonal_margin_ratio": self.renderer.room_diagonal_margin_ratio,
                "room_floor_aabb_diagonal_outside_required": True,
            },
            "augmentation": {
                "object_rotation": "fixed",
                "object_translation": True,
                "translations_per_object": self.augmenter.translations_per_object,
                "max_translation_attempts": self.augmenter.max_attempts,
                "floor_objects_adjacent_to_wall": "translate_along_original_wall",
                "collision_check": "conservative_sat",
            },
            "support": {
                "enabled_types": ["floor", "object_surface", "ceiling"],
                "classification_order": ["floor", "ceiling", "object_surface"],
                "ceiling_height_definition": "floor_y_plus_room_height",
                "ceiling_contact_definition": "aabb_center_y_plus_upper_height",
                "ceiling_contact_tolerance_m": self.support_resolver.ceiling_contact_tolerance,
                "object_surface_definition": "target_above_floor_with_highest_support_below_footprint",
            },
            "scene_filter": {
                "min_scene_objects": self.min_scene_objects,
                "min_remaining_objects_after_initial_removal": self.min_remaining_objects,
                "selection": "random_dag_leaf_removal_then_support_dag_reconstruction",
            },
            "split_policy": {
                "unit": "scene",
                "room_disjoint": True,
                "assignment": "stable_scene_hash",
                "seed": self.seed,
            },
            "text": {
                "source": "vlm_api",
                "model": self.vlm_client.api_model,
                "generation": "phase2_structured_verbalization",
                "prompt_version": "placement_structure_v1",
                "required_prefix": "Please place",
                "reference_visibility": "instance_first_hit",
                "min_reference_visible_pixels": self.min_reference_visible_pixels,
            },
        }

    def _metadata(
        self,
        scene_name,
        split,
        target,
        support,
        original_anchor,
        candidate,
        camera,
        heatmap,
        trajectory,
        instruction_spec,
        scene_json,
        scene_ref,
        scene_sha256,
        before_object_ids,
        visible_pixel_counts,
    ):
        peak_u, peak_v = heatmap.projected_peak_uv
        peak_row, peak_col = np.unravel_index(np.argmax(heatmap.heatmap), heatmap.heatmap.shape)
        return _json_ready({
            "instruction_spec": instruction_spec,
            "text": {
                "status": "pending",
                "instruction": None,
                "source": None,
                "model": None,
                "prompt_version": "placement_structure_v1",
            },
            "target": {
                "instance_id": target.instance_id,
                "geom_name": target.geom_name,
                "jid": target.jid,
                "model_id": target.model_id,
                "category": target.desc or target.model_id,
                "size_xyz": target.size,
                "rotation_xyzw": target.rot,
                "original_object_origin_xyz": target.pos,
                "final_object_origin_xyz": candidate.object_origin_world_xyz,
                "original_anchor_world_xyz": original_anchor.world_xyz,
                "final_anchor_world_xyz": candidate.anchor_world_xyz,
                "anchor_to_object_offset_xyz": original_anchor.anchor_to_object_offset_xyz,
            },
            "support": support.to_metadata(),
            "augmentation": candidate.augmentation_metadata(
                f"{scene_name}_{target.instance_id:04d}_original"
            ),
            "geometry": candidate.geometry.to_metadata(),
            "camera": camera.to_metadata(),
            "heatmap": {
                "coordinate_space": "camera_image",
                "source_space": "3d_support_plane",
                "resolution_hw": [self.heatmap_size, self.heatmap_size],
                "projected_peak_uv": [peak_u, peak_v],
                "projected_depth_m": heatmap.projected_depth_m,
                "diameter_m": heatmap.diameter_m,
                "radius_m": heatmap.radius_m,
                "sigma_world_m": heatmap.sigma_world_m,
                "truncate_sigma": heatmap.truncate_sigma,
                "diameter_definition": "support_plane_metric_cutoff",
                "mask_application": "collision_and_depth_first",
                "support_parser_mask": "none",
                "valid_mask_usage": "heatmap_intersection",
                "validity_grid_size": self.heatmap_generator.validity_grid_size,
                "validity_resampling": "four_corner_cell_and",
                "normalization": "max",
                "peak_value": float(heatmap.heatmap.max()),
                "visible": heatmap.visible,
            },
            "trajectory": trajectory,
            "scene_state": {
                "scene_ref": scene_ref,
                "scene_sha256": scene_sha256,
                "coordinate_frame": "world",
                "linear_unit": "meter",
                "before": {
                    "visible_object_ids": before_object_ids,
                    "excluded_object_ids": [
                        target.geom_name,
                        *trajectory["remaining_after_object_ids"],
                    ],
                },
                "after": {
                    "visible_object_ids": [*before_object_ids, target.geom_name],
                    "added_object_id": target.geom_name,
                },
            },
            "scene_edit": {
                "operation": "add_object",
                "source_state": "before",
                "result_state": "after",
                "object": {
                    "instance_id": target.instance_id,
                    "geom_name": target.geom_name,
                    "jid": target.jid,
                    "model_id": target.model_id,
                    "asset_relative_path": target.asset_relative_path,
                    "asset_root": str(self.model_dir),
                    "transform_order": ["scale", "rotate", "translate"],
                    "scale_xyz": target.scale_jid,
                    "rotation_xyzw": target.rot,
                    "translation_xyz": candidate.object_origin_world_xyz,
                },
            },
            "validation": {
                "target_anchor_in_frame": heatmap.anchor_in_frame,
                "support_visible": heatmap.visible,
                "target_anchor_unoccluded": heatmap.anchor_unoccluded,
                "anchor_scene_depth_m": heatmap.anchor_scene_depth_m,
                "anchor_depth_error_m": heatmap.anchor_depth_error_m,
                "visibility_method": "depth_first_hit",
                "heatmap_nonempty": bool(heatmap.heatmap.max() > 0),
                "heatmap_peak_error_px": float(np.hypot(peak_col - peak_u, peak_row - peak_v)),
                "camera_focus_mode": "candidate_bounds_center",
                "camera_view_angle_valid": bool(
                    heatmap.visible
                    and (
                        camera.view_angle_from_previous_deg == 0.0
                        or camera.view_angle_from_previous_deg
                        >= camera.minimum_view_angle_deg
                    )
                ),
                "relation_reference_visibility": "instance_first_hit",
                "min_relation_reference_visible_pixels": self.min_reference_visible_pixels,
                "relation_reference_visible_pixels": {
                    relation["reference_id"]: int(
                        visible_pixel_counts.get(relation["reference_id"], 0)
                    )
                    for relation in instruction_spec.get("relations", [])
                },
                "relation_references_visible": all(
                    visible_pixel_counts.get(relation["reference_id"], 0)
                    >= self.min_reference_visible_pixels
                    for relation in instruction_spec.get("relations", [])
                ),
                "vlm_contract_valid": False,
            },
            "provenance": {
                "scene_json": str(scene_json),
                "scene_ref": scene_ref,
                "scene_sha256": scene_sha256,
                "model_root": str(self.model_dir),
                "generator_version": "hap_dataset_v2.1",
                "random_seed": self.seed,
            },
        })

    def _render_scene(self, json_path: Path, split: str) -> int:
        self.phase1_counters[split]["scenes"] += 1
        with open(json_path, "r", encoding="utf-8") as handle:
            scene_data = json.load(handle)
        scene_name = json_path.stem
        scene_ref, scene_sha256 = self.sample_saver.save_scene_snapshot(scene_name, json_path)
        scene, objects = self.scene_builder.build_scene(scene_data)
        bounds_bottom = self.scene_builder.extract_bounds_bottom(scene_data)
        if len(objects) < self.min_scene_objects:
            self.phase1_counters[split]["scene_object_filter_rejected"] += 1
            return 0
        if len(bounds_bottom) < 3:
            return 0

        support_by_id = {}
        for obj in objects:
            try:
                support_by_id[obj.geom_name] = self.support_resolver.resolve(obj, objects, bounds_bottom)
            except Exception as exc:
                logger.debug("support resolution failed %s/%s: %s", json_path.stem, obj.geom_name, exc)
        selectable = [obj for obj in objects if obj.geom_name in support_by_id]
        self.phase1_counters[split]["support_ready"] += len(selectable)
        max_removable = min(
            self.max_object_nums,
            len(selectable),
            len(objects) - self.min_remaining_objects,
        )
        if max_removable < self.trajectory_min_objects:
            self.phase1_counters[split]["remaining_object_filter_rejected"] += 1
            return 0
        rng = np.random.default_rng(self._stable_seed(self.seed, json_path.stem, "selection"))
        selected = self._select_support_closed_objects(
            selectable,
            support_by_id,
            max_removable,
            rng,
        )
        if len(selected) < self.trajectory_min_objects:
            return 0

        selected_ids = [obj.geom_name for obj in selected]
        room_polygon = np.asarray(bounds_bottom, dtype=np.float64)[:, [0, 2]]
        generated = 0

        for step_index, target in enumerate(selected):
            if len(self.sample_saver.completed_ids[split]) >= self.geometry_target_samples[split]:
                break
            before_scene, _ = self._build_trajectory_scenes(scene, selected, step_index)
            present_objects = [obj for obj in objects if obj.geom_name in before_scene.geometry]
            before_object_ids = [obj.geom_name for obj in present_objects]
            future_ids = selected_ids[step_index + 1:]
            support, original_anchor = support_by_id[target.geom_name]
            if support.support_object_id and support.support_object_id not in before_scene.geometry:
                continue
            validate_position = self.validator.prepare_translation_validator(
                target, support, room_polygon, present_objects
            )
            motion_wall = (
                self.support_resolver.floor_object_wall_constraint(target, bounds_bottom)
                if support.type == "floor" else None
            )
            candidate_rng = np.random.default_rng(self._stable_seed(self.seed, scene_name, target.geom_name, "translation"))
            candidates = self.augmenter.generate(
                target, support, original_anchor, room_polygon, present_objects,
                candidate_rng, validation_fn=validate_position, motion_wall=motion_wall,
            )
            self.phase1_counters[split]["geometry_ready"] += len(candidates)
            if not candidates:
                self.phase1_counters[split]["geometry_rejected"] += 1
                continue
            object_image = self.object_renderer.render_object_reference(target.mesh)
            if object_image is None:
                self.phase1_counters[split]["render_retry"] += 1
                continue

            trajectory = {
                "trajectory_id": f"{scene_name}_trajectory_000",
                "step_index": step_index,
                "total_steps": len(selected),
                "scene_object_count": len(objects),
                "initial_removed_object_ids": selected_ids,
                "initial_remaining_object_count": len(objects) - len(selected_ids),
                "min_remaining_object_count": self.min_remaining_objects,
                "placed_before_object_ids": selected_ids[:step_index],
                "remaining_after_object_ids": future_ids,
                "order": self.trajectory_order,
                "removal_selection": "random_dag_leaf",
            }
            offset = np.asarray(original_anchor.anchor_to_object_offset_xyz)

            def validity_fn(st):
                anchor = support.local_to_world(st)
                position = anchor + offset
                return validate_position(position).collision_mask_valid

            validity_grid = self.heatmap_generator.build_validity_grid(
                support=support,
                validity_fn=validity_fn,
            )
            for candidate in candidates:
                if len(self.sample_saver.completed_ids[split]) >= self.geometry_target_samples[split]:
                    break
                after_scene = self._scene_with_candidate(
                    before_scene, target, candidate.object_origin_world_xyz
                )
                candidate_mesh = after_scene.geometry.get(target.geom_name)
                if candidate_mesh is None:
                    continue
                camera_focus = np.asarray(
                    candidate_mesh.bounding_box.centroid,
                    dtype=np.float64,
                )
                accepted_cameras = []
                camera_sample_index = 0
                failed_view_attempts = 0
                for camera_index in range(self.camera_variants):
                    if len(self.sample_saver.completed_ids[split]) >= self.geometry_target_samples[split]:
                        break
                    camera_id = f"cam_{camera_index:03d}"
                    sample_id = (
                        f"{scene_name}_obj_{target.instance_id:04d}_"
                        f"{candidate.augmentation_id}_{camera_id}"
                    )
                    view_accepted = False
                    remaining_failure_budget = (
                        self.max_camera_failures_per_pose - failed_view_attempts
                    )
                    for _ in range(remaining_failure_budget):
                        camera_attempt = camera_sample_index
                        camera_sample_index += 1
                        camera_rng = np.random.default_rng(self._stable_seed(
                            self.seed,
                            scene_name,
                            target.geom_name,
                            candidate.augmentation_id,
                            camera_id,
                            camera_attempt,
                            "camera",
                        ))
                        camera = self.renderer.sample_camera(
                            bounds_bottom,
                            camera_rng,
                            camera_id,
                            focus_world_xyz=camera_focus,
                        )
                        if not camera.room_aabb_diagonal_outside:
                            self.phase1_counters[split]["camera_framing_retry"] += 1
                            failed_view_attempts += 1
                            continue

                        previous_angles = [
                            self._view_angle_degrees(
                                previous.position,
                                camera.position,
                                camera_focus,
                            )
                            for previous in accepted_cameras
                        ]
                        view_angle = min(previous_angles) if previous_angles else 0.0
                        if previous_angles and view_angle < self.min_view_angle_degrees:
                            self.phase1_counters[split]["camera_angle_retry"] += 1
                            failed_view_attempts += 1
                            continue
                        camera = replace(
                            camera,
                            view_angle_from_previous_deg=view_angle,
                            minimum_view_angle_deg=self.min_view_angle_degrees,
                            sampling_attempt_index=camera_attempt,
                        )

                        before_rgb, before_depth, visible_pixel_counts = (
                            self.renderer.render_with_visibility(before_scene, camera)
                        )
                        if before_rgb is None or before_depth is None:
                            self.phase1_counters[split]["render_retry"] += 1
                            failed_view_attempts += 1
                            continue
                        if (
                            support.support_object_id
                            and visible_pixel_counts.get(support.support_object_id, 0)
                            < self.min_reference_visible_pixels
                        ):
                            self.phase1_counters[split]["reference_visibility_retry"] += 1
                            failed_view_attempts += 1
                            continue
                        visible_reference_objects = [
                            obj
                            for obj in present_objects
                            if visible_pixel_counts.get(obj.geom_name, 0)
                            >= self.min_reference_visible_pixels
                        ]
                        projection_context = self.heatmap_generator.prepare_projection(
                            support=support,
                            camera=camera,
                            before_depth=before_depth,
                            validity_grid=validity_grid,
                        )
                        projected = self.heatmap_generator.generate(
                            support=support,
                            anchor_world_xyz=candidate.anchor_world_xyz,
                            camera=camera,
                            projection_context=projection_context,
                        )
                        if not projected.visible or projected.heatmap.max() <= 0:
                            if not projected.anchor_in_frame:
                                self.phase1_counters[split]["out_of_frame_retry"] += 1
                            elif not projected.anchor_unoccluded:
                                self.phase1_counters[split]["occlusion_retry"] += 1
                            self.phase1_counters[split]["heatmap_retry"] += 1
                            failed_view_attempts += 1
                            continue

                        if self.sample_saver.has_pending_sample(split, sample_id):
                            accepted_cameras.append(camera)
                            view_accepted = True
                            break
                        after_rgb, _ = self.renderer.render(after_scene, camera)
                        if after_rgb is None:
                            self.phase1_counters[split]["render_retry"] += 1
                            failed_view_attempts += 1
                            continue
                        instruction_spec = self.relation_structurer.build(
                            target=target,
                            final_anchor_world_xyz=candidate.anchor_world_xyz,
                            support=support,
                            visible_objects=visible_reference_objects,
                            forbidden_object_ids=future_ids,
                            camera=camera,
                        )
                        metadata = self._metadata(
                            scene_name, split, target, support, original_anchor,
                            candidate, camera, projected, trajectory,
                            instruction_spec, json_path, scene_ref, scene_sha256,
                            before_object_ids, visible_pixel_counts,
                        )
                        if self.sample_saver.save_pending_sample(
                            split=split,
                            scene_name=scene_name,
                            sample_id=sample_id,
                            before_image=before_rgb,
                            after_image=after_rgb,
                            object_image=object_image,
                            heatmap=projected.heatmap,
                            valid_mask=projected.valid_mask,
                            metadata=metadata,
                        ):
                            generated += 1
                            self.phase1_counters[split]["text_pending"] += 1
                        accepted_cameras.append(camera)
                        view_accepted = True
                        break
                    if not view_accepted:
                        self.phase1_counters[split]["camera_candidate_exhausted"] += 1
                        break
        return generated

    def run_phase1(self):
        json_files = sorted(self.scene_dir.glob("*.json"))
        rng = random.Random(self.seed)
        rng.shuffle(json_files)
        if self.max_scenes is not None:
            json_files = json_files[:max(0, int(self.max_scenes))]
        splits = [self._scene_split(path.stem) for path in json_files]
        scenes_by_split = {split: [] for split in SPLITS}
        for path, split in zip(json_files, splits):
            scenes_by_split[split].append(path.stem)
        self.sample_saver.write_scene_splits(scenes_by_split)
        self.sample_saver.write_manifest(self._manifest())

        for path, split in tqdm.tqdm(list(zip(json_files, splits)), desc="HAP-100K Phase 1"):
            if all(len(self.sample_saver.completed_ids[key]) >= self.geometry_target_samples[key] for key in SPLITS):
                break
            try:
                self._render_scene(path, split)
            except Exception as exc:
                logger.exception("scene generation failed %s: %s", path, exc)
        counts = {split: len(self.sample_saver.completed_ids[split]) for split in SPLITS}
        self._write_json_atomic(
            self.output_dir / "logs" / "phase1_counters.json",
            {"counts": counts, "counters": self.phase1_counters},
        )
        logger.info("Phase 1 geometry-ready counts: %s", counts)
        return counts

    def _load_phase2_images(self, split: str, record: dict) -> Dict[str, np.ndarray]:
        root = self.output_dir / split
        return {
            "before_image": np.asarray(Image.open(root / record["paths"]["before_rgb"]).convert("RGB")),
            "after_image": np.asarray(Image.open(root / record["paths"]["after_rgb"]).convert("RGB")),
            "object_image": np.asarray(Image.open(root / record["paths"]["object_rgb"]).convert("RGB")),
        }

    def run_phase2(
        self,
        vlm_batch_size: int = 256,
        splits: Optional[List[str]] = None,
        limit_per_split: Optional[int] = None,
        refresh: bool = False,
    ):
        split_names = splits or list(SPLITS)
        invalid = set(split_names) - set(SPLITS)
        if invalid:
            raise ValueError(f"invalid splits: {sorted(invalid)}")
        self.vlm_client._load_model()
        totals = {"complete": 0, "text_retry": 0, "final_by_split": {}}
        for split in split_names:
            pending_path = self.output_dir / split / "metadata.pending.jsonl"
            final_path = self.output_dir / split / "metadata.jsonl"
            retry_path = self.output_dir / split / "metadata.retry.jsonl"
            pending = self._read_jsonl(pending_path)
            existing = {record["sample_id"]: record for record in self._read_jsonl(final_path)}
            if refresh:
                existing = {}
            selected = [record for record in pending if refresh or record["sample_id"] not in existing]
            if limit_per_split is not None:
                selected = selected[:max(0, int(limit_per_split))]
            retries = []
            for start in tqdm.tqdm(range(0, len(selected), vlm_batch_size), desc=f"HAP-100K Phase 2 {split}"):
                if len(existing) >= self.target_samples[split]:
                    break
                batch = selected[start:start + vlm_batch_size]
                items = []
                for record in batch:
                    images = self._load_phase2_images(split, record)
                    cache_key = (
                        f"{self.vlm_client.api_model}:placement_structure_v1:"
                        f"{record['scene_name']}:{record['target']['geom_name']}:"
                        f"{record['augmentation']['augmentation_id']}:{record['camera']['camera_id']}"
                    )
                    items.append({
                        "cache_key": cache_key,
                        "instruction_spec": record["instruction_spec"],
                        **images,
                    })
                results = self.vlm_client.get_cached_or_generate_structured_batch(items)
                for record, item, result in zip(batch, items, results):
                    if result is None:
                        failed = dict(record)
                        failed["generation_status"] = "text_retry"
                        failed["text"]["status"] = "retry"
                        retries.append(failed)
                        totals["text_retry"] += 1
                        continue
                    complete = dict(record)
                    complete["generation_status"] = "complete"
                    complete["text"] = {
                        "instruction": result["instruction"],
                        "expressed_relations": result["expressed_relations"],
                        "mentioned_reference_ids": result["mentioned_reference_ids"],
                        "source": "vlm_api",
                        "model": self.vlm_client.api_model,
                        "prompt_version": "placement_structure_v1",
                        "status": "valid",
                        "cache_key": item["cache_key"],
                    }
                    complete["validation"]["vlm_contract_valid"] = True
                    existing[complete["sample_id"]] = complete
                    totals["complete"] += 1
            ordered = [existing[record["sample_id"]] for record in pending if record["sample_id"] in existing]
            ordered = ordered[:self.target_samples[split]]
            self._write_jsonl_atomic(final_path, ordered)
            self._write_jsonl_atomic(retry_path, retries)
            totals["final_by_split"][split] = len(ordered)
        logger.info("Phase 2 results: %s", totals)
        self._write_json_atomic(self.output_dir / "logs" / "phase2_counters.json", totals)
        return totals
