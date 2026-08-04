"""Sample fixed-rotation translations on a resolved support plane."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .conservative_sat import ConservativeSATValidator, GeometryValidation
from .support_resolver import PlacementAnchor, SupportPlane


@dataclass(frozen=True)
class PlacementCandidate:
    augmentation_id: str
    object_origin_world_xyz: Tuple[float, float, float]
    anchor_world_xyz: Tuple[float, float, float]
    anchor_local_st: Tuple[float, float]
    translation_world_xyz: Tuple[float, float, float]
    translation_distance_m: float
    is_original_pose: bool
    type: str
    geometry: GeometryValidation
    wall_surface_id: Optional[str] = None

    def augmentation_metadata(self, parent_sample_id: str) -> dict:
        result = {
            "augmentation_id": self.augmentation_id,
            "is_original_pose": self.is_original_pose,
            "type": self.type,
            "parent_sample_id": parent_sample_id,
            "translation_world_xyz": list(self.translation_world_xyz),
            "translation_distance_m": self.translation_distance_m,
            "rotation_changed": False,
        }
        if self.wall_surface_id is not None:
            result["wall_surface_id"] = self.wall_surface_id
        return result


class TranslationAugmenter:
    def __init__(
        self,
        validator: ConservativeSATValidator,
        translations_per_object: int = 1,
        max_attempts: int = 64,
        min_translation_m: float = 0.25,
        min_pair_distance_m: float = 0.25,
    ):
        self.validator = validator
        self.translations_per_object = max(0, int(translations_per_object))
        self.max_attempts = max(1, int(max_attempts))
        self.min_translation_m = float(min_translation_m)
        self.min_pair_distance_m = float(min_pair_distance_m)

    @staticmethod
    def _sample_polygon(polygon: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        lo = polygon.min(axis=0)
        hi = polygon.max(axis=0)
        from .support_resolver import point_in_polygon
        for _ in range(256):
            value = rng.uniform(lo, hi)
            if point_in_polygon(value, polygon):
                return value
        return polygon.mean(axis=0)

    def _make_candidate(
        self,
        target,
        support: SupportPlane,
        original_anchor: PlacementAnchor,
        local_st: Sequence[float],
        augmentation_index: int,
        room_polygon_xz: np.ndarray,
        obstacles: Iterable,
        validation_fn: Optional[Callable] = None,
        motion_wall: Optional[SupportPlane] = None,
    ) -> PlacementCandidate:
        anchor = support.local_to_world(local_st)
        origin = anchor + np.asarray(original_anchor.anchor_to_object_offset_xyz)
        translation = origin - np.asarray(target.pos, dtype=np.float64)
        original = augmentation_index == 0
        geometry = validation_fn(origin) if validation_fn else self.validator.validate(
            target=target, candidate_position=origin, support=support,
            room_polygon_xz=room_polygon_xz, obstacles=obstacles,
        )
        return PlacementCandidate(
            augmentation_id=f"aug_{augmentation_index:03d}",
            object_origin_world_xyz=tuple(origin),
            anchor_world_xyz=tuple(anchor),
            anchor_local_st=tuple(map(float, local_st)),
            translation_world_xyz=tuple(translation),
            translation_distance_m=float(np.linalg.norm(translation)),
            is_original_pose=original,
            type="none" if original else ("wall_translation" if motion_wall is not None or support.type == "wall" else "support_plane_translation"),
            geometry=geometry,
            wall_surface_id=(motion_wall.surface_id if motion_wall is not None else (support.surface_id if support.type == "wall" else None)),
        )

    def generate(
        self,
        target,
        support: SupportPlane,
        original_anchor: PlacementAnchor,
        room_polygon_xz: np.ndarray,
        obstacles: Iterable,
        rng: np.random.Generator,
        validation_fn: Optional[Callable] = None,
        motion_wall: Optional[SupportPlane] = None,
    ) -> List[PlacementCandidate]:
        candidates: List[PlacementCandidate] = []
        original = self._make_candidate(
            target, support, original_anchor, original_anchor.local_st, 0,
            room_polygon_xz, obstacles, validation_fn, motion_wall,
        )
        if original.geometry.valid:
            candidates.append(original)

        accepted_st: List[np.ndarray] = [np.asarray(original_anchor.local_st, dtype=np.float64)]
        polygon = support.polygon_array
        for _ in range(self.max_attempts):
            if len(candidates) >= self.translations_per_object + int(original.geometry.valid):
                break
            if motion_wall is not None and support.type != "wall":
                wall_polygon = motion_wall.polygon_array
                wall_s = float(rng.uniform(wall_polygon[:, 0].min(), wall_polygon[:, 0].max()))
                original_world = np.asarray(original_anchor.world_xyz, dtype=np.float64)
                original_wall_s = motion_wall.world_to_local(motion_wall.project(original_world))[0]
                sampled_world = original_world + (wall_s - original_wall_s) * motion_wall.e1_array
                sampled = support.world_to_local(sampled_world)
            else:
                sampled = self._sample_polygon(polygon, rng)
            if support.type == "wall":
                sampled[1] = original_anchor.local_st[1]
            anchor = support.local_to_world(sampled)
            distance = float(np.linalg.norm(anchor - np.asarray(original_anchor.world_xyz)))
            if distance < self.min_translation_m:
                continue
            if any(np.linalg.norm(sampled - item) < self.min_pair_distance_m for item in accepted_st):
                continue
            augmentation_index = 1 + sum(not item.is_original_pose for item in candidates)
            candidate = self._make_candidate(
                target, support, original_anchor, sampled, augmentation_index,
                room_polygon_xz, obstacles, validation_fn, motion_wall,
            )
            if candidate.geometry.valid:
                candidates.append(candidate)
                accepted_st.append(sampled)
        return candidates
