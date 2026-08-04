"""Conservative fixed-rotation placement validation with separating axes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np

from .support_resolver import SupportPlane, convex_polygon, point_in_polygon, transformed_vertices


def _axes(polygon: np.ndarray) -> np.ndarray:
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    return normals


def sat_overlap(a: np.ndarray, b: np.ndarray, clearance: float = 0.0) -> bool:
    """Return true when two convex 2-D polygons overlap beyond clearance."""
    for axis in np.vstack((_axes(a), _axes(b))):
        pa = a @ axis
        pb = b @ axis
        if pa.max() <= pb.min() + clearance or pb.max() <= pa.min() + clearance:
            return False
    return True


@dataclass(frozen=True)
class GeometryValidation:
    support_contained: bool
    room_contained: bool
    sat_collision_free: bool
    support_contact_valid: bool
    movement_rule_valid: bool = True

    @property
    def valid(self) -> bool:
        return all(asdict(self).values())

    @property
    def collision_mask_valid(self) -> bool:
        return self.room_contained and self.sat_collision_free

    def to_metadata(self) -> dict:
        result = asdict(self)
        result["conservative_geometry"] = True
        result["valid"] = self.valid
        return result


class ConservativeSATValidator:
    """Validate a translated target against room, support, and scene objects."""

    def __init__(self, collision_clearance: float = 0.005, contact_tolerance: float = 0.08):
        self.collision_clearance = float(collision_clearance)
        self.contact_tolerance = float(contact_tolerance)

    @staticmethod
    def _footprint(vertices: np.ndarray) -> np.ndarray:
        return convex_polygon(vertices[:, [0, 2]])

    @staticmethod
    def _plane_projection_polygon(vertices: np.ndarray, support: SupportPlane) -> np.ndarray:
        values = np.column_stack((
            (vertices - support.origin_array) @ support.e1_array,
            (vertices - support.origin_array) @ support.e2_array,
        ))
        return convex_polygon(values)

    @staticmethod
    def _contained(inner: np.ndarray, outer: np.ndarray) -> bool:
        return all(point_in_polygon(point, outer) for point in inner)

    def validate(
        self,
        target,
        candidate_position: Sequence[float],
        support: SupportPlane,
        room_polygon_xz: np.ndarray,
        obstacles: Iterable,
        movement_rule_valid: bool = True,
    ) -> GeometryValidation:
        candidate_vertices = transformed_vertices(target, candidate_position)
        target_footprint = self._footprint(candidate_vertices)
        room_contained = self._contained(target_footprint, np.asarray(room_polygon_xz, dtype=np.float64))

        projected = self._plane_projection_polygon(candidate_vertices, support)
        support_contained = self._contained(projected, support.polygon_array)

        origin = np.asarray(candidate_position, dtype=np.float64)
        anchor = support.project(origin)
        original_offset = np.asarray(target.pos, dtype=np.float64) - support.project(target.pos)
        candidate_offset = origin - anchor
        support_contact_valid = abs(candidate_offset @ support.normal_array - original_offset @ support.normal_array) <= self.contact_tolerance

        target_y = (float(candidate_vertices[:, 1].min()), float(candidate_vertices[:, 1].max()))
        collision_free = True
        for obstacle in obstacles:
            if obstacle.geom_name == target.geom_name or obstacle.geom_name == support.support_object_id:
                continue
            obstacle_vertices = transformed_vertices(obstacle)
            obstacle_y = (float(obstacle_vertices[:, 1].min()), float(obstacle_vertices[:, 1].max()))
            y_overlap = min(target_y[1], obstacle_y[1]) - max(target_y[0], obstacle_y[0])
            if y_overlap <= self.collision_clearance:
                continue
            if sat_overlap(
                target_footprint,
                self._footprint(obstacle_vertices),
                clearance=self.collision_clearance,
            ):
                collision_free = False
                break

        return GeometryValidation(
            support_contained=support_contained,
            room_contained=room_contained,
            sat_collision_free=collision_free,
            support_contact_valid=support_contact_valid,
            movement_rule_valid=bool(movement_rule_valid),
        )

    def prepare_translation_validator(
        self,
        target,
        support: SupportPlane,
        room_polygon_xz: np.ndarray,
        obstacles: Iterable,
    ):
        """Precompute fixed geometry and return a fast position validator."""
        base_position = np.asarray(target.pos, dtype=np.float64)
        base_vertices = transformed_vertices(target)
        base_footprint = self._footprint(base_vertices)
        base_projection = self._plane_projection_polygon(base_vertices, support)
        base_y = (float(base_vertices[:, 1].min()), float(base_vertices[:, 1].max()))
        original_offset = base_position - support.project(base_position)
        room_polygon = np.asarray(room_polygon_xz, dtype=np.float64)
        prepared_obstacles = []
        for obstacle in obstacles:
            if obstacle.geom_name == target.geom_name or obstacle.geom_name == support.support_object_id:
                continue
            vertices = transformed_vertices(obstacle)
            prepared_obstacles.append((
                self._footprint(vertices),
                (float(vertices[:, 1].min()), float(vertices[:, 1].max())),
            ))

        def validate_position(candidate_position: Sequence[float], movement_rule_valid: bool = True):
            position = np.asarray(candidate_position, dtype=np.float64)
            delta = position - base_position
            target_footprint = base_footprint + delta[[0, 2]]
            room_contained = self._contained(target_footprint, room_polygon)
            projection_delta = np.array([delta @ support.e1_array, delta @ support.e2_array])
            support_contained = self._contained(base_projection + projection_delta, support.polygon_array)
            anchor = support.project(position)
            candidate_offset = position - anchor
            contact = abs(
                candidate_offset @ support.normal_array - original_offset @ support.normal_array
            ) <= self.contact_tolerance
            target_y = (base_y[0] + delta[1], base_y[1] + delta[1])
            collision_free = True
            for obstacle_footprint, obstacle_y in prepared_obstacles:
                y_overlap = min(target_y[1], obstacle_y[1]) - max(target_y[0], obstacle_y[0])
                if y_overlap > self.collision_clearance and sat_overlap(
                    target_footprint,
                    obstacle_footprint,
                    clearance=self.collision_clearance,
                ):
                    collision_free = False
                    break
            return GeometryValidation(
                support_contained=support_contained,
                room_contained=room_contained,
                sat_collision_free=collision_free,
                support_contact_valid=contact,
                movement_rule_valid=bool(movement_rule_valid),
            )

        return validate_position
