"""Resolve placement support planes and anchors from reconstructed room geometry."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


EPS = 1e-8


def _unit(vector: Sequence[float]) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(value)
    if norm < EPS:
        raise ValueError("zero-length support-plane axis")
    return value / norm


def point_in_polygon(point: Sequence[float], polygon: np.ndarray) -> bool:
    """Return whether a 2-D point is inside or on a simple polygon."""
    x, y = map(float, point)
    poly = np.asarray(polygon, dtype=np.float64)
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cross = (x - xi) * (yj - yi) - (y - yi) * (xj - xi)
        if abs(cross) <= 1e-7 and min(xi, xj) - EPS <= x <= max(xi, xj) + EPS \
                and min(yi, yj) - EPS <= y <= max(yi, yj) + EPS:
            return True
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + EPS) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def convex_polygon(points: np.ndarray) -> np.ndarray:
    """Return a counter-clockwise convex polygon for 2-D points."""
    points = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(points) < 3:
        lo = points.min(axis=0) if len(points) else np.zeros(2)
        hi = points.max(axis=0) if len(points) else np.ones(2) * EPS
        if np.allclose(lo, hi):
            hi = lo + EPS
        return np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        lo = points.min(axis=0)
        hi = points.max(axis=0)
        hi = np.maximum(hi, lo + EPS)
        return np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])


def transformed_vertices(obj, position: Optional[Sequence[float]] = None) -> np.ndarray:
    """Transform an ObjectInfo mesh with its fixed scale/rotation and a position."""
    vertices = np.asarray(obj.mesh.vertices, dtype=np.float64)
    rotation = np.asarray(getattr(obj, "rot", [0, 0, 0, 1]), dtype=np.float64)
    if len(rotation) == 4:
        vertices = Rotation.from_quat(rotation).apply(vertices)
    translation = np.asarray(position if position is not None else obj.pos, dtype=np.float64)
    return vertices + translation


@dataclass(frozen=True)
class SupportPlane:
    type: str
    surface_id: str
    origin: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    e1: Tuple[float, float, float]
    e2: Tuple[float, float, float]
    polygon_st: Tuple[Tuple[float, float], ...]
    support_object_id: Optional[str] = None

    @property
    def origin_array(self) -> np.ndarray:
        return np.asarray(self.origin, dtype=np.float64)

    @property
    def normal_array(self) -> np.ndarray:
        return np.asarray(self.normal, dtype=np.float64)

    @property
    def e1_array(self) -> np.ndarray:
        return np.asarray(self.e1, dtype=np.float64)

    @property
    def e2_array(self) -> np.ndarray:
        return np.asarray(self.e2, dtype=np.float64)

    @property
    def polygon_array(self) -> np.ndarray:
        return np.asarray(self.polygon_st, dtype=np.float64)

    def world_to_local(self, point: Sequence[float]) -> np.ndarray:
        delta = np.asarray(point, dtype=np.float64) - self.origin_array
        return np.array([delta @ self.e1_array, delta @ self.e2_array])

    def local_to_world(self, st: Sequence[float]) -> np.ndarray:
        s, t = map(float, st)
        return self.origin_array + s * self.e1_array + t * self.e2_array

    def project(self, point: Sequence[float]) -> np.ndarray:
        point = np.asarray(point, dtype=np.float64)
        return point - ((point - self.origin_array) @ self.normal_array) * self.normal_array

    def contains_local(self, st: Sequence[float]) -> bool:
        return point_in_polygon(st, self.polygon_array)

    def to_metadata(self) -> dict:
        value = asdict(self)
        value.update({
            "plane_origin_world_xyz": list(value.pop("origin")),
            "plane_normal_world_xyz": list(value.pop("normal")),
            "plane_e1_world_xyz": list(value.pop("e1")),
            "plane_e2_world_xyz": list(value.pop("e2")),
            "polygon_local_st": [list(p) for p in value.pop("polygon_st")],
        })
        return value


@dataclass(frozen=True)
class PlacementAnchor:
    world_xyz: Tuple[float, float, float]
    local_st: Tuple[float, float]
    anchor_to_object_offset_xyz: Tuple[float, float, float]


class SupportResolver:
    """Infer floor, object-surface, and ceiling supports for production data."""

    def __init__(
        self,
        room_height: float = 2.8,
        contact_tolerance: float = 0.08,
        wall_distance: float = 0.25,
        ceiling_contact_tolerance: float = 0.08,
    ):
        self.room_height = float(room_height)
        self.contact_tolerance = float(contact_tolerance)
        self.wall_distance = float(wall_distance)
        self.ceiling_contact_tolerance = float(ceiling_contact_tolerance)
        if self.ceiling_contact_tolerance < 0.0:
            raise ValueError("ceiling_contact_tolerance must be non-negative")

    @staticmethod
    def ceiling_contact_geometry(target) -> Tuple[float, float, float]:
        """Return AABB center y, center-to-top height, and object top y."""
        vertices = transformed_vertices(target)
        bottom_y = float(vertices[:, 1].min())
        top_y = float(vertices[:, 1].max())
        center_y = 0.5 * (bottom_y + top_y)
        upper_height = top_y - center_y
        return center_y, upper_height, center_y + upper_height

    @staticmethod
    def _room_polygon_xz(bounds_bottom: Sequence[Sequence[float]]) -> np.ndarray:
        return np.asarray(bounds_bottom, dtype=np.float64)[:, [0, 2]]

    def floor_plane(self, bounds_bottom: Sequence[Sequence[float]]) -> SupportPlane:
        bounds = np.asarray(bounds_bottom, dtype=np.float64)
        floor_y = float(np.median(bounds[:, 1]))
        polygon = self._room_polygon_xz(bounds_bottom)
        origin = np.array([polygon[0, 0], floor_y, polygon[0, 1]])
        local = np.column_stack((polygon[:, 0] - origin[0], polygon[:, 1] - origin[2]))
        return SupportPlane(
            type="floor",
            surface_id="room_floor",
            origin=tuple(origin),
            normal=(0.0, 1.0, 0.0),
            e1=(1.0, 0.0, 0.0),
            e2=(0.0, 0.0, 1.0),
            polygon_st=tuple(map(tuple, local)),
        )

    def ceiling_plane(self, bounds_bottom: Sequence[Sequence[float]], ceiling_y: float) -> SupportPlane:
        floor = self.floor_plane(bounds_bottom)
        origin = np.array(floor.origin_array)
        origin[1] = ceiling_y
        return SupportPlane(
            type="ceiling",
            surface_id="room_ceiling",
            origin=tuple(origin),
            normal=(0.0, -1.0, 0.0),
            e1=floor.e1,
            e2=floor.e2,
            polygon_st=floor.polygon_st,
        )

    def closest_wall_plane(
        self,
        point: Sequence[float],
        bounds_bottom: Sequence[Sequence[float]],
        ceiling_y: float,
    ) -> Tuple[SupportPlane, float]:
        polygon = self._room_polygon_xz(bounds_bottom)
        floor_y = float(np.median(np.asarray(bounds_bottom)[:, 1]))
        center = polygon.mean(axis=0)
        query = np.asarray(point, dtype=np.float64)[[0, 2]]
        best = None
        for index, a in enumerate(polygon):
            b = polygon[(index + 1) % len(polygon)]
            tangent2 = _unit(b - a)
            length = float(np.linalg.norm(b - a))
            u = float(np.clip((query - a) @ tangent2, 0.0, length))
            closest = a + u * tangent2
            distance = float(np.linalg.norm(query - closest))
            normal2 = np.array([-tangent2[1], tangent2[0]])
            if (center - closest) @ normal2 < 0:
                normal2 *= -1
            plane = SupportPlane(
                type="wall",
                surface_id=f"wall_{index:03d}",
                origin=(float(a[0]), floor_y, float(a[1])),
                normal=(float(normal2[0]), 0.0, float(normal2[1])),
                e1=(float(tangent2[0]), 0.0, float(tangent2[1])),
                e2=(0.0, 1.0, 0.0),
                polygon_st=((0.0, 0.0), (length, 0.0), (length, ceiling_y - floor_y), (0.0, ceiling_y - floor_y)),
            )
            if best is None or distance < best[1]:
                best = (plane, distance)
        if best is None:
            raise ValueError("room polygon has no wall segments")
        return best

    def object_surface_plane(self, support_obj) -> SupportPlane:
        vertices = transformed_vertices(support_obj)
        top_y = float(vertices[:, 1].max())
        polygon_xz = convex_polygon(vertices[:, [0, 2]])
        origin = np.array([polygon_xz[0, 0], top_y, polygon_xz[0, 1]])
        local = np.column_stack((polygon_xz[:, 0] - origin[0], polygon_xz[:, 1] - origin[2]))
        return SupportPlane(
            type="object_surface",
            surface_id=f"{support_obj.geom_name}:top",
            support_object_id=support_obj.geom_name,
            origin=tuple(origin),
            normal=(0.0, 1.0, 0.0),
            e1=(1.0, 0.0, 0.0),
            e2=(0.0, 0.0, 1.0),
            polygon_st=tuple(map(tuple, local)),
        )

    def floor_object_wall_constraint(
        self,
        target,
        bounds_bottom: Sequence[Sequence[float]],
    ) -> Optional[SupportPlane]:
        """Return the contacted wall for a floor target whose footprint is wall-adjacent."""
        floor_y = float(np.median(np.asarray(bounds_bottom, dtype=np.float64)[:, 1]))
        ceiling_y = floor_y + self.room_height
        best = None
        for vertex in transformed_vertices(target):
            plane, distance = self.closest_wall_plane(vertex, bounds_bottom, ceiling_y)
            if best is None or distance < best[1]:
                best = (plane, distance)
        return best[0] if best is not None and best[1] <= self.wall_distance else None

    def resolve(
        self,
        target,
        objects: Iterable,
        bounds_bottom: Sequence[Sequence[float]],
    ) -> Tuple[SupportPlane, PlacementAnchor]:
        vertices = transformed_vertices(target)
        floor_y = float(np.median(np.asarray(bounds_bottom, dtype=np.float64)[:, 1]))
        ceiling_y = floor_y + self.room_height
        origin_world = np.asarray(target.pos, dtype=np.float64)
        bottom_y = float(vertices[:, 1].min())
        _, _, target_top_y = self.ceiling_contact_geometry(target)
        ceiling_contact_error = abs(target_top_y - ceiling_y)

        if bool(target.is_on_floor) or bottom_y <= floor_y + self.contact_tolerance:
            plane = self.floor_plane(bounds_bottom)
        elif ceiling_contact_error <= self.ceiling_contact_tolerance:
            plane = self.ceiling_plane(bounds_bottom, ceiling_y)
        else:
            supporting = []
            for obj in objects:
                if obj.geom_name == target.geom_name:
                    continue
                support_vertices = transformed_vertices(obj)
                top_y = float(support_vertices[:, 1].max())
                if top_y > bottom_y + self.contact_tolerance or top_y <= floor_y:
                    continue
                polygon = convex_polygon(support_vertices[:, [0, 2]])
                if point_in_polygon(origin_world[[0, 2]], polygon):
                    supporting.append((bottom_y - top_y, obj))
            if not supporting:
                raise ValueError("elevated target has no supporting object below its footprint")
            supporting.sort(key=lambda item: item[0])
            plane = self.object_surface_plane(supporting[0][1])

        projected = plane.project(origin_world)
        local = plane.world_to_local(projected)
        offset = origin_world - projected
        return plane, PlacementAnchor(
            world_xyz=tuple(projected),
            local_st=tuple(local),
            anchor_to_object_offset_xyz=tuple(offset),
        )
