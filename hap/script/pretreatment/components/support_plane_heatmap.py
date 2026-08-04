"""Generate a metric Gaussian on a 3-D support plane and project it into a camera."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from .perspective_renderer import CameraSpec
from .support_resolver import SupportPlane


@dataclass(frozen=True)
class SupportValidityGrid:
    lo: np.ndarray
    hi: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class SupportProjectionContext:
    """Target/camera data shared by all translated anchors on one support plane."""

    s: np.ndarray
    t: np.ndarray
    projectable_mask: np.ndarray
    collision_mask: np.ndarray
    visibility_mask: np.ndarray
    scene_depth: np.ndarray


@dataclass(frozen=True)
class ProjectedHeatmapResult:
    heatmap: np.ndarray
    valid_mask: np.ndarray
    projected_peak_uv: Tuple[float, float]
    projected_depth_m: float
    diameter_m: float
    radius_m: float
    sigma_world_m: float
    truncate_sigma: float
    anchor_scene_depth_m: float
    anchor_depth_error_m: float
    anchor_in_frame: bool
    anchor_unoccluded: bool
    visible: bool


class SupportPlaneHeatmapGenerator:
    def __init__(
        self,
        heatmap_size: int = 512,
        radius_m: float = 1.0,
        truncate_sigma: float = 3.0,
        validity_grid_size: int = 64,
        visibility_tolerance_m: float = 0.08,
    ):
        self.heatmap_size = int(heatmap_size)
        self.radius_m = float(radius_m)
        self.truncate_sigma = float(truncate_sigma)
        self.validity_grid_size = max(8, int(validity_grid_size))
        self.visibility_tolerance_m = float(visibility_tolerance_m)
        if self.heatmap_size <= 0:
            raise ValueError("heatmap_size must be positive")
        if self.radius_m <= 0:
            raise ValueError("radius_m must be positive")
        if self.truncate_sigma <= 0:
            raise ValueError("truncate_sigma must be positive")

    @property
    def diameter_m(self) -> float:
        return self.radius_m * 2.0

    @property
    def sigma_m(self) -> float:
        return self.radius_m / self.truncate_sigma

    @staticmethod
    def _bilinear(grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        h, w = grid.shape
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)
        x0 = np.clip(x0, 0, w - 1)
        y0 = np.clip(y0, 0, h - 1)
        wx = x - x0
        wy = y - y0
        return (
            grid[y0, x0] * (1 - wx) * (1 - wy)
            + grid[y0, x1] * wx * (1 - wy)
            + grid[y1, x0] * (1 - wx) * wy
            + grid[y1, x1] * wx * wy
        )

    def prepare_projection(
        self,
        support: SupportPlane,
        camera: CameraSpec,
        before_depth: np.ndarray,
        validity_fn: Optional[Callable[[np.ndarray], bool]] = None,
        validity_grid: Optional[SupportValidityGrid] = None,
    ) -> SupportProjectionContext:
        """Cache geometry validity, ray-plane intersections, and first-hit visibility."""
        if camera.width != self.heatmap_size or camera.height != self.heatmap_size:
            raise ValueError(
                f"camera resolution {camera.width}x{camera.height} does not match "
                f"heatmap_size={self.heatmap_size}"
            )
        depth = np.asarray(before_depth, dtype=np.float32)
        if depth.shape != (camera.height, camera.width):
            raise ValueError(
                f"before_depth shape {depth.shape} does not match camera "
                f"{camera.height}x{camera.width}"
            )

        grid = validity_grid or self.build_validity_grid(support, validity_fn)
        lo = grid.lo
        hi = grid.hi
        grid_valid = grid.values

        origins, directions = camera.pixel_rays()
        denominator = directions @ support.normal_array
        numerator = (support.origin_array - origins) @ support.normal_array
        distance = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=np.abs(denominator) > 1e-8,
        )
        points = origins + distance[..., None] * directions
        delta = points - support.origin_array
        s = delta @ support.e1_array
        t = delta @ support.e2_array

        span = np.maximum(hi - lo, 1e-9)
        grid_x = (s - lo[0]) / span[0] * (self.validity_grid_size - 1)
        grid_y = (t - lo[1]) / span[1] * (self.validity_grid_size - 1)
        finite = np.isfinite(grid_x) & np.isfinite(grid_y) & (distance > 0)
        in_box = (
            finite
            & (grid_x >= 0)
            & (grid_x <= self.validity_grid_size - 1)
            & (grid_y >= 0)
            & (grid_y <= self.validity_grid_size - 1)
        )

        sampled_valid = np.zeros((camera.height, camera.width), dtype=np.float32)
        if np.any(in_box):
            sampled_valid[in_box] = self._bilinear(
                grid_valid.astype(np.float32), grid_x[in_box], grid_y[in_box]
            )

        homogeneous = np.concatenate((points, np.ones((*points.shape[:2], 1))), axis=-1)
        camera_points = homogeneous @ camera.world_to_camera.T
        plane_depth = -camera_points[..., 2]
        visible = (depth > 0) & (np.abs(depth - plane_depth) <= self.visibility_tolerance_m)
        collision_mask = in_box & (sampled_valid >= 0.5)
        visibility_mask = in_box & visible
        return SupportProjectionContext(
            s=s.astype(np.float32),
            t=t.astype(np.float32),
            projectable_mask=finite,
            collision_mask=collision_mask,
            visibility_mask=visibility_mask,
            scene_depth=depth,
        )

    def build_validity_grid(
        self,
        support: SupportPlane,
        validity_fn: Optional[Callable[[np.ndarray], bool]] = None,
    ) -> SupportValidityGrid:
        """Evaluate fixed-rotation footprint validity once for a target/support pair."""
        polygon = support.polygon_array
        lo = polygon.min(axis=0) - self.radius_m
        hi = polygon.max(axis=0) + self.radius_m
        s_values = np.linspace(lo[0], hi[0], self.validity_grid_size)
        t_values = np.linspace(lo[1], hi[1], self.validity_grid_size)
        ss, tt = np.meshgrid(s_values, t_values)
        grid_valid = np.zeros_like(ss, dtype=bool)
        for row in range(self.validity_grid_size):
            for col in range(self.validity_grid_size):
                st = np.array([ss[row, col], tt[row, col]])
                grid_valid[row, col] = validity_fn(st) if validity_fn else True
        return SupportValidityGrid(
            lo=lo,
            hi=hi,
            values=grid_valid,
        )

    def generate(
        self,
        support: SupportPlane,
        anchor_world_xyz: Sequence[float],
        camera: CameraSpec,
        before_depth: Optional[np.ndarray] = None,
        validity_fn: Optional[Callable[[np.ndarray], bool]] = None,
        projection_context: Optional[SupportProjectionContext] = None,
    ) -> ProjectedHeatmapResult:
        context = projection_context
        if context is None:
            if before_depth is None:
                raise ValueError("before_depth is required when projection_context is absent")
            context = self.prepare_projection(support, camera, before_depth, validity_fn)

        anchor = np.asarray(anchor_world_xyz, dtype=np.float64)
        anchor_st = support.world_to_local(anchor)
        distance_m = np.sqrt(
            (context.s - anchor_st[0]) ** 2 + (context.t - anchor_st[1]) ** 2
        )
        heatmap = np.exp(-0.5 * (distance_m / self.sigma_m) ** 2).astype(np.float32)
        heatmap[(distance_m > self.radius_m) | ~context.projectable_mask] = 0.0
        heatmap[~np.isfinite(heatmap)] = 0.0
        heatmap *= context.collision_mask
        heatmap *= context.visibility_mask
        max_value = float(heatmap.max())
        if max_value > 0:
            heatmap /= max_value

        peak_uv, peak_depth = camera.project(anchor[None, :])
        u, v = peak_uv[0]
        row, col = int(round(v)), int(round(u))
        anchor_in_frame = (
            peak_depth[0] > 0
            and 0 <= col < camera.width
            and 0 <= row < camera.height
        )
        anchor_scene_depth = 0.0
        anchor_depth_error = float("inf")
        if anchor_in_frame:
            anchor_scene_depth = float(context.scene_depth[row, col])
            if anchor_scene_depth > 0 and peak_depth[0] > 0:
                anchor_depth_error = abs(anchor_scene_depth - float(peak_depth[0]))
        anchor_unoccluded = (
            peak_depth[0] > 0
            and anchor_scene_depth > 0
            and anchor_depth_error <= self.visibility_tolerance_m
        )
        anchor_visible = (
            anchor_unoccluded
            and 0 <= col < camera.width
            and 0 <= row < camera.height
            and heatmap[row, col] > 0
        )
        return ProjectedHeatmapResult(
            heatmap=heatmap.astype(np.float32),
            valid_mask=(context.collision_mask & context.visibility_mask).astype(np.uint8),
            projected_peak_uv=(float(u), float(v)),
            projected_depth_m=float(peak_depth[0]),
            diameter_m=self.diameter_m,
            radius_m=self.radius_m,
            sigma_world_m=self.sigma_m,
            truncate_sigma=self.truncate_sigma,
            anchor_scene_depth_m=anchor_scene_depth,
            anchor_depth_error_m=anchor_depth_error,
            anchor_in_frame=bool(anchor_in_frame),
            anchor_unoccluded=bool(anchor_unoccluded),
            visible=bool(anchor_visible),
        )
