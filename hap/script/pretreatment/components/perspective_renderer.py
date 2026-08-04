"""Perspective rendering and camera geometry for camera-aligned supervision."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import logging
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


logger = logging.getLogger(__name__)


def _unit(value: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(value)
    if norm < 1e-9:
        raise ValueError("zero-length camera direction")
    return value / norm


def look_at_pose(position: Sequence[float], target: Sequence[float], roll_degrees: float = 0.0) -> np.ndarray:
    """Create an OpenGL camera-to-world matrix looking from position to target."""
    position = np.asarray(position, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = _unit(target - position)
    world_up = np.array([0.0, 1.0, 0.0])
    right = _unit(np.cross(forward, world_up))
    up = _unit(np.cross(right, forward))
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = right
    pose[:3, 1] = up
    pose[:3, 2] = -forward
    pose[:3, 3] = position
    if roll_degrees:
        roll = np.eye(4)
        roll[:3, :3] = Rotation.from_euler("z", roll_degrees, degrees=True).as_matrix()
        pose = pose @ roll
    return pose


@dataclass(frozen=True)
class CameraSpec:
    camera_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    camera_to_world: np.ndarray
    yaw_delta_deg: float = 0.0
    pitch_delta_deg: float = 0.0
    roll_delta_deg: float = 0.0
    zoom_factor: float = 1.0
    orbit_azimuth_deg: float = 45.0
    framing_mode: str = "calibrated"
    focus_world_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    requested_focus_world_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    focus_offset_world_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    view_angle_from_previous_deg: float = 0.0
    minimum_view_angle_deg: float = 0.0
    sampling_attempt_index: int = 0
    camera_distance_m: float = 0.0
    room_bbox_coverage_ratio: float = 0.0
    room_bbox_uv: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    room_bbox_exceeds_image: bool = False
    room_aabb_diagonal_outside: bool = False
    room_aabb_diagonal_outside_margin_px: float = 0.0
    room_aabb_outside_diagonal_indices: Tuple[int, int] = (-1, -1)
    room_aabb_diagonal_uv: Tuple[Tuple[float, float], Tuple[float, float]] = (
        (0.0, 0.0),
        (0.0, 0.0),
    )

    @property
    def world_to_camera(self) -> np.ndarray:
        return np.linalg.inv(self.camera_to_world)

    @property
    def position(self) -> np.ndarray:
        return self.camera_to_world[:3, 3]

    def intrinsics(self) -> np.ndarray:
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ])

    def project(self, points_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        points = np.atleast_2d(np.asarray(points_world, dtype=np.float64))
        homogeneous = np.column_stack((points, np.ones(len(points))))
        camera = (self.world_to_camera @ homogeneous.T).T[:, :3]
        depth = -camera[:, 2]
        safe = np.maximum(depth, 1e-9)
        u = self.fx * camera[:, 0] / safe + self.cx
        v = self.cy - self.fy * camera[:, 1] / safe
        return np.column_stack((u, v)), depth

    def pixel_rays(self) -> Tuple[np.ndarray, np.ndarray]:
        rows, cols = np.indices((self.height, self.width), dtype=np.float64)
        x = (cols - self.cx) / self.fx
        y = -(rows - self.cy) / self.fy
        directions_camera = np.stack((x, y, -np.ones_like(x)), axis=-1)
        directions_camera /= np.linalg.norm(directions_camera, axis=-1, keepdims=True)
        directions_world = directions_camera @ self.camera_to_world[:3, :3].T
        origins = np.broadcast_to(self.position, directions_world.shape)
        return origins, directions_world

    def to_metadata(self) -> dict:
        quaternion = Rotation.from_matrix(self.camera_to_world[:3, :3]).as_quat()
        return {
            "camera_id": self.camera_id,
            "projection": "perspective",
            "width": self.width,
            "height": self.height,
            "position_world_xyz": self.position.tolist(),
            "rotation_xyzw": quaternion.tolist(),
            "intrinsics": self.intrinsics().tolist(),
            "camera_to_world": self.camera_to_world.tolist(),
            "world_to_camera": self.world_to_camera.tolist(),
            "augmentation": {
                "yaw_delta_deg": self.yaw_delta_deg,
                "pitch_delta_deg": self.pitch_delta_deg,
                "roll_delta_deg": self.roll_delta_deg,
                "zoom_factor": self.zoom_factor,
                "orbit_azimuth_deg": self.orbit_azimuth_deg,
            },
            "framing": {
                "mode": self.framing_mode,
                "focus_world_xyz": list(self.focus_world_xyz),
                "requested_focus_world_xyz": list(self.requested_focus_world_xyz),
                "focus_offset_world_xyz": list(self.focus_offset_world_xyz),
                "view_angle_from_previous_deg": self.view_angle_from_previous_deg,
                "minimum_view_angle_deg": self.minimum_view_angle_deg,
                "sampling_attempt_index": self.sampling_attempt_index,
                "camera_distance_m": self.camera_distance_m,
                "room_bbox_coverage_ratio": self.room_bbox_coverage_ratio,
                "room_bbox_uv": list(self.room_bbox_uv),
                "room_bbox_exceeds_image": self.room_bbox_exceeds_image,
                "room_aabb_diagonal_outside": self.room_aabb_diagonal_outside,
                "room_aabb_diagonal_outside_margin_px": (
                    self.room_aabb_diagonal_outside_margin_px
                ),
                "room_aabb_outside_diagonal_indices": list(
                    self.room_aabb_outside_diagonal_indices
                ),
                "room_aabb_diagonal_uv": [list(point) for point in self.room_aabb_diagonal_uv],
            },
        }


class PerspectiveRenderer:
    def __init__(
        self,
        image_size: int = 256,
        vertical_fov_degrees: float = 55.0,
        yaw_jitter_degrees: Tuple[float, float] = (-8.0, 8.0),
        pitch_jitter_degrees: Tuple[float, float] = (-5.0, 5.0),
        roll_jitter_degrees: Tuple[float, float] = (-2.0, 2.0),
        zoom_jitter: Tuple[float, float] = (0.9, 1.1),
        room_height: float = 2.8,
        room_bbox_coverage_ratio: float = 1.15,
        focus_jitter_ratio: float = 0.18,
        room_diagonal_margin_ratio: float = 0.02,
        framing_mode: str = "room_diagonal_crop",
    ):
        self.image_size = int(image_size)
        self.vertical_fov_degrees = float(vertical_fov_degrees)
        self.yaw_jitter_degrees = tuple(map(float, yaw_jitter_degrees))
        self.pitch_jitter_degrees = tuple(map(float, pitch_jitter_degrees))
        self.roll_jitter_degrees = tuple(map(float, roll_jitter_degrees))
        self.zoom_jitter = tuple(map(float, zoom_jitter))
        self.room_height = float(room_height)
        self.room_bbox_coverage_ratio = float(room_bbox_coverage_ratio)
        self.focus_jitter_ratio = float(focus_jitter_ratio)
        self.room_diagonal_margin_ratio = float(room_diagonal_margin_ratio)
        self.framing_mode = str(framing_mode)
        if self.room_bbox_coverage_ratio <= 1.0:
            raise ValueError("room_bbox_coverage_ratio must exceed 1.0")
        if not 0.0 <= self.focus_jitter_ratio <= 0.5:
            raise ValueError("focus_jitter_ratio must be in [0, 0.5]")
        if not 0.0 <= self.room_diagonal_margin_ratio <= 0.25:
            raise ValueError("room_diagonal_margin_ratio must be in [0, 0.25]")

    def _room_bbox_corners(self, bounds_bottom: Sequence[Sequence[float]]) -> np.ndarray:
        bounds = np.asarray(bounds_bottom, dtype=np.float64)
        floor_y = float(np.median(bounds[:, 1]))
        x_min, x_max = float(bounds[:, 0].min()), float(bounds[:, 0].max())
        z_min, z_max = float(bounds[:, 2].min()), float(bounds[:, 2].max())
        floor = np.array(
            [
                [x_min, floor_y, z_min],
                [x_max, floor_y, z_min],
                [x_max, floor_y, z_max],
                [x_min, floor_y, z_max],
            ],
            dtype=np.float64,
        )
        ceiling = floor.copy()
        ceiling[:, 1] = floor_y + self.room_height
        return np.concatenate((floor, ceiling), axis=0)

    @staticmethod
    def _bbox_projection(camera: CameraSpec, corners: np.ndarray) -> Tuple[float, Tuple[float, float, float, float]]:
        uv, depth = camera.project(corners)
        if np.any(depth <= 0.03) or not np.all(np.isfinite(uv)):
            return float("inf"), (-float("inf"), -float("inf"), float("inf"), float("inf"))
        u_min, v_min = uv.min(axis=0)
        u_max, v_max = uv.max(axis=0)
        coverage = max(
            float((u_max - u_min) / camera.width),
            float((v_max - v_min) / camera.height),
        )
        return coverage, (float(u_min), float(v_min), float(u_max), float(v_max))

    def _outside_room_aabb_diagonal(
        self,
        camera: CameraSpec,
        floor_aabb_corners: np.ndarray,
    ) -> Tuple[bool, Tuple[int, int], Tuple[Tuple[float, float], Tuple[float, float]]]:
        points = np.asarray(floor_aabb_corners, dtype=np.float64)
        uv, depth = camera.project(points)
        margin = self.room_diagonal_margin_ratio * min(camera.width, camera.height)

        def outside(point: Tuple[float, float]) -> bool:
            u, v = point
            return (
                u < -margin
                or v < -margin
                or u > camera.width - 1 + margin
                or v > camera.height - 1 + margin
            )

        if len(points) != 4:
            return False, (-1, -1), ((0.0, 0.0), (0.0, 0.0))
        pairs = [(0, 2), (1, 3)]
        for i, j in pairs:
            pair_uv = (tuple(map(float, uv[i])), tuple(map(float, uv[j])))
            if depth[i] > 0.03 and depth[j] > 0.03 and outside(pair_uv[0]) and outside(pair_uv[1]):
                return True, (i, j), pair_uv
        i, j = pairs[0]
        return False, (-1, -1), (tuple(map(float, uv[i])), tuple(map(float, uv[j])))

    def _framed_camera(
        self,
        focus: np.ndarray,
        direction: np.ndarray,
        focal: float,
        roll: float,
        camera_id: str,
        corners: np.ndarray,
        floor_aabb_corners: np.ndarray,
        yaw: float,
        pitch: float,
        zoom: float,
        orbit_azimuth: float,
        focus_offset: np.ndarray,
    ) -> CameraSpec:
        span = max(float(np.ptp(corners[:, 0])), float(np.ptp(corners[:, 2])), 1.0)

        def make(distance: float) -> CameraSpec:
            position = focus + direction * distance
            return CameraSpec(
                camera_id=camera_id,
                width=self.image_size,
                height=self.image_size,
                fx=focal,
                fy=focal,
                cx=(self.image_size - 1) / 2,
                cy=(self.image_size - 1) / 2,
                camera_to_world=look_at_pose(position, focus, roll_degrees=roll),
                yaw_delta_deg=yaw,
                pitch_delta_deg=pitch,
                roll_delta_deg=roll,
                zoom_factor=zoom,
                orbit_azimuth_deg=orbit_azimuth,
                framing_mode=self.framing_mode,
                focus_world_xyz=tuple(map(float, focus)),
                requested_focus_world_xyz=tuple(map(float, focus - focus_offset)),
                focus_offset_world_xyz=tuple(map(float, focus_offset)),
                camera_distance_m=float(distance),
            )

        def meets_crop_constraint(camera: CameraSpec) -> bool:
            coverage, bbox = self._bbox_projection(camera, corners)
            diagonal_outside, _, _ = self._outside_room_aabb_diagonal(
                camera, floor_aabb_corners
            )
            return coverage >= self.room_bbox_coverage_ratio and diagonal_outside

        low = 0.35 * span
        high = 4.0 * span
        while not meets_crop_constraint(make(low)) and low > 1e-3 * span:
            low *= 0.7
        while meets_crop_constraint(make(high)):
            high *= 1.5
            if high > 100.0 * span:
                break
        for _ in range(32):
            middle = (low + high) / 2.0
            if meets_crop_constraint(make(middle)):
                low = middle
            else:
                high = middle

        camera = make(low)
        coverage, bbox = self._bbox_projection(camera, corners)
        diagonal_outside, diagonal_indices, diagonal_uv = self._outside_room_aabb_diagonal(
            camera, floor_aabb_corners
        )
        u_min, v_min, u_max, v_max = bbox
        exceeds = (
            u_min < 0
            or v_min < 0
            or u_max > camera.width - 1
            or v_max > camera.height - 1
        )
        return CameraSpec(
            **{
                **camera.__dict__,
                "room_bbox_coverage_ratio": float(coverage),
                "room_bbox_uv": bbox,
                "room_bbox_exceeds_image": bool(exceeds),
                "room_aabb_diagonal_outside": bool(diagonal_outside),
                "room_aabb_diagonal_outside_margin_px": float(
                    self.room_diagonal_margin_ratio * min(camera.width, camera.height)
                ),
                "room_aabb_outside_diagonal_indices": diagonal_indices,
                "room_aabb_diagonal_uv": diagonal_uv,
            }
        )

    def sample_camera(
        self,
        bounds_bottom: Sequence[Sequence[float]],
        rng: np.random.Generator,
        camera_id: str = "cam_000",
        focus_world_xyz: Optional[Sequence[float]] = None,
    ) -> CameraSpec:
        bounds = np.asarray(bounds_bottom, dtype=np.float64)
        x_min, x_max = bounds[:, 0].min(), bounds[:, 0].max()
        z_min, z_max = bounds[:, 2].min(), bounds[:, 2].max()
        floor_y = float(np.median(bounds[:, 1]))
        room_center = np.array([
            (x_min + x_max) / 2,
            floor_y + self.room_height / 2.0,
            (z_min + z_max) / 2,
        ])
        center = room_center.copy()
        if focus_world_xyz is not None:
            requested_focus = np.asarray(focus_world_xyz, dtype=np.float64)
            center = requested_focus.copy()

        base_focus = center.copy()
        focus_offset = np.array([
            rng.uniform(-self.focus_jitter_ratio, self.focus_jitter_ratio) * max(x_max - x_min, 1.0),
            0.0,
            rng.uniform(-self.focus_jitter_ratio, self.focus_jitter_ratio) * max(z_max - z_min, 1.0),
        ])
        center += focus_offset
        center[0] = np.clip(center[0], x_min, x_max)
        center[2] = np.clip(center[2], z_min, z_max)
        focus_offset = center - base_focus

        yaw = float(rng.uniform(*self.yaw_jitter_degrees))
        pitch = float(rng.uniform(*self.pitch_jitter_degrees))
        roll = float(rng.uniform(*self.roll_jitter_degrees))
        zoom = float(rng.uniform(*self.zoom_jitter))
        base_azimuth = float(rng.choice([45.0, 135.0, 225.0, 315.0]))

        base_focal = (self.image_size / 2) / np.tan(np.deg2rad(self.vertical_fov_degrees) / 2)
        focal = float(base_focal * zoom)
        orbit_azimuth = base_azimuth + yaw
        base_elevation = np.rad2deg(np.arctan2(0.95, np.sqrt(2.0) * 0.82))
        azimuth_rad = np.deg2rad(orbit_azimuth)
        elevation_rad = np.deg2rad(base_elevation + pitch)
        direction = _unit(np.array([
            np.cos(elevation_rad) * np.cos(azimuth_rad),
            np.sin(elevation_rad),
            np.cos(elevation_rad) * np.sin(azimuth_rad),
        ]))
        corners = self._room_bbox_corners(bounds_bottom)
        floor_aabb_corners = corners[:4]
        return self._framed_camera(
            focus=center,
            direction=direction,
            focal=focal,
            roll=roll,
            camera_id=camera_id,
            corners=corners,
            floor_aabb_corners=floor_aabb_corners,
            yaw=yaw,
            pitch=pitch,
            zoom=zoom,
            orbit_azimuth=orbit_azimuth,
            focus_offset=focus_offset,
        )

    @staticmethod
    def _to_pyrender_scene(scene: trimesh.Scene):
        import pyrender
        result = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.2, 0.2, 0.2])
        nodes_by_geometry = {}
        for name, geometry in scene.geometry.items():
            if isinstance(geometry, trimesh.Trimesh):
                try:
                    nodes_by_geometry[name] = result.add(
                        pyrender.Mesh.from_trimesh(geometry, smooth=False),
                        name=name,
                    )
                except Exception as exc:
                    logger.debug("skip render mesh %s: %s", name, exc)
        return result, nodes_by_geometry

    @staticmethod
    def _add_camera_and_light(py_scene, camera: CameraSpec):
        import pyrender
        intrinsics = pyrender.IntrinsicsCamera(
            fx=camera.fx, fy=camera.fy, cx=camera.cx, cy=camera.cy,
            znear=0.03, zfar=100.0,
        )
        py_scene.add(intrinsics, pose=camera.camera_to_world)
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
        py_scene.add(light, pose=camera.camera_to_world)

    def render(self, scene: trimesh.Scene, camera: CameraSpec) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        renderer = None
        try:
            import pyrender
            py_scene, _ = self._to_pyrender_scene(scene)
            self._add_camera_and_light(py_scene, camera)
            renderer = pyrender.OffscreenRenderer(camera.width, camera.height)
            color, depth = renderer.render(py_scene)
            return color, depth.astype(np.float32)
        except Exception as exc:
            logger.debug("perspective render failed: %s", exc)
            return None, None
        finally:
            if renderer is not None:
                renderer.delete()

    def render_with_visibility(
        self,
        scene: trimesh.Scene,
        camera: CameraSpec,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, int]]:
        """Render RGB/depth and count first-hit pixels for every scene geometry."""
        renderer = None
        try:
            import pyrender
            py_scene, nodes_by_geometry = self._to_pyrender_scene(scene)
            self._add_camera_and_light(py_scene, camera)
            renderer = pyrender.OffscreenRenderer(camera.width, camera.height)
            color, depth = renderer.render(py_scene)

            segmentation_colors = {}
            name_by_code = {}
            for code, name in enumerate(sorted(nodes_by_geometry), start=1):
                if code >= 2 ** 24:
                    raise ValueError("too many scene geometries for 24-bit instance segmentation")
                rgb = np.array(
                    [code & 255, (code >> 8) & 255, (code >> 16) & 255],
                    dtype=np.uint8,
                )
                segmentation_colors[nodes_by_geometry[name]] = rgb
                name_by_code[code] = name

            segmentation, _ = renderer.render(
                py_scene,
                flags=pyrender.RenderFlags.SEG,
                seg_node_map=segmentation_colors,
            )
            rgb = np.asarray(segmentation, dtype=np.uint32)[..., :3]
            codes = rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16)
            unique_codes, counts = np.unique(codes, return_counts=True)
            visible_pixels = {
                name_by_code[int(code)]: int(count)
                for code, count in zip(unique_codes, counts)
                if int(code) in name_by_code
            }
            return color, depth.astype(np.float32), visible_pixels
        except Exception as exc:
            logger.debug("perspective render with visibility failed: %s", exc)
            return None, None, {}
        finally:
            if renderer is not None:
                renderer.delete()

    def render_object_reference(self, mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
        centered = mesh.copy()
        centered.apply_translation(-centered.bounding_box.centroid)
        extent = max(float(centered.extents.max()), 0.1)
        scene = trimesh.Scene(centered)
        position = np.array([1.6 * extent, 1.2 * extent, 1.6 * extent])
        pose = look_at_pose(position, np.zeros(3))
        focal = (self.image_size / 2) / np.tan(np.deg2rad(45.0) / 2)
        camera = CameraSpec(
            camera_id="object_camera",
            width=self.image_size,
            height=self.image_size,
            fx=focal,
            fy=focal,
            cx=(self.image_size - 1) / 2,
            cy=(self.image_size - 1) / 2,
            camera_to_world=pose,
        )
        color, _ = self.render(scene, camera)
        return color
