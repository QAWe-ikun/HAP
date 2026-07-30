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
    ):
        self.image_size = int(image_size)
        self.vertical_fov_degrees = float(vertical_fov_degrees)
        self.yaw_jitter_degrees = tuple(map(float, yaw_jitter_degrees))
        self.pitch_jitter_degrees = tuple(map(float, pitch_jitter_degrees))
        self.roll_jitter_degrees = tuple(map(float, roll_jitter_degrees))
        self.zoom_jitter = tuple(map(float, zoom_jitter))

    def sample_camera(
        self,
        bounds_bottom: Sequence[Sequence[float]],
        rng: np.random.Generator,
        camera_id: str = "cam_000",
    ) -> CameraSpec:
        bounds = np.asarray(bounds_bottom, dtype=np.float64)
        x_min, x_max = bounds[:, 0].min(), bounds[:, 0].max()
        z_min, z_max = bounds[:, 2].min(), bounds[:, 2].max()
        floor_y = float(np.median(bounds[:, 1]))
        center = np.array([(x_min + x_max) / 2, floor_y + 0.8, (z_min + z_max) / 2])
        span = max(x_max - x_min, z_max - z_min, 1.0)
        position = center + np.array([0.82 * span, 0.95 * span, 0.82 * span])

        yaw = float(rng.uniform(*self.yaw_jitter_degrees))
        pitch = float(rng.uniform(*self.pitch_jitter_degrees))
        roll = float(rng.uniform(*self.roll_jitter_degrees))
        zoom = float(rng.uniform(*self.zoom_jitter))

        base_direction = center - position
        rotation = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
        target = position + rotation @ base_direction
        pose = look_at_pose(position, target, roll_degrees=roll)

        base_focal = (self.image_size / 2) / np.tan(np.deg2rad(self.vertical_fov_degrees) / 2)
        focal = float(base_focal * zoom)
        return CameraSpec(
            camera_id=camera_id,
            width=self.image_size,
            height=self.image_size,
            fx=focal,
            fy=focal,
            cx=(self.image_size - 1) / 2,
            cy=(self.image_size - 1) / 2,
            camera_to_world=pose,
            yaw_delta_deg=yaw,
            pitch_delta_deg=pitch,
            roll_delta_deg=roll,
            zoom_factor=zoom,
        )

    @staticmethod
    def _to_pyrender_scene(scene: trimesh.Scene):
        import pyrender
        result = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.2, 0.2, 0.2])
        for name, geometry in scene.geometry.items():
            if isinstance(geometry, trimesh.Trimesh):
                try:
                    result.add(pyrender.Mesh.from_trimesh(geometry, smooth=False), name=name)
                except Exception as exc:
                    logger.debug("skip render mesh %s: %s", name, exc)
        return result

    def render(self, scene: trimesh.Scene, camera: CameraSpec) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        import pyrender
        renderer = None
        try:
            py_scene = self._to_pyrender_scene(scene)
            intrinsics = pyrender.IntrinsicsCamera(
                fx=camera.fx, fy=camera.fy, cx=camera.cx, cy=camera.cy,
                znear=0.03, zfar=100.0,
            )
            py_scene.add(intrinsics, pose=camera.camera_to_world)
            light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
            py_scene.add(light, pose=camera.camera_to_world)
            renderer = pyrender.OffscreenRenderer(camera.width, camera.height)
            color, depth = renderer.render(py_scene)
            return color, depth.astype(np.float32)
        except Exception as exc:
            logger.debug("perspective render failed: %s", exc)
            return None, None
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
