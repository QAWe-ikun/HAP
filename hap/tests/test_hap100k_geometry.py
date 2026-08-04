from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import trimesh
from dataclasses import replace


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "script"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pretreatment.components.conservative_sat import ConservativeSATValidator, GeometryValidation  # noqa: E402
from pretreatment.components.perspective_renderer import CameraSpec, PerspectiveRenderer, look_at_pose  # noqa: E402
from pretreatment.components.support_plane_heatmap import SupportPlaneHeatmapGenerator  # noqa: E402
from pretreatment.components.support_resolver import SupportResolver  # noqa: E402
from pretreatment.components.translation_augmenter import TranslationAugmenter  # noqa: E402


def _object(name, position, size=(0.5, 0.5, 0.5), description="chair", on_floor=True):
    return SimpleNamespace(
        instance_id=0,
        geom_name=name,
        jid=name,
        model_id=name,
        desc=description,
        pos=list(position),
        rot=[0.0, 0.0, 0.0, 1.0],
        size=list(size),
        mesh=trimesh.creation.box(extents=size),
        is_on_floor=on_floor,
    )


def _room():
    return [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 4.0], [0.0, 0.0, 4.0]]


def test_conservative_sat_rejects_collision_and_accepts_free_translation():
    target = _object("target", (1.0, 0.25, 1.0))
    obstacle = _object("obstacle", (2.0, 0.25, 2.0))
    support, _ = SupportResolver().resolve(target, [target, obstacle], _room())
    validator = ConservativeSATValidator()
    room_polygon = np.asarray(_room())[:, [0, 2]]
    assert validator.validate(target, (1.0, 0.25, 1.0), support, room_polygon, [obstacle]).valid
    assert not validator.validate(target, (2.0, 0.25, 2.0), support, room_polygon, [obstacle]).sat_collision_free


def test_wall_mounted_target_is_excluded_without_object_support():
    target = _object("picture", (0.05, 1.4, 2.0), size=(0.1, 0.8, 0.8), description="wall picture", on_floor=False)
    resolver = SupportResolver(wall_distance=0.25)
    with pytest.raises(ValueError, match="elevated target has no supporting object"):
        resolver.resolve(target, [target], _room())


def test_support_classification_orders_floor_then_ceiling_then_object_surface():
    resolver = SupportResolver(
        room_height=2.8,
        contact_tolerance=0.08,
        ceiling_contact_tolerance=0.03,
    )
    floor_to_ceiling = _object(
        "tall_cabinet", (2.0, 1.4, 2.0), size=(0.6, 2.8, 0.6),
        description="cabinet", on_floor=True,
    )
    floor_support, _ = resolver.resolve(floor_to_ceiling, [floor_to_ceiling], _room())
    assert floor_support.type == "floor"

    table = _object(
        "table", (2.0, 0.5, 2.0), size=(1.0, 1.0, 1.0),
        description="table", on_floor=True,
    )
    ceiling_target = _object(
        "lamp", (2.0, 2.6, 2.0), size=(0.4, 0.4, 0.4),
        description="lamp", on_floor=False,
    )
    center_y, upper_height, top_y = resolver.ceiling_contact_geometry(ceiling_target)
    assert center_y == pytest.approx(2.6)
    assert upper_height == pytest.approx(0.2)
    assert top_y == pytest.approx(2.8)
    ceiling_support, _ = resolver.resolve(ceiling_target, [table, ceiling_target], _room())
    assert ceiling_support.type == "ceiling"

    elevated_target = _object(
        "book", (2.0, 1.45, 2.0), size=(0.4, 0.5, 0.4),
        description="book", on_floor=False,
    )
    object_support, _ = resolver.resolve(elevated_target, [table, elevated_target], _room())
    assert object_support.type == "object_surface"
    assert object_support.support_object_id == "table"


def test_floor_object_touching_wall_translates_along_same_wall():
    target = _object("sofa", (0.3, 0.25, 2.0), size=(0.6, 0.5, 0.8), description="sofa", on_floor=True)
    resolver = SupportResolver(wall_distance=0.1)
    support, anchor = resolver.resolve(target, [target], _room())
    motion_wall = resolver.floor_object_wall_constraint(target, _room())
    assert support.type == "floor"
    assert motion_wall is not None
    augmenter = TranslationAugmenter(
        ConservativeSATValidator(), translations_per_object=1,
        min_translation_m=0.2, min_pair_distance_m=0.2,
    )
    candidates = augmenter.generate(
        target, support, anchor, np.asarray(_room())[:, [0, 2]], [],
        np.random.default_rng(8), motion_wall=motion_wall,
    )
    moved = [item for item in candidates if not item.is_original_pose]
    assert moved and moved[0].type == "wall_translation"
    assert moved[0].augmentation_id == "aug_001"
    assert moved[0].wall_surface_id == motion_wall.surface_id
    normal_motion = np.asarray(moved[0].translation_world_xyz) @ motion_wall.normal_array
    assert abs(normal_motion) < 1e-8


def test_collision_mask_excludes_support_parser_flags():
    validation = GeometryValidation(
        support_contained=False,
        room_contained=True,
        sat_collision_free=True,
        support_contact_valid=False,
        movement_rule_valid=False,
    )
    assert not validation.valid
    assert validation.collision_mask_valid
    assert not GeometryValidation(
        support_contained=True,
        room_contained=True,
        sat_collision_free=False,
        support_contact_valid=True,
    ).collision_mask_valid


def test_perspective_camera_projects_look_target_to_image_center():
    position = np.array([3.0, 3.0, 3.0])
    target = np.array([0.0, 0.0, 0.0])
    camera = CameraSpec(
        camera_id="cam_000",
        width=256,
        height=256,
        fx=220.0,
        fy=220.0,
        cx=127.5,
        cy=127.5,
        camera_to_world=look_at_pose(position, target),
    )
    uv, depth = camera.project(target[None, :])
    assert depth[0] > 0
    assert np.allclose(uv[0], [127.5, 127.5], atol=1e-6)


def test_room_diagonal_crop_camera_places_room_aabb_opposite_corners_outside():
    renderer = PerspectiveRenderer(
        image_size=256,
        yaw_jitter_degrees=(0.0, 0.0),
        pitch_jitter_degrees=(0.0, 0.0),
        roll_jitter_degrees=(0.0, 0.0),
        zoom_jitter=(1.0, 1.0),
        room_height=2.8,
        room_bbox_coverage_ratio=1.15,
        focus_jitter_ratio=0.0,
    )
    camera = renderer.sample_camera(_room(), np.random.default_rng(0))
    corners = renderer._room_bbox_corners(_room())
    coverage, bbox = renderer._bbox_projection(camera, corners)
    assert coverage >= 1.15 - 1e-3
    assert camera.room_bbox_exceeds_image
    assert camera.room_aabb_diagonal_outside
    diagonal = camera.room_aabb_diagonal_uv
    margin = camera.room_aabb_diagonal_outside_margin_px
    assert np.isclose(margin, 256 * 0.02)
    assert all(
        point[0] < -margin
        or point[1] < -margin
        or point[0] > 255 + margin
        or point[1] > 255 + margin
        for point in diagonal
    )
    assert camera.room_aabb_outside_diagonal_indices in ((0, 2), (1, 3))
    assert camera.framing_mode == "room_diagonal_crop"
    assert bbox[0] < 0 or bbox[1] < 0 or bbox[2] > 255 or bbox[3] > 255


def test_room_bbox_corners_are_derived_from_world_aabb():
    bounds_bottom = [
        [0.5, 0.0, 0.0],
        [4.0, 0.0, 0.5],
        [3.5, 0.0, 4.0],
        [0.0, 0.0, 3.5],
    ]
    corners = PerspectiveRenderer(room_height=2.8)._room_bbox_corners(bounds_bottom)
    assert np.allclose(
        corners[:4],
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 0.0, 4.0],
            [0.0, 0.0, 4.0],
        ],
    )


def test_room_diagonal_crop_does_not_force_target_to_image_center():
    renderer = PerspectiveRenderer(
        image_size=256,
        yaw_jitter_degrees=(0.0, 0.0),
        pitch_jitter_degrees=(0.0, 0.0),
        roll_jitter_degrees=(0.0, 0.0),
        zoom_jitter=(1.0, 1.0),
        room_height=2.8,
        room_bbox_coverage_ratio=1.15,
        focus_jitter_ratio=0.18,
    )
    target = np.array([2.0, 0.0, 2.0])
    camera = renderer.sample_camera(
        _room(), np.random.default_rng(7), focus_world_xyz=target
    )
    uv, depth = camera.project(target[None, :])
    assert depth[0] > 0
    assert np.linalg.norm(uv[0] - np.array([camera.cx, camera.cy])) > 5.0
    assert np.linalg.norm(np.asarray(camera.focus_offset_world_xyz)[[0, 2]]) > 0
    assert np.allclose(camera.requested_focus_world_xyz, target)
    assert camera.room_aabb_diagonal_outside


def test_support_plane_gaussian_projects_into_camera_coordinates():
    support = SupportResolver().floor_plane(_room())
    anchor = np.array([2.0, 0.0, 2.0])
    position = np.array([5.0, 5.0, 5.0])
    camera = CameraSpec(
        camera_id="cam_000",
        width=256,
        height=256,
        fx=220.0,
        fy=220.0,
        cx=127.5,
        cy=127.5,
        camera_to_world=look_at_pose(position, anchor),
    )
    origins, directions = camera.pixel_rays()
    denominator = directions @ support.normal_array
    distance = ((support.origin_array - origins) @ support.normal_array) / denominator
    points = origins + distance[..., None] * directions
    homogeneous = np.concatenate((points, np.ones((*points.shape[:2], 1))), axis=-1)
    camera_points = homogeneous @ camera.world_to_camera.T
    depth = -camera_points[..., 2]
    depth[(distance <= 0) | ~np.isfinite(distance)] = 0
    generator = SupportPlaneHeatmapGenerator(
        heatmap_size=256,
        radius_m=1.0,
        truncate_sigma=3.0,
        validity_grid_size=24,
    )
    context = generator.prepare_projection(support, camera, depth)
    result = generator.generate(
        support, anchor, camera, projection_context=context
    )
    assert result.visible
    assert result.anchor_unoccluded
    assert np.isclose(result.diameter_m, 2.0)
    assert np.isclose(result.radius_m, 1.0)
    assert np.isclose(result.sigma_world_m, 1.0 / 3.0)
    anchor_st = support.world_to_local(anchor)
    metric_distance = np.sqrt(
        (context.s - anchor_st[0]) ** 2 + (context.t - anchor_st[1]) ** 2
    )
    assert np.all(result.heatmap[metric_distance > result.radius_m] == 0)
    assert np.isclose(result.heatmap.max(), 1.0)
    row, col = np.unravel_index(np.argmax(result.heatmap), result.heatmap.shape)
    error = np.linalg.norm(np.array([col, row]) - np.asarray(result.projected_peak_uv))
    assert error < 4.0, (row, col, result.projected_peak_uv, error)


def test_projected_gaussian_uses_collision_and_depth_first_masks():
    support = SupportResolver().floor_plane(_room())
    anchor = np.array([2.0, 0.0, 2.0])
    camera = CameraSpec(
        camera_id="cam_000",
        width=128,
        height=128,
        fx=110.0,
        fy=110.0,
        cx=63.5,
        cy=63.5,
        camera_to_world=look_at_pose(np.array([5.0, 5.0, 5.0]), anchor),
    )
    origins, directions = camera.pixel_rays()
    denominator = directions @ support.normal_array
    distance = ((support.origin_array - origins) @ support.normal_array) / denominator
    points = origins + distance[..., None] * directions
    homogeneous = np.concatenate((points, np.ones((*points.shape[:2], 1))), axis=-1)
    camera_points = homogeneous @ camera.world_to_camera.T
    depth = -camera_points[..., 2]
    depth[(distance <= 0) | ~np.isfinite(distance)] = 0
    generator = SupportPlaneHeatmapGenerator(heatmap_size=128, radius_m=1.0)
    context = generator.prepare_projection(support, camera, depth)
    hidden_context = replace(
        context,
        visibility_mask=np.zeros_like(context.visibility_mask),
    )
    result = generator.generate(support, anchor, camera, projection_context=hidden_context)
    assert not hidden_context.visibility_mask.any()
    assert result.heatmap.max() == 0.0
    colliding_context = replace(
        context,
        collision_mask=np.zeros_like(context.collision_mask),
    )
    colliding_result = generator.generate(
        support, anchor, camera, projection_context=colliding_context
    )
    assert colliding_result.heatmap.max() == 0.0


def test_collision_grid_resampling_requires_all_four_cell_corners():
    grid = np.ones((2, 2), dtype=bool)
    grid[1, 1] = False
    sampled = SupportPlaneHeatmapGenerator._conservative_cell_values(
        grid,
        np.array([0.1, 0.9]),
        np.array([0.1, 0.9]),
    )
    assert not sampled.any()
    assert SupportPlaneHeatmapGenerator._conservative_cell_values(
        np.ones((2, 2), dtype=bool),
        np.array([0.5]),
        np.array([0.5]),
    ).item()


def test_support_plane_gaussian_rejects_occluded_anchor():
    support = SupportResolver().floor_plane(_room())
    anchor = np.array([2.0, 0.0, 2.0])
    camera = CameraSpec(
        camera_id="cam_000",
        width=128,
        height=128,
        fx=110.0,
        fy=110.0,
        cx=63.5,
        cy=63.5,
        camera_to_world=look_at_pose(np.array([5.0, 5.0, 5.0]), anchor),
    )
    origins, directions = camera.pixel_rays()
    denominator = directions @ support.normal_array
    distance = ((support.origin_array - origins) @ support.normal_array) / denominator
    points = origins + distance[..., None] * directions
    homogeneous = np.concatenate((points, np.ones((*points.shape[:2], 1))), axis=-1)
    camera_points = homogeneous @ camera.world_to_camera.T
    depth = -camera_points[..., 2]
    depth[(distance <= 0) | ~np.isfinite(distance)] = 0
    uv, anchor_depth = camera.project(anchor[None, :])
    col, row = map(lambda value: int(round(value)), uv[0])
    depth[row, col] = anchor_depth[0] - 0.5

    result = SupportPlaneHeatmapGenerator(
        heatmap_size=128,
        radius_m=0.15,
        truncate_sigma=3.0,
        validity_grid_size=24,
        visibility_tolerance_m=0.08,
    ).generate(support, anchor, camera, depth)
    assert not result.anchor_unoccluded
    assert not result.visible
    assert result.anchor_depth_error_m > 0.08
