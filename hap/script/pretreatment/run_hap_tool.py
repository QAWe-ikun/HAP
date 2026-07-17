"""Execute HAP-Place requests emitted by an external scene-generation agent.

The request contains simulator-neutral meshes plus the Agent's rotation and
asset-size proposals. HAP predicts translation, performs score-ordered
geometric release search, then settles directly in the requested downstream
simulator.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from script.pretreatment.components.renderer import OrthoRenderer
from script.pretreatment.run_hap_place import (
    SampleFailure,
    _export_physics_handoff,
    _load_heatmap_model,
    _predict_heatmap,
    _run_physics,
)
from utils.hap_place import (
    CameraModel,
    FirstHitProjector,
    VoxelGridSpec,
    compose_release_transform,
    concatenate_scene_mesh,
    decompose_transform,
    parse_pose_proposal,
    prepare_target_mesh,
    score_ordered_release_search,
    voxelize_scene,
    voxelize_target_kernel,
)
from utils.physics_backend import (
    PhysicsBackendConfig,
    create_physics_backend,
    describe_backend,
)


REQUEST_SCHEMA = "hap_place_tool_request_v1"
RESULT_SCHEMA = "hap_place_tool_result_v1"

# SAGE uses Z-up. HAP uses Y-up. This is a proper rotation, not an axis swap.
SAGE_TO_HAP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
HAP_TO_SAGE = np.linalg.inv(SAGE_TO_HAP)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HAP as an agent placement tool")
    parser.add_argument("--request_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--voxel_resolution", type=int, default=256)
    parser.add_argument("--minimum_release_height_voxels", type=int, default=1)
    parser.add_argument("--max_candidates", type=int, default=65536)
    parser.add_argument("--minimum_heatmap_score", type=float, default=None)
    parser.add_argument("--physics_backend", default="none")
    parser.add_argument("--isaac_python", default=None)
    parser.add_argument("--physics_timeout", type=float, default=300.0)
    parser.add_argument("--physics_shared_root", default=None)
    parser.add_argument("--physics_queue_root", default=None)
    parser.add_argument("--physics_poll_seconds", type=float, default=1.0)
    parser.add_argument("--physics_max_retries", type=int, default=2)
    parser.add_argument("--simulation_seconds", type=float, default=5.0)
    parser.add_argument("--physics_hz", type=float, default=120.0)
    parser.add_argument("--stable_frames", type=int, default=60)
    parser.add_argument("--support_frames", type=int, default=30)
    parser.add_argument("--linear_velocity_threshold", type=float, default=0.01)
    parser.add_argument("--angular_velocity_threshold", type=float, default=0.05)
    parser.add_argument("--support_normal_min_dot", type=float, default=0.7)
    parser.add_argument("--support_contact_height_tolerance", type=float, default=0.03)
    parser.add_argument("--penetration_threshold", type=float, default=0.005)
    parser.add_argument("--tilt_threshold_degrees", type=float, default=15.0)
    parser.add_argument("--max_horizontal_displacement", type=float, default=0.1)
    parser.add_argument("--save_physics_usd", action="store_true")
    return parser.parse_args()


def _load_json_object(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _load_mesh(path_value: str, name: str) -> trimesh.Trimesh:
    path = Path(path_value)
    if not path.exists():
        raise SampleFailure("missing_mesh", f"{name} mesh does not exist: {path}")
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [geometry for geometry in loaded.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
        if not meshes:
            raise SampleFailure("empty_mesh", f"{name} has no triangle geometry: {path}")
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise SampleFailure("invalid_mesh", f"Unsupported {name} geometry: {path}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise SampleFailure("empty_mesh", f"{name} is empty: {path}")
    return mesh


def _basis_change_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    converted = mesh.copy()
    converted.apply_transform(SAGE_TO_HAP)
    return converted


def _sage_room_bounds(room: Mapping[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
    origin = np.asarray(room.get("origin_xyz"), dtype=np.float64)
    dimensions = np.asarray(room.get("dimensions_xyz"), dtype=np.float64)
    if origin.shape != (3,) or dimensions.shape != (3,) or np.any(dimensions <= 0):
        raise ValueError("room requires positive origin_xyz and dimensions_xyz vectors")
    width, length, height = dimensions
    x0, y0, z0 = origin
    sage_bottom = np.array(
        [[x0, y0, z0], [x0 + width, y0, z0], [x0 + width, y0 + length, z0], [x0, y0 + length, z0]],
        dtype=np.float64,
    )
    sage_top = sage_bottom.copy()
    sage_top[:, 2] += height
    bottom = (SAGE_TO_HAP @ np.c_[sage_bottom, np.ones(4)].T).T[:, :3]
    top = (SAGE_TO_HAP @ np.c_[sage_top, np.ones(4)].T).T[:, :3]
    return bottom.tolist(), top.tolist()


def _write_image(path: Path, image: np.ndarray | None, kind: str) -> None:
    if image is None:
        raise SampleFailure("render_failed", f"Failed to render {kind}")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def _placement_query(target: Mapping[str, Any]) -> str:
    parts = []
    description = str(target.get("description") or "").strip()
    request = str(target.get("placement_request") or "").strip()
    support_id = str(target.get("support_id") or "").strip()
    if description:
        parts.append(f"Target object: {description}")
    if request and request != description:
        parts.append(f"Placement request: {request}")
    if support_id:
        parts.append(f"Required support object: {support_id}")
    return ". ".join(parts)


def _sage_pose_from_hap(transform_hap: np.ndarray) -> Dict[str, Any]:
    transform_sage = HAP_TO_SAGE @ transform_hap @ SAGE_TO_HAP
    decomposed = decompose_transform(transform_sage)
    euler = Rotation.from_quat(decomposed["rotation_xyzw"]).as_euler("xyz", degrees=True)
    return {
        "position_xyz": decomposed["position_xyz"],
        "rotation_euler_degrees_xyz": euler.tolist(),
        "rotation_xyzw": decomposed["rotation_xyzw"],
        "scale_xyz": decomposed["scale_xyz"],
        "original_to_world": decomposed["transform"],
    }


def _physics_args(args: argparse.Namespace, mass: float) -> SimpleNamespace:
    return SimpleNamespace(
        physics_backend=args.physics_backend,
        simulation_seconds=args.simulation_seconds,
        physics_hz=args.physics_hz,
        stable_frames=args.stable_frames,
        support_frames=args.support_frames,
        linear_velocity_threshold=args.linear_velocity_threshold,
        angular_velocity_threshold=args.angular_velocity_threshold,
        support_normal_min_dot=args.support_normal_min_dot,
        support_contact_height_tolerance=args.support_contact_height_tolerance,
        penetration_threshold=args.penetration_threshold,
        tilt_threshold_degrees=args.tilt_threshold_degrees,
        max_horizontal_displacement=args.max_horizontal_displacement,
        mass=mass,
        save_physics_usd=args.save_physics_usd,
    )


def _process_target(
    target: Mapping[str, Any],
    scene: trimesh.Scene,
    bounds_bottom: Sequence[Sequence[float]],
    bounds_top: Sequence[Sequence[float]],
    model: torch.nn.Module,
    device: torch.device,
    renderer: OrthoRenderer,
    backend: Any,
    args: argparse.Namespace,
    work_dir: Path,
) -> Dict[str, Any]:
    object_id = str(target.get("object_id", ""))
    if not object_id:
        raise SampleFailure("missing_object_id", "HAP target has no object_id")
    pose_source = str(target.get("pose_source") or "sage_agent")
    pose = parse_pose_proposal(target.get("pose_proposal"), source=pose_source)
    if pose is None:
        raise SampleFailure(
            "missing_pose_proposal",
            f"Target {object_id} has no valid rotation and size/scale proposal",
        )

    target_mesh = _basis_change_mesh(_load_mesh(str(target.get("mesh_path", "")), object_id))
    target_dir = work_dir / object_id
    room_path = target_dir / "room.png"
    object_path = target_dir / "object.png"
    _write_image(room_path, renderer.render_top_view(scene, list(bounds_bottom)), "room image")
    _write_image(
        object_path,
        renderer.render_object_reference(target_mesh, list(bounds_bottom)),
        "target image",
    )

    started = time.perf_counter()
    heatmap, image_size = _predict_heatmap(
        model=model,
        room_path=room_path,
        object_path=object_path,
        description=_placement_query(target),
        device=device,
    )
    heatmap_seconds = time.perf_counter() - started
    prepared = prepare_target_mesh(target_mesh, pose)
    grid_spec = VoxelGridSpec.from_room_bounds(
        bounds_bottom=bounds_bottom,
        bounds_top=bounds_top,
        resolution=args.voxel_resolution,
    )
    voxel_started = time.perf_counter()
    occupancy, voxel_stats = voxelize_scene(scene, grid_spec)
    if voxel_stats["failures"]:
        raise SampleFailure(
            "scene_voxelization_failed",
            f"Failed to voxelize {len(voxel_stats['failures'])} scene meshes",
        )
    voxel_stats.update(occupancy.mark_outside_room(bounds_bottom, bounds_top))
    target_kernel = voxelize_target_kernel(
        prepared.mesh,
        pitch=grid_spec.pitch,
        minimum_release_height_voxels=args.minimum_release_height_voxels,
    )
    voxel_seconds = time.perf_counter() - voxel_started

    scene_mesh = concatenate_scene_mesh(scene)
    camera = CameraModel.top_down_from_bounds(bounds_bottom, image_size=image_size)
    search_started = time.perf_counter()
    search = score_ordered_release_search(
        heatmap=heatmap,
        camera=camera,
        projector=FirstHitProjector(scene_mesh=scene_mesh, occupancy=occupancy),
        target_kernel=target_kernel,
        max_candidates=args.max_candidates,
        minimum_score=args.minimum_heatmap_score,
    )
    search_seconds = time.perf_counter() - search_started
    if search is None:
        raise SampleFailure("no_feasible_release", f"No feasible HAP release for {object_id}")

    release_transform = compose_release_transform(
        release_bottom_world_xyz=search.release_bottom_world_xyz,
        original_to_prepared=prepared.original_to_prepared,
    )
    physics_args = _physics_args(args, float(target.get("mass", 1.0)))
    manifest_path = _export_physics_handoff(
        work_dir=work_dir,
        sample_id=object_id,
        scene_mesh=scene_mesh,
        prepared_target=prepared.mesh,
        release_bottom_world_xyz=search.release_bottom_world_xyz,
        original_to_prepared=prepared.original_to_prepared,
        args=physics_args,
    )
    physics = None
    final_transform = release_transform
    status = "release_ready"
    if backend.name != "none":
        physics = _run_physics(backend, manifest_path)
        if physics.get("final_transform_original_to_world") is not None:
            final_transform = np.asarray(physics["final_transform_original_to_world"], dtype=np.float64)
        status = "simulator_ready" if physics.get("sim_ready") else "physics_failed"

    if status in {"release_ready", "simulator_ready"}:
        placed_mesh = target_mesh.copy()
        placed_mesh.apply_transform(final_transform)
        scene.add_geometry(placed_mesh, geom_name=object_id)
    return {
        "object_id": object_id,
        "status": status,
        "sim_ready": physics.get("sim_ready") if physics else None,
        "failure_code": physics.get("failure_code") if physics else None,
        "pose_source": pose.source,
        "pose_sage": _sage_pose_from_hap(final_transform),
        "release_search": search.to_dict(),
        "voxelization": {
            **voxel_stats,
            "target_voxels": int(len(target_kernel.offsets_xyz)),
        },
        "physics": physics,
        "physics_manifest": str(manifest_path),
        "timing_seconds": {
            "heatmap": heatmap_seconds,
            "voxelization": voxel_seconds,
            "release_search": search_seconds,
        },
    }


def _write_output(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def _manifest_result_path(manifest_path: Path) -> Path:
    manifest = _load_json_object(manifest_path)
    result_value = manifest.get("result_json")
    if not isinstance(result_value, str) or not result_value:
        raise ValueError(f"Release manifest has no result_json: {manifest_path}")
    result_path = Path(result_value)
    return result_path if result_path.is_absolute() else manifest_path.parent / result_path


def finalize_tool_output_with_physics(
    output_path: Path,
    *,
    backend_name: str = "hap_sim",
) -> Dict[str, Any]:
    """Merge simulator-written settle results into an existing HAP tool output."""
    payload = _load_json_object(output_path)
    if payload.get("schema") != RESULT_SCHEMA:
        raise ValueError(f"Unsupported HAP tool result schema: {payload.get('schema')!r}")

    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("HAP tool output requires a results list")

    for item in results:
        if not isinstance(item, dict) or item.get("status") != "release_ready":
            continue
        manifest_value = item.get("physics_manifest")
        if not isinstance(manifest_value, str) or not manifest_value:
            item.update(
                status="physics_failed",
                sim_ready=False,
                failure_code="missing_physics_manifest",
            )
            continue

        manifest_path = Path(manifest_value)
        try:
            physics_path = _manifest_result_path(manifest_path)
            physics = _load_json_object(physics_path)
        except (OSError, ValueError) as exc:
            item.update(
                status="physics_failed",
                sim_ready=False,
                failure_code="missing_hap_sim_result",
                error=str(exc),
            )
            continue

        physics.setdefault("physics_backend", backend_name)
        item["physics"] = physics
        item["sim_ready"] = physics.get("sim_ready") is True
        item["failure_code"] = physics.get("failure_code")
        if physics.get("error") and not item["failure_code"]:
            item["failure_code"] = "hap_sim_error"

        final_transform = physics.get("final_transform_original_to_world")
        if final_transform is not None:
            transform = np.asarray(final_transform, dtype=np.float64)
            if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
                item.update(
                    status="physics_failed",
                    sim_ready=False,
                    failure_code="invalid_hap_sim_transform",
                )
                continue
            item["pose_sage"] = _sage_pose_from_hap(transform)

        item["status"] = "simulator_ready" if item["sim_ready"] else "physics_failed"

    counts = Counter(str(item.get("status", "unknown")) for item in results if isinstance(item, Mapping))
    payload["physics_backend"] = {
        "name": backend_name,
        "target_simulator": "isaac",
        "execution": "shared_hap_sim_runtime",
        "operation": "drop_and_settle",
    }
    payload["summary"] = {
        "processed": len(results),
        "status_counts": dict(counts),
        "successful": sum(
            isinstance(item, Mapping) and item.get("status") == "simulator_ready"
            for item in results
        ),
    }
    _write_output(output_path, payload)
    return payload


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    request_path = Path(args.request_json)
    request = _load_json_object(request_path)
    if request.get("schema") != REQUEST_SCHEMA:
        raise ValueError(f"Unsupported HAP tool request schema: {request.get('schema')!r}")
    targets = request.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("HAP tool request requires at least one target")

    output_path = Path(args.output_json)
    work_dir = output_path.parent / f".{output_path.stem}_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    scene.add_geometry(
        _basis_change_mesh(_load_mesh(str(request.get("scene_mesh_path", "")), "scene")),
        geom_name="sage_scene",
    )
    bounds_bottom, bounds_top = _sage_room_bounds(request.get("room", {}))
    renderer = OrthoRenderer(image_size=1024)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_config = _load_heatmap_model(Path(args.checkpoint), device)
    backend = create_physics_backend(
        args.physics_backend,
        PhysicsBackendConfig(
            timeout_seconds=args.physics_timeout,
            isaac_python=Path(args.isaac_python) if args.isaac_python else None,
            isaac_worker_script=Path(__file__).with_name("run_isaac_settle.py"),
            shared_root=Path(args.physics_shared_root) if args.physics_shared_root else None,
            queue_root=Path(args.physics_queue_root) if args.physics_queue_root else None,
            poll_seconds=args.physics_poll_seconds,
            max_retries=args.physics_max_retries,
        ),
    )
    results = []
    for target in targets:
        object_id = str(target.get("object_id", "unknown")) if isinstance(target, Mapping) else "unknown"
        try:
            result = _process_target(
                target=target,
                scene=scene,
                bounds_bottom=bounds_bottom,
                bounds_top=bounds_top,
                model=model,
                device=device,
                renderer=renderer,
                backend=backend,
                args=args,
                work_dir=work_dir,
            )
        except SampleFailure as exc:
            result = {
                "object_id": object_id,
                "status": "failed",
                "sim_ready": False,
                "failure_code": exc.code,
                "error": str(exc),
            }
        results.append(result)

    counts = Counter(result["status"] for result in results)
    _write_output(
        output_path,
        {
            "schema": RESULT_SCHEMA,
            "request_id": request.get("request_id"),
            "coordinate_frame": "sage_z_up_meters",
            "heatmap_model": model_config,
            "physics_backend": dict(describe_backend(backend)),
            "summary": {
                "processed": len(results),
                "status_counts": dict(counts),
                "successful": sum(result["status"] in {"release_ready", "simulator_ready"} for result in results),
            },
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
