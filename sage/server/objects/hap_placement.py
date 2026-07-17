"""SAGE adapter for HAP-Place agent-tool requests.

SAGE owns semantic planning and asset generation. HAP owns floor/on-surface
translation, geometric release search, and target-simulator drop-and-settle.
There is intentionally no DFS fallback in this adapter.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import trimesh

from constants import RESULTS_DIR
from models import Euler, FloorPlan, Object, Point3D, Room
from tex_utils import export_single_room_layout_to_mesh_dict_list


REQUEST_SCHEMA = "hap_place_tool_request_v1"
RESULT_SCHEMA = "hap_place_tool_result_v1"
SAGE_TO_HAP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


class HAPPlacementError(RuntimeError):
    pass


def _require_path(name: str, value: str | None) -> Path:
    if not value:
        raise HAPPlacementError(f"{name} is not configured")
    path = Path(value).expanduser()
    if not path.exists():
        raise HAPPlacementError(f"{name} does not exist: {path}")
    return path


def _mesh_path(layout_id: str, obj: Object) -> Path:
    return Path(RESULTS_DIR) / layout_id / obj.source / f"{obj.source_id}.ply"


def _export_scene_mesh(layout: FloorPlan, room: Room, path: Path) -> None:
    mesh_info = export_single_room_layout_to_mesh_dict_list(layout, room.id)
    meshes = [
        value["mesh"]
        for value in mesh_info.values()
        if isinstance(value, Mapping) and isinstance(value.get("mesh"), trimesh.Trimesh)
    ]
    if not meshes:
        raise HAPPlacementError(f"Room {room.id} exported no triangle geometry")
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.util.concatenate(meshes).export(path)


def _pose_proposal(obj: Object) -> Dict[str, Any]:
    """Serialize the SAGE Agent's orientation and generated-asset dimensions."""
    sage_rotation = trimesh.transformations.euler_matrix(
        np.radians(obj.rotation.x),
        np.radians(obj.rotation.y),
        np.radians(obj.rotation.z),
        axes="sxyz",
    )
    hap_rotation = SAGE_TO_HAP @ sage_rotation @ np.linalg.inv(SAGE_TO_HAP)
    quat = trimesh.transformations.quaternion_from_matrix(hap_rotation)
    return {
        "rotation_xyzw": [float(quat[1]), float(quat[2]), float(quat[3]), float(quat[0])],
        "target_size_xyz": [
            float(obj.dimensions.width),
            float(obj.dimensions.height),
            float(obj.dimensions.length),
        ],
        "source": "sage_agent",
    }


def _build_request(
    layout: FloorPlan,
    room: Room,
    targets: Sequence[Object],
    work_dir: Path,
) -> Path:
    scene_layout = copy.deepcopy(layout)
    scene_room = next(candidate for candidate in scene_layout.rooms if candidate.id == room.id)
    target_ids = {obj.id for obj in targets}
    scene_room.objects = [obj for obj in scene_room.objects if obj.id not in target_ids]
    scene_mesh_path = work_dir / "scene_without_targets.ply"
    _export_scene_mesh(scene_layout, scene_room, scene_mesh_path)

    request = {
        "schema": REQUEST_SCHEMA,
        "request_id": f"hap_{uuid.uuid4().hex}",
        "layout_id": layout.id,
        "room": {
            "room_id": room.id,
            "room_type": room.room_type,
            "origin_xyz": [room.position.x, room.position.y, room.position.z],
            "dimensions_xyz": [room.dimensions.width, room.dimensions.length, room.ceiling_height],
        },
        "scene_mesh_path": str(scene_mesh_path),
        "targets": [
            {
                "object_id": obj.id,
                "mesh_path": str(_mesh_path(layout.id, obj)),
                "description": obj.description,
                "placement_request": obj.place_guidance or obj.description,
                "support_id": None if obj.place_id == "floor" else obj.place_id,
                "mass": float(getattr(obj, "mass", 1.0)),
                "pose_source": "sage_agent",
                "pose_proposal": _pose_proposal(obj),
            }
            for obj in targets
        ],
    }
    request_path = work_dir / "request.json"
    request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    return request_path


def _command(request_path: Path, output_path: Path) -> List[str]:
    project_root = _require_path(
        "HAP_PROJECT_ROOT",
        os.environ.get("HAP_PROJECT_ROOT", "/mnt/e/project/HAP/hap"),
    )
    checkpoint = _require_path("HAP_CHECKPOINT", os.environ.get("HAP_CHECKPOINT"))
    python = os.environ.get("HAP_PYTHON", sys.executable)
    requested_backend = os.environ.get("HAP_PHYSICS_BACKEND", "hap_sim").strip().lower()
    tool_backend = "none" if requested_backend == "hap_sim" else requested_backend
    command = [
        python,
        str(project_root / "script" / "pretreatment" / "run_hap_tool.py"),
        "--request_json",
        str(request_path),
        "--output_json",
        str(output_path),
        "--checkpoint",
        str(checkpoint),
        "--physics_backend",
        tool_backend,
    ]
    if requested_backend != "hap_sim":
        optional = {
            "--physics_shared_root": os.environ.get("HAP_PHYSICS_SHARED_ROOT"),
            "--physics_queue_root": os.environ.get("HAP_PHYSICS_QUEUE_ROOT"),
            "--isaac_python": os.environ.get("HAP_ISAAC_PYTHON"),
        }
        for flag, value in optional.items():
            if value:
                command.extend([flag, value])
    return command


def _load_result(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise HAPPlacementError(f"HAP did not create its result: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != RESULT_SCHEMA:
        raise HAPPlacementError(f"Unsupported HAP result schema: {value.get('schema')!r}")
    return value


def _finalize_hap_sim_result(output_path: Path, result: Mapping[str, Any]) -> Dict[str, Any]:
    from isaacsim.isaac_mcp.server import hap_sim_settle_release

    for item in result.get("results", []):
        if not isinstance(item, Mapping) or item.get("status") != "release_ready":
            continue
        manifest_path = item.get("physics_manifest")
        if not isinstance(manifest_path, str) or not manifest_path:
            raise HAPPlacementError(
                f"HAP returned no physics manifest for {item.get('object_id', 'unknown')}"
            )
        response = hap_sim_settle_release(manifest_path)
        if not isinstance(response, Mapping) or not isinstance(response.get("physics"), Mapping):
            raise HAPPlacementError(
                f"HAP-Sim returned an invalid response for {item.get('object_id', 'unknown')}"
            )

    project_root = _require_path(
        "HAP_PROJECT_ROOT",
        os.environ.get("HAP_PROJECT_ROOT", "/mnt/e/project/HAP/hap"),
    )
    python = os.environ.get("HAP_PYTHON", sys.executable)
    command = [
        python,
        str(project_root / "script" / "pretreatment" / "finalize_hap_tool_result.py"),
        "--output_json",
        str(output_path),
        "--backend_name",
        "hap_sim",
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=float(os.environ.get("HAP_SIM_FINALIZE_TIMEOUT", "120")),
    )
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "")[-8000:]
        raise HAPPlacementError(
            f"HAP-Sim result finalization exited with {completed.returncode}: {tail}"
        )
    return _load_result(output_path)


def _apply_results(
    targets: Sequence[Object],
    result: Mapping[str, Any],
) -> Tuple[List[Object], List[Dict[str, Any]]]:
    by_id = {str(item.get("object_id")): item for item in result.get("results", [])}
    placed: List[Object] = []
    records: List[Dict[str, Any]] = []
    for source in targets:
        item = by_id.get(source.id)
        if not item or item.get("status") not in {"release_ready", "simulator_ready"}:
            records.append(
                {
                    "object_id": source.id,
                    "success": False,
                    "failure_code": item.get("failure_code") if item else "missing_hap_result",
                    "error": item.get("error") if item else "HAP returned no object result",
                }
            )
            continue
        pose = item.get("pose_sage", {})
        position = pose.get("position_xyz")
        rotation = pose.get("rotation_euler_degrees_xyz")
        if not isinstance(position, list) or len(position) != 3:
            raise HAPPlacementError(f"Invalid HAP position for {source.id}")
        if not isinstance(rotation, list) or len(rotation) != 3:
            raise HAPPlacementError(f"Invalid HAP rotation for {source.id}")
        obj = copy.deepcopy(source)
        obj.position = Point3D(*(float(value) for value in position))
        obj.rotation = Euler(*(float(value) for value in rotation))
        placed.append(obj)
        records.append(
            {
                "object_id": source.id,
                "success": True,
                "status": item["status"],
                "sim_ready": item.get("sim_ready"),
                "release_search": item.get("release_search"),
                "physics": item.get("physics"),
            }
        )
    return placed, records


def place_objects_with_hap(
    targets: Sequence[Object],
    room: Room,
    layout: FloorPlan,
) -> Tuple[List[Object], Dict[str, Any]]:
    """Place targets through HAP without invoking SAGE's DFS solver."""
    if not targets:
        return [], {"placement_backend": "hap", "placement_results": []}
    work_dir = Path(RESULTS_DIR) / layout.id / "hap" / uuid.uuid4().hex
    work_dir.mkdir(parents=True, exist_ok=True)
    request_path = _build_request(layout, room, targets, work_dir)
    output_path = work_dir / "result.json"
    command = _command(request_path, output_path)
    timeout = float(os.environ.get("HAP_TOOL_TIMEOUT", "1800"))
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "")[-8000:]
        raise HAPPlacementError(f"HAP exited with {completed.returncode}: {tail}")
    result = _load_result(output_path)
    if os.environ.get("HAP_PHYSICS_BACKEND", "hap_sim").strip().lower() == "hap_sim":
        result = _finalize_hap_sim_result(output_path, result)
    placed, placement_results = _apply_results(targets, result)
    return placed, {
        "placement_backend": "hap",
        "request_path": str(request_path),
        "result_path": str(output_path),
        "placement_results": placement_results,
        "summary": result.get("summary"),
        "physics_backend": result.get("physics_backend"),
    }
