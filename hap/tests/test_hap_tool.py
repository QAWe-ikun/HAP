"""Contract tests for the SAGE-to-HAP tool boundary."""

from __future__ import annotations

import json

import numpy as np

from script.pretreatment.run_hap_tool import (
    HAP_TO_SAGE,
    SAGE_TO_HAP,
    finalize_tool_output_with_physics,
    _placement_query,
    _sage_pose_from_hap,
    _sage_room_bounds,
)
from utils.hap_place import PlacementPoseProposal, parse_pose_proposal


def test_sage_to_hap_is_a_proper_rigid_basis_change():
    assert np.allclose(HAP_TO_SAGE @ SAGE_TO_HAP, np.eye(4))
    assert np.isclose(np.linalg.det(SAGE_TO_HAP[:3, :3]), 1.0)
    point_sage = np.array([1.0, 2.0, 3.0, 1.0])
    assert np.allclose(SAGE_TO_HAP @ point_sage, [1.0, 3.0, -2.0, 1.0])


def test_sage_room_bounds_become_hap_y_up_bounds():
    bottom, top = _sage_room_bounds(
        {
            "origin_xyz": [1.0, 2.0, 0.5],
            "dimensions_xyz": [4.0, 6.0, 3.0],
        }
    )
    bottom = np.asarray(bottom)
    top = np.asarray(top)

    assert np.allclose(bottom[:, 1], 0.5)
    assert np.allclose(top[:, 1], 3.5)
    assert np.isclose(np.ptp(bottom[:, 0]), 4.0)
    assert np.isclose(np.ptp(bottom[:, 2]), 6.0)


def test_hap_pose_is_returned_in_sage_coordinates():
    transform_hap = np.eye(4)
    transform_hap[:3, 3] = [1.0, 3.0, -2.0]

    pose = _sage_pose_from_hap(transform_hap)

    assert np.allclose(pose["position_xyz"], [1.0, 2.0, 3.0])
    assert np.allclose(pose["rotation_euler_degrees_xyz"], [0.0, 0.0, 0.0])
    assert np.allclose(pose["scale_xyz"], [1.0, 1.0, 1.0])


def test_agent_pose_proposal_uses_generic_contract():
    proposal = parse_pose_proposal(
        {
            "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "target_size_xyz": [0.8, 1.2, 0.6],
        },
        source="sage_agent",
    )

    assert isinstance(proposal, PlacementPoseProposal)
    assert proposal.source == "sage_agent"
    assert proposal.target_size_xyz == (0.8, 1.2, 0.6)


def test_placement_query_keeps_semantics_request_and_support():
    query = _placement_query(
        {
            "description": "A small reading lamp",
            "placement_request": "Place it on the side table",
            "support_id": "side_table_1",
        }
    )

    assert "A small reading lamp" in query
    assert "Place it on the side table" in query
    assert "side_table_1" in query


def test_finalize_tool_output_merges_hap_sim_pose(tmp_path):
    work_dir = tmp_path / "target"
    work_dir.mkdir()
    physics_path = work_dir / "physics_result.json"
    transform_hap = np.eye(4)
    transform_hap[:3, 3] = [1.0, 3.0, -2.0]
    physics_path.write_text(
        json.dumps(
            {
                "sim_ready": True,
                "failure_code": None,
                "final_transform_original_to_world": transform_hap.tolist(),
            }
        ),
        encoding="utf-8",
    )
    manifest_path = work_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"result_json": physics_path.name}),
        encoding="utf-8",
    )
    output_path = tmp_path / "result.json"
    output_path.write_text(
        json.dumps(
            {
                "schema": "hap_place_tool_result_v1",
                "results": [
                    {
                        "object_id": "chair_1",
                        "status": "release_ready",
                        "physics_manifest": str(manifest_path),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = finalize_tool_output_with_physics(output_path)

    item = payload["results"][0]
    assert item["status"] == "simulator_ready"
    assert item["sim_ready"] is True
    assert np.allclose(item["pose_sage"]["position_xyz"], [1.0, 2.0, 3.0])
    assert payload["physics_backend"]["name"] == "hap_sim"
    assert payload["summary"]["successful"] == 1
