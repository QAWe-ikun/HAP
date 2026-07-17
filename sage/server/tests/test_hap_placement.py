"""Unit tests for the SAGE side of the HAP placement boundary."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from models import Dimensions, Euler, Object, Point3D
from objects.hap_placement import SAGE_TO_HAP, _apply_results, _command, _pose_proposal


def _object(object_id: str = "chair_1") -> Object:
    return Object(
        id=object_id,
        room_id="room_1",
        type="chair",
        description="A wooden dining chair",
        position=Point3D(0.0, 0.0, 0.0),
        rotation=Euler(0.0, 0.0, 90.0),
        dimensions=Dimensions(width=0.5, length=0.6, height=0.9),
        source="generation",
        source_id="chair_asset",
        place_id="floor",
    )


class HAPPlacementContractTest(unittest.TestCase):
    def test_pose_proposal_preserves_agent_rotation_and_asset_size(self):
        proposal = _pose_proposal(_object())

        self.assertEqual(proposal["source"], "sage_agent")
        self.assertEqual(proposal["target_size_xyz"], [0.5, 0.9, 0.6])
        quaternion = np.asarray(proposal["rotation_xyzw"])
        self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1.0)

        # A positive SAGE Z rotation becomes a positive HAP Y rotation under
        # the proper Z-up to Y-up basis change.
        self.assertTrue(np.allclose(quaternion, [0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)]))
        self.assertAlmostEqual(float(np.linalg.det(SAGE_TO_HAP[:3, :3])), 1.0)

    def test_apply_results_only_returns_successful_hap_objects(self):
        first = _object("chair_1")
        second = _object("chair_2")
        result = {
            "results": [
                {
                    "object_id": "chair_1",
                    "status": "simulator_ready",
                    "sim_ready": True,
                    "pose_sage": {
                        "position_xyz": [1.0, 2.0, 0.0],
                        "rotation_euler_degrees_xyz": [0.0, 0.0, 45.0],
                    },
                },
                {
                    "object_id": "chair_2",
                    "status": "physics_failed",
                    "failure_code": "unstable",
                },
            ]
        }

        placed, records = _apply_results([first, second], result)

        self.assertEqual([obj.id for obj in placed], ["chair_1"])
        self.assertEqual(placed[0].position, Point3D(1.0, 2.0, 0.0))
        self.assertEqual(placed[0].rotation, Euler(0.0, 0.0, 45.0))
        self.assertTrue(records[0]["success"])
        self.assertFalse(records[1]["success"])
        self.assertEqual(records[1]["failure_code"], "unstable")

    def test_hap_sim_runs_geometry_without_publishing_a_second_queue(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "best_peak.pth"
            checkpoint.touch()
            with patch.dict(
                os.environ,
                {
                    "HAP_PROJECT_ROOT": str(root),
                    "HAP_CHECKPOINT": str(checkpoint),
                    "HAP_PYTHON": "hap-python",
                    "HAP_PHYSICS_BACKEND": "hap_sim",
                    "HAP_PHYSICS_QUEUE_ROOT": "/unused/queue",
                },
            ):
                command = _command(root / "request.json", root / "result.json")

        backend_index = command.index("--physics_backend")
        self.assertEqual(command[backend_index + 1], "none")
        self.assertNotIn("--physics_queue_root", command)


if __name__ == "__main__":
    unittest.main()
