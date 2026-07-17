"""Tests for the target-simulator backend boundary."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from utils.physics_backend import (
    IsaacQueueBackend,
    NoPhysicsBackend,
    PhysicsBackendConfig,
    PhysicsBackendError,
    create_physics_backend,
    describe_backend,
)
from utils.physics_queue import claim_next_job, finish_job, load_json, relative_to_shared_root


def test_none_backend_is_geometry_only():
    backend = create_physics_backend("none", PhysicsBackendConfig(timeout_seconds=1.0))

    assert isinstance(backend, NoPhysicsBackend)
    assert describe_backend(backend)["execution"] == "target_simulator_native"
    with pytest.raises(PhysicsBackendError, match="cannot execute"):
        backend.simulate_release(Path("unused.json"))


def test_external_backend_factory_receives_config(tmp_path, monkeypatch):
    module_path = tmp_path / "fake_backend.py"
    module_path.write_text(
        """
class Backend:
    name = "fake"
    def __init__(self, config):
        self.timeout = config.timeout_seconds
    def simulate_release(self, manifest_path):
        return {"sim_ready": True, "timeout": self.timeout}

def create_backend(config):
    return Backend(config)
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    backend = create_physics_backend(
        "fake_backend:create_backend",
        PhysicsBackendConfig(timeout_seconds=12.5),
    )

    assert backend.name == "fake"
    assert backend.simulate_release(Path("manifest.json")) == {
        "sim_ready": True,
        "timeout": 12.5,
    }


def test_invalid_external_backend_spec_is_rejected():
    with pytest.raises(PhysicsBackendError, match="python.module:factory"):
        create_physics_backend("invalid", PhysicsBackendConfig(timeout_seconds=1.0))


def test_isaac_queue_backend_round_trip(tmp_path):
    shared_root = tmp_path / "shared"
    queue_root = shared_root / "queue"
    sample_dir = shared_root / "requests" / "scene_a" / "chair_1"
    sample_dir.mkdir(parents=True)
    (sample_dir / "geometry.npz").write_bytes(b"geometry")
    manifest_path = sample_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "sample_id": "chair_1",
                "geometry_npz": "geometry.npz",
                "result_json": "isaac_result.json",
            }
        ),
        encoding="utf-8",
    )
    backend = create_physics_backend(
        "isaac_queue",
        PhysicsBackendConfig(
            timeout_seconds=2.0,
            shared_root=shared_root,
            queue_root=queue_root,
            poll_seconds=0.01,
        ),
    )
    assert isinstance(backend, IsaacQueueBackend)

    def consume_once():
        deadline = time.monotonic() + 1.0
        claimed = None
        while claimed is None and time.monotonic() < deadline:
            claimed = claim_next_job(queue_root, "test-worker")
            time.sleep(0.005)
        assert claimed is not None
        job = load_json(claimed)
        assert "scene_a/chair_1/manifest.json" in job["sample_id"]
        result_path = sample_dir / "isaac_result.json"
        result_path.write_text(json.dumps({"sim_ready": True}), encoding="utf-8")
        finish_job(
            queue_root,
            claimed,
            succeeded=True,
            result_relpath=relative_to_shared_root(result_path, shared_root),
        )

    worker = threading.Thread(target=consume_once)
    worker.start()
    result = backend.simulate_release(manifest_path)
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert result["sim_ready"] is True
    assert result["physics_backend"] == "isaac"
    assert result["queue_job_id"].startswith("job_")
