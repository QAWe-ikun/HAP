"""Target-simulator physics backend contract for HAP-Place.

The learned prior and geometric release search are simulator independent.  A
backend receives the resulting release manifest, performs drop-and-settle in
the target downstream simulator, and returns a normalized result dictionary.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol, runtime_checkable

from utils.physics_queue import (
    build_job,
    load_json,
    publish_job,
    relative_to_shared_root,
    resolve_shared_path,
)


class PhysicsBackendError(RuntimeError):
    """A backend failure with a stable machine-readable failure code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PhysicsBackendConfig:
    timeout_seconds: float
    isaac_python: Optional[Path] = None
    isaac_worker_script: Optional[Path] = None
    shared_root: Optional[Path] = None
    queue_root: Optional[Path] = None
    poll_seconds: float = 1.0
    max_retries: int = 2


@runtime_checkable
class PhysicsBackend(Protocol):
    """Execute one release directly in a target downstream simulator."""

    @property
    def name(self) -> str:
        ...

    def simulate_release(self, manifest_path: Path) -> Dict[str, Any]:
        ...


class NoPhysicsBackend:
    """Geometry-only mode used before a target simulator is requested."""

    name = "none"

    def simulate_release(self, manifest_path: Path) -> Dict[str, Any]:
        raise PhysicsBackendError(
            "physics_not_requested",
            "The geometry-only backend cannot execute a release",
        )


class IsaacSimBackend:
    """Run drop-and-settle in the target Isaac Sim installation."""

    name = "isaac"

    def __init__(self, config: PhysicsBackendConfig):
        if config.isaac_python is None:
            raise PhysicsBackendError(
                "missing_isaac_python",
                "Isaac Sim Python is required for the Isaac backend",
            )
        if config.isaac_worker_script is None:
            raise PhysicsBackendError(
                "missing_isaac_worker",
                "The Isaac settle worker script is required",
            )
        self.python = config.isaac_python
        self.worker_script = config.isaac_worker_script
        self.timeout_seconds = float(config.timeout_seconds)

    def simulate_release(self, manifest_path: Path) -> Dict[str, Any]:
        if not self.python.exists():
            raise PhysicsBackendError(
                "missing_isaac_python",
                f"Isaac Sim Python does not exist: {self.python}",
            )
        command = [str(self.python), str(self.worker_script), "--manifest", str(manifest_path)]
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise PhysicsBackendError(
                "physics_timeout",
                f"Isaac Sim exceeded the {self.timeout_seconds:.1f}s worker timeout",
            ) from exc
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "")[-4000:]
            raise PhysicsBackendError(
                "physics_backend_error",
                f"Isaac Sim exited with {completed.returncode}: {tail}",
            )
        return _load_backend_result(manifest_path)


class IsaacQueueBackend:
    """Submit to a persistent target Isaac Sim process and await its result."""

    name = "isaac_queue"

    def __init__(self, config: PhysicsBackendConfig):
        if config.shared_root is None or config.queue_root is None:
            raise PhysicsBackendError(
                "missing_physics_queue",
                "Isaac queue backend requires shared_root and queue_root",
            )
        if config.poll_seconds <= 0 or config.max_retries < 0:
            raise PhysicsBackendError(
                "invalid_physics_queue",
                "Queue poll interval must be positive and retries non-negative",
            )
        self.shared_root = config.shared_root.resolve()
        self.queue_root = config.queue_root.resolve()
        self.poll_seconds = float(config.poll_seconds)
        self.timeout_seconds = float(config.timeout_seconds)
        self.max_retries = int(config.max_retries)
        relative_to_shared_root(self.queue_root, self.shared_root)

    def _job_path(self, job_id: str) -> tuple[str, Optional[Path]]:
        name = f"{job_id}.json"
        for state in ("done", "failed", "pending"):
            path = self.queue_root / state / name
            if path.exists():
                return state, path
        running_root = self.queue_root / "running"
        if running_root.exists():
            for worker_dir in running_root.iterdir():
                path = worker_dir / name
                if path.exists():
                    return "running", path
        return "missing", None

    def simulate_release(self, manifest_path: Path) -> Dict[str, Any]:
        manifest_path = manifest_path.resolve()
        manifest = load_json(manifest_path)
        manifest_relpath = relative_to_shared_root(manifest_path, self.shared_root)
        geometry_path = Path(str(manifest["geometry_npz"]))
        if not geometry_path.is_absolute():
            geometry_path = manifest_path.parent / geometry_path
        relative_to_shared_root(geometry_path, self.shared_root)

        sample_id = str(manifest.get("sample_id") or manifest_path.parent.name)
        job_identity = f"{sample_id}:{manifest_relpath}"
        job = build_job(
            sample_id=job_identity,
            manifest_relpath=manifest_relpath,
            max_retries=self.max_retries,
            metadata={"physics_backend": "isaac", "sample_id": sample_id},
        )
        publish_job(self.queue_root, job, refresh_terminal=True)
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            state, job_path = self._job_path(str(job["job_id"]))
            if state == "done" and job_path is not None:
                completed = load_json(job_path)
                result_relpath = completed.get("result_relpath")
                if not isinstance(result_relpath, str):
                    raise PhysicsBackendError(
                        "missing_physics_result",
                        f"Completed queue job has no result path: {job_path}",
                    )
                result_path = resolve_shared_path(result_relpath, self.shared_root)
                result = load_json(result_path)
                result.setdefault("physics_backend", "isaac")
                result["queue_job_id"] = job["job_id"]
                return result
            if state == "failed" and job_path is not None:
                failed = load_json(job_path)
                raise PhysicsBackendError(
                    "physics_backend_error",
                    str(failed.get("last_error") or "Isaac queue job failed"),
                )
            time.sleep(self.poll_seconds)
        raise PhysicsBackendError(
            "physics_timeout",
            f"Isaac queue job {job['job_id']} exceeded {self.timeout_seconds:.1f}s",
        )


def _load_backend_result(manifest_path: Path) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result_value = manifest.get("result_json")
    if not isinstance(result_value, str) or not result_value:
        raise PhysicsBackendError(
            "missing_physics_result",
            f"Release manifest has no result_json: {manifest_path}",
        )
    result_path = Path(result_value)
    if not result_path.is_absolute():
        result_path = manifest_path.parent / result_path
    if not result_path.exists():
        raise PhysicsBackendError(
            "missing_physics_result",
            f"Target simulator did not create {result_path}",
        )
    with open(result_path, "r", encoding="utf-8") as handle:
        result = json.load(handle)
    if not isinstance(result, dict):
        raise PhysicsBackendError(
            "invalid_physics_result",
            f"Target simulator result must be a JSON object: {result_path}",
        )
    result.setdefault("physics_backend", manifest.get("physics_backend", "unknown"))
    return result


def _load_external_backend(spec: str, config: PhysicsBackendConfig) -> PhysicsBackend:
    module_name, separator, factory_name = spec.partition(":")
    if not separator or not module_name or not factory_name:
        raise PhysicsBackendError(
            "invalid_physics_backend",
            "External backends must use the form 'python.module:factory'",
        )
    try:
        factory = getattr(importlib.import_module(module_name), factory_name)
        backend = factory(config)
    except (ImportError, AttributeError, TypeError) as exc:
        raise PhysicsBackendError(
            "invalid_physics_backend",
            f"Could not load physics backend {spec!r}: {exc}",
        ) from exc
    if not isinstance(backend, PhysicsBackend):
        raise PhysicsBackendError(
            "invalid_physics_backend",
            f"Backend factory {spec!r} did not return a PhysicsBackend",
        )
    return backend


def create_physics_backend(
    spec: str,
    config: PhysicsBackendConfig,
) -> PhysicsBackend:
    """Create a built-in or downstream-provided target simulator backend."""
    normalized = spec.strip().lower()
    if normalized == "none":
        return NoPhysicsBackend()
    if normalized == "isaac":
        return IsaacSimBackend(config)
    if normalized == "isaac_queue":
        return IsaacQueueBackend(config)
    return _load_external_backend(spec, config)


def describe_backend(backend: PhysicsBackend) -> Mapping[str, Any]:
    target_simulator = "isaac" if backend.name == "isaac_queue" else backend.name
    return {
        "name": backend.name,
        "target_simulator": target_simulator,
        "execution": "target_simulator_native",
        "operation": "drop_and_settle",
    }
