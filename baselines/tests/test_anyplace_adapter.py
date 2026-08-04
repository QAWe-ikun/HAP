from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


KNN_MODULE = load_module(
    "knn_cuda", ROOT / "baselines" / "compat" / "knn_cuda" / "__init__.py"
)
RUNNER = load_module(
    "run_anyplace_official",
    ROOT / "baselines" / "adapters" / "run_anyplace_official.py",
)


def test_runner_exposes_no_model_parameter_overrides() -> None:
    options = {action.dest for action in RUNNER.build_parser()._actions}
    assert "n_refine_iters" not in options
    assert "init_k_val" not in options
    assert "disable_molmo" not in options


def test_knn_fallback_matches_expected_neighbors() -> None:
    reference = torch.tensor([[[0.0], [2.0], [5.0]]])
    query = torch.tensor([[[1.0], [4.5]]])
    distances, indices = KNN_MODULE.KNN(k=2, transpose_mode=True)(reference, query)
    assert indices.tolist() == [[[0, 1], [2, 1]]]
    assert torch.allclose(distances, torch.tensor([[[1.0, 1.0], [0.5, 2.5]]]))


def test_stage_scenes_uses_sorted_prefix_and_copies(tmp_path: Path) -> None:
    source = tmp_path / "source"
    for name in ("scene_b", "scene_a"):
        scene = source / name
        scene.mkdir(parents=True)
        (scene / "pointcloud.ply").write_text(name, encoding="utf-8")
    staged = RUNNER.stage_scenes(source, tmp_path / "output", limit=1)
    assert [path.name for path in staged] == ["scene_a"]
    assert (staged[0] / "pointcloud.ply").read_text(encoding="utf-8") == "scene_a"
