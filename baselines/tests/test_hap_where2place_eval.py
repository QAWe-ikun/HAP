from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "adapters" / "eval_hap_where2place.py"
)
SPEC = importlib.util.spec_from_file_location("eval_hap_where2place", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_semantic_instruction_removes_only_format_suffix() -> None:
    text = (
        "Locate several spots between the mugs. Your answer should be formatted "
        "as a list of tuples."
    )
    assert MODULE.semantic_instruction(text) == "Locate several spots between the mugs."


def test_topk_points_are_deterministic_cell_centres() -> None:
    heatmap = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)
    assert MODULE.topk_normalized_points(heatmap, 3) == [
        (0.75, 0.25),
        (0.25, 0.75),
        (0.75, 0.75),
    ]

