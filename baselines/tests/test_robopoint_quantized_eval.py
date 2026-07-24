from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "adapters" / "robopoint_quantized_eval.py"
)
SPEC = importlib.util.spec_from_file_location("robopoint_quantized_eval", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_limited_questions_writes_exact_prefix(tmp_path: Path) -> None:
    questions = tmp_path / "questions.jsonl"
    questions.write_text(
        "\n".join(json.dumps({"question_id": index}) for index in range(3)) + "\n",
        encoding="utf-8",
    )

    with MODULE.limited_questions(questions, 2) as limited:
        assert limited != questions
        records = [json.loads(line) for line in limited.read_text().splitlines()]
        assert [record["question_id"] for record in records] == [0, 1]
        temporary_path = limited

    assert not temporary_path.exists()


def test_run_metadata_labels_quantized_variant() -> None:
    args = argparse.Namespace(
        load_8bit=True,
        load_4bit=False,
        model_path=Path("/models/robopoint"),
        image_folder=Path("/data/images"),
        question_file=Path("/data/questions.jsonl"),
        answer_file=Path("/outputs/answers.jsonl"),
        limit=1,
        temperature=0.0,
        num_beams=1,
    )

    metadata = MODULE.run_metadata(
        args, runtime_seconds=1.25, status="ok", error=None
    )

    assert metadata["method_variant"] == "RoboPoint-8bit"
    assert metadata["quantization"] == "8bit"
    assert metadata["native_upstream_logic"] is True

