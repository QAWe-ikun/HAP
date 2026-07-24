"""Evaluate a HAP placement heatmap checkpoint on Where2Place.

Where2Place lacks a target-object crop, depth, camera calibration, and 3D
geometry. This adapter therefore evaluates only HAP's semantic heatmap in a
clearly labelled zero-shot track. It feeds zero object tokens through the model
and writes four heatmap-cell centres in the answer format consumed by the
released Where2Place evaluator. Metric calculation remains entirely upstream.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHOD_VARIANT = "HAP-semantic-only-zero-shot"
NUM_OUTPUT_POINTS = 4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device", default="auto", help="Torch device; auto prefers CUDA."
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Evaluate the first N questions; zero means all.",
    )
    parser.add_argument(
        "--siglip-model", default=None,
        help="Optional local path/model id overriding checkpoint configuration.",
    )
    parser.add_argument(
        "--dino-model", default=None,
        help="Optional DINOv2 path/model id for a DINOv2 room encoder.",
    )
    parser.add_argument(
        "--save-heatmaps", action="store_true",
        help="Save each raw sigmoid heatmap as a float32 .npy file.",
    )
    parser.add_argument(
        "--fail-fast", action="store_true",
        help="Stop on the first bad sample instead of recording a zero score.",
    )
    return parser


def semantic_instruction(text: str) -> str:
    """Remove only the benchmark's answer-format suffix."""
    index = text.lower().find("your answer should")
    if index >= 0:
        text = text[:index]
    return text.strip().rstrip(". ") + "."


def load_questions(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = {"question_id", "image", "text"} - record.keys()
            if missing:
                raise ValueError(
                    f"{path}:{line_number} missing fields: {sorted(missing)}"
                )
            questions.append(record)
            if limit and len(questions) >= limit:
                break
    if not questions:
        raise ValueError(f"No questions found in {path}")
    if limit and len(questions) < limit:
        raise ValueError(
            f"Requested --limit {limit}, but found only {len(questions)} questions"
        )
    return questions


def topk_normalized_points(
    heatmap: np.ndarray, k: int
) -> list[tuple[float, float]]:
    """Return top-K cell centres as normalized (x, y) coordinates."""
    array = np.asarray(heatmap)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"Expected a non-empty 2D heatmap, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("Heatmap contains NaN or infinity")
    if k < 1 or k > array.size:
        raise ValueError(f"K must be in [1, {array.size}], got {k}")

    flat_indices = np.argsort(-array.reshape(-1), kind="stable")[:k]
    rows, cols = np.unravel_index(flat_indices, array.shape)
    height, width = array.shape
    return [
        ((float(col) + 0.5) / width, (float(row) + 0.5) / height)
        for row, col in zip(rows, cols)
    ]


def format_points(points: Iterable[tuple[float, float]]) -> str:
    return "[" + ", ".join(f"({x:.6f}, {y:.6f})" for x, y in points) + "]"


def load_hap_model(
    checkpoint_path: Path,
    device_name: str,
    siglip_model: str | None = None,
    dino_model: str | None = None,
):
    """Load HAP lazily so unit tests and --help need no model dependencies."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import torch
    from hap.utils.placement_heatmap import (
        PlacementHeatmap,
        load_trainable_heatmap_state_dict,
    )

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" not in checkpoint:
        raise KeyError(f"Checkpoint has no model_state_dict: {checkpoint_path}")
    config = dict(checkpoint.get("args", {}))
    image_size = int(config.get("image_size", 384))
    model = PlacementHeatmap(
        siglip_model=siglip_model or config.get("siglip_model"),
        heatmap_res=int(config.get("heatmap_res", 256)),
        room_encoder=config.get("room_encoder", "siglip"),
        dino_model=dino_model or config.get("dino_model"),
        hidden_dim=int(config.get("hidden_dim", 256)),
        room_image_size=config.get("room_image_size"),
        object_image_size=config.get("object_image_size", image_size),
        decoder_layers=int(config.get("decoder_layers", 3)),
        num_heads=int(config.get("num_heads", 8)),
        mlp_ratio=float(config.get("mlp_ratio", 4.0)),
        decoder_dropout=float(config.get("decoder_dropout", 0.0)),
    ).to(device)
    missing, unexpected = load_trainable_heatmap_state_dict(
        model, checkpoint["model_state_dict"]
    )
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        )
    model.eval()
    config["checkpoint_epoch"] = checkpoint.get("epoch")
    config["best_peak_acc"] = checkpoint.get("best_peak_acc")
    return model, device, config


def predict_heatmap(model, device, room_image: Image.Image, instruction: str) -> np.ndarray:
    import torch

    room_tensor = model.preprocess_room_image(room_image).unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction = model.forward_tensor(
            room_image=room_tensor,
            object_desc=instruction,
            object_image=None,
        )[0]
    heatmap = prediction.detach().float().cpu().numpy()
    if heatmap.ndim != 2 or not np.all(np.isfinite(heatmap)):
        raise RuntimeError(f"Model returned invalid heatmap shape {heatmap.shape}")
    return heatmap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit < 0:
        raise ValueError("--limit must be non-negative")

    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.data_dir = args.data_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    question_path = args.data_dir / "point_questions.jsonl"
    image_dir = args.data_dir / "images"
    for required in (args.checkpoint, question_path, image_dir):
        if not required.exists():
            raise FileNotFoundError(required)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    heatmap_dir = args.output_dir / "heatmaps"
    if args.save_heatmaps:
        heatmap_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.jsonl"
    official_answers_path = args.output_dir / "answers.jsonl"

    questions = load_questions(question_path, args.limit)
    model, device, _ = load_hap_model(
        args.checkpoint, args.device, args.siglip_model, args.dino_model
    )

    with predictions_path.open("w", encoding="utf-8") as predictions_file, \
            official_answers_path.open("w", encoding="utf-8") as answers_file:
        for sample_index, question in enumerate(questions):
            question_id = question["question_id"]
            image_path = image_dir / str(question["image"])
            instruction = semantic_instruction(str(question["text"]))
            record: dict[str, Any] = {
                "question_id": question_id,
                "image": str(question["image"]),
                "category": question.get("category", "unknown"),
                "instruction": question["text"],
                "semantic_instruction": instruction,
                "method_variant": METHOD_VARIANT,
            }
            try:
                room_image = Image.open(image_path).convert("RGB")
                heatmap = predict_heatmap(model, device, room_image, instruction)
                if NUM_OUTPUT_POINTS > heatmap.size:
                    raise ValueError(
                        f"Requested {NUM_OUTPUT_POINTS} points from {heatmap.size} cells"
                    )
                points = topk_normalized_points(heatmap, NUM_OUTPUT_POINTS)
                record.update(
                    {
                        "status": "ok",
                        "heatmap_shape": list(heatmap.shape),
                        "points": points,
                    }
                )
                if args.save_heatmaps:
                    heatmap_path = heatmap_dir / f"{sample_index:04d}_{question_id}.npy"
                    np.save(heatmap_path, heatmap.astype(np.float32))
                    record["heatmap_path"] = str(heatmap_path)
                official_text = format_points(points)
            except Exception as exc:
                if args.fail_fast:
                    raise
                record.update(
                    {
                        "status": "runtime_error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "points": [],
                    }
                )
                official_text = "[]"
            predictions_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            predictions_file.flush()
            answers_file.write(
                json.dumps(
                    {
                        "question_id": question_id,
                        "text": official_text,
                        "category": question.get("category", "unknown"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            answers_file.flush()
            print(
                f"[{sample_index + 1}/{len(questions)}] id={question_id} "
                f"status={record['status']}"
            )

    print(f"PREDICTIONS {predictions_path}")
    print(f"OFFICIAL_ANSWERS {official_answers_path}")
    print(
        "Run robopoint/eval/summarize_vqa.py on OFFICIAL_ANSWERS to obtain "
        "the benchmark Accuracy."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
