"""Run the official RoboPoint Where2Place evaluator with quantized loading.

The upstream evaluator is intentionally left unchanged. This wrapper injects only
the official loader's ``load_8bit`` or ``load_4bit`` option, preserves the raw
answer JSONL, and writes a sidecar describing the non-native quantized variant.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=Path, required=True)
    parser.add_argument("--question-file", type=Path, required=True)
    parser.add_argument("--answer-file", type=Path, required=True)
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N non-empty questions; zero means all.",
    )
    quantization = parser.add_mutually_exclusive_group(required=True)
    quantization.add_argument("--load-8bit", action="store_true")
    quantization.add_argument("--load-4bit", action="store_true")
    return parser


def method_variant(args: argparse.Namespace) -> str:
    return "RoboPoint-8bit" if args.load_8bit else "RoboPoint-4bit"


def run_metadata(
    args: argparse.Namespace,
    *,
    runtime_seconds: float,
    status: str,
    error: str | None = None,
) -> dict[str, object]:
    return {
        "method": "RoboPoint",
        "method_variant": method_variant(args),
        "native_upstream_logic": True,
        "quantization": "8bit" if args.load_8bit else "4bit",
        "model_path": str(args.model_path),
        "image_folder": str(args.image_folder),
        "question_file": str(args.question_file),
        "answer_file": str(args.answer_file),
        "limit": args.limit,
        "temperature": args.temperature,
        "num_beams": args.num_beams,
        "runtime_seconds": runtime_seconds,
        "status": status,
        "error": error,
    }


@contextmanager
def limited_questions(path: Path, limit: int) -> Iterator[Path]:
    if limit <= 0:
        yield path
        return

    if not path.is_file():
        raise FileNotFoundError(f"Question file not found: {path}")

    temporary_path: Path | None = None
    try:
        with path.open("r", encoding="utf-8") as source:
            lines = []
            for line in source:
                if line.strip():
                    lines.append(line)
                if len(lines) == limit:
                    break
        if len(lines) < limit:
            raise ValueError(
                f"Requested --limit {limit}, but {path} contains only {len(lines)} questions"
            )

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".jsonl", delete=False
        ) as temporary:
            temporary.writelines(lines)
            temporary_path = Path(temporary.name)
        yield temporary_path
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit < 0:
        raise ValueError("--limit must be non-negative")
    if args.num_chunks < 1:
        raise ValueError("--num-chunks must be positive")
    if not 0 <= args.chunk_idx < args.num_chunks:
        raise ValueError("--chunk-idx must be in [0, --num-chunks)")

    args.model_path = args.model_path.expanduser().resolve()
    args.image_folder = args.image_folder.expanduser().resolve()
    args.question_file = args.question_file.expanduser().resolve()
    args.answer_file = args.answer_file.expanduser().resolve()
    args.answer_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.answer_file.with_suffix(args.answer_file.suffix + ".run.json")

    # Import only at runtime so --help and unit tests do not require the upstream
    # environment to be installed in the caller's Python environment.
    from robopoint.eval import model_vqa as upstream_eval

    original_loader = upstream_eval.load_pretrained_model

    def quantized_loader(model_path, model_base, model_name, *loader_args, **loader_kwargs):
        loader_kwargs["load_8bit"] = args.load_8bit
        loader_kwargs["load_4bit"] = args.load_4bit
        loaded = original_loader(
            model_path, model_base, model_name, *loader_args, **loader_kwargs
        )
        model = loaded[1]
        original_generate = model.generate

        def deterministic_generate(*generate_args, **generate_kwargs):
            if not generate_kwargs.get("do_sample", False):
                generate_kwargs.pop("temperature", None)
                generate_kwargs.pop("top_p", None)
            return original_generate(*generate_args, **generate_kwargs)

        model.generate = deterministic_generate
        return loaded

    started = time.perf_counter()
    status = "ok"
    error: str | None = None
    try:
        with limited_questions(args.question_file, args.limit) as question_file:
            upstream_args = argparse.Namespace(
                model_path=os.fspath(args.model_path),
                model_base=args.model_base,
                image_folder=os.fspath(args.image_folder),
                question_file=os.fspath(question_file),
                answer_file=os.fspath(args.answer_file),
                conv_mode=args.conv_mode,
                num_chunks=args.num_chunks,
                chunk_idx=args.chunk_idx,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
            )
            upstream_eval.load_pretrained_model = quantized_loader
            upstream_eval.eval_model(upstream_args)
    except Exception as exc:
        status = "runtime_error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        upstream_eval.load_pretrained_model = original_loader
        metadata = run_metadata(
            args,
            runtime_seconds=time.perf_counter() - started,
            status=status,
            error=error,
        )
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(f"RAW_ANSWERS {args.answer_file}")
    print(f"RUN_METADATA {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

