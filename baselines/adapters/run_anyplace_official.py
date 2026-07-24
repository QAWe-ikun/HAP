"""Run the released AnyPlace low-level pose evaluator without editing upstream.

The adapter loads an official evaluation config, replaces only filesystem paths
and optional smoke-test limits, stages a copy of the selected evaluation scenes
under the output directory, and then calls the released evaluator unchanged.
Raw AnyPlace ``*_relative_pose_prediction.npy`` outputs are preserved.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT / "baselines" / "upstreams" / "anyplace"
ANYPLACE_SOURCE = UPSTREAM_ROOT / "anyplace"
COMPAT_ROOT = PROJECT_ROOT / "baselines" / "compat"

TASKS = {
    "hanging": {
        "config": "anyplace_eval/hanging/anyplace_diffusion_molmocrop_multitask.yaml",
        "dataset": "task_gpp_hanging/hanging",
    },
    "inserting": {
        "config": "anyplace_eval/inserting/anyplace_diffusion_molmocrop_multitask.yaml",
        "dataset": "task_gpp_inserting/inserting",
    },
    "stacking": {
        "config": "anyplace_eval/stacking/anyplace_diffusion_molmocrop_multitask.yaml",
        "dataset": "task_gpp_stacking/stacking",
    },
    "vial_inserting": {
        "config": "anyplace_eval/vial_inserting/anyplace_diffusion_molmocrop_multitask.yaml",
        "dataset": "task_gpp_vialinsertion/vialinsertion",
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--object-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Stage only the first N sorted scenes; zero runs the complete task.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port-vis", type=int, default=6000)
    parser.add_argument(
        "--external-meshcat", action="store_true",
        help="Connect to an existing meshcat server instead of starting one.",
    )
    return parser


def stage_scenes(source: Path, destination: Path, limit: int) -> list[Path]:
    scenes = sorted(path for path in source.iterdir() if path.is_dir())
    if not scenes:
        raise ValueError(f"No scene directories found in {source}")
    if limit < 0:
        raise ValueError("--limit must be non-negative")
    if limit:
        if limit > len(scenes):
            raise ValueError(f"Requested {limit} scenes, but only {len(scenes)} exist")
        scenes = scenes[:limit]
    destination.mkdir(parents=True, exist_ok=True)
    existing_predictions = list(destination.glob("*/*_relative_pose_prediction.npy"))
    if existing_predictions:
        raise FileExistsError(
            "Output already contains AnyPlace predictions; use a new output directory: "
            f"{existing_predictions[0]}"
        )
    staged: list[Path] = []
    for scene in scenes:
        target = destination / scene.name
        shutil.copytree(scene, target, dirs_exist_ok=True)
        staged.append(target)
    return staged


def metadata_payload(args: argparse.Namespace, **updates: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "method": "AnyPlace",
        "method_variant": "AnyPlace-official-low-level",
        "task": args.task,
        "checkpoint": str(args.checkpoint),
        "eval_root": str(args.eval_root),
        "object_root": str(args.object_root),
        "output_dir": str(args.output_dir),
        "limit": args.limit,
        "seed": args.seed,
        "knn_cuda_fallback": True,
    }
    payload.update(updates)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("eval_root", "object_root", "checkpoint"):
        path = getattr(args, name).expanduser().resolve()
        setattr(args, name, path)
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / "run.json"

    task = TASKS[args.task]
    source_scenes = args.eval_root / task["dataset"]
    staged_root = args.output_dir / "staged_eval"
    staged_scenes = stage_scenes(source_scenes, staged_root, args.limit)

    for path in (COMPAT_ROOT, UPSTREAM_ROOT):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    from anyplace.eval import evaluate_official
    from anyplace.utils import config_util

    config_path = ANYPLACE_SOURCE / "config" / "full_eval_cfgs" / task["config"]
    config = config_util.load_config(config_path, demo_train_eval="eval")
    config["debug"] = False
    config["debug_data"] = False
    config["port_vis"] = args.port_vis
    config["seed"] = args.seed
    config["local_dataset_dir"] = None
    config["export_viz"] = False
    config["export_viz_dirname"] = "rpdiff_export_viz"
    config["new_meshcat"] = not args.external_meshcat
    config["experiment"]["eval"]["eval_dataset_path"] = str(staged_root)
    config["experiment"]["eval"]["obj_path"] = str(args.object_root)
    config["experiment"]["eval"]["ckpt_path"] = str(args.checkpoint)
    eval_args = config_util.recursive_attr_dict(config)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("AnyPlace official evaluator requires CUDA")
    status = "ok"
    error = None
    try:
        evaluate_official.main(eval_args)
    except Exception as exc:
        status = "runtime_error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        predictions = sorted(staged_root.glob("*/*_relative_pose_prediction.npy"))
        metadata = metadata_payload(
            args,
            status=status,
            error=error,
            config=str(config_path),
            num_staged_scenes=len(staged_scenes),
            num_prediction_files=len(predictions),
            prediction_files=[str(path) for path in predictions],
            torch_version=torch.__version__,
            cuda_device=torch.cuda.get_device_name(0),
        )
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(f"RAW_OUTPUT {staged_root}")
    print(f"RUN_METADATA {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
