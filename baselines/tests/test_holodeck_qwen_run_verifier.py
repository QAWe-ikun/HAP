from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "baselines" / "scripts" / "verify_holodeck_qwen_run.py"


def load_module():
    spec = importlib.util.spec_from_file_location("verify_holodeck_qwen_run", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


class QwenRunVerifierTest(unittest.TestCase):
    def arguments(self, output_dir: Path, marker: Path) -> list[str]:
        return [
            "verify_holodeck_qwen_run.py",
            "--output-dir",
            str(output_dir),
            "--marker",
            str(marker),
            "--model",
            "qwen3.7-max",
            "--base-url",
            "https://workspace.example/compatible-mode/v1",
            "--enable-thinking",
            "false",
            "--temperature",
            "0.7",
            "--top-p",
            "1.0",
        ]

    def test_accepts_new_native_scene_and_writes_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            marker = output_dir / ".marker"
            marker.touch()
            os.utime(marker, ns=(1, 1))

            scene_path = output_dir / "scene" / "living_room.json"
            scene_path.parent.mkdir()
            scene_path.write_text(
                json.dumps(
                    {
                        "objects": [
                            {
                                "assetId": "asset",
                                "position": {"x": 1, "y": 0, "z": 2},
                                "rotation": {"x": 0, "y": 90, "z": 0},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            scene_path.with_suffix(".png").write_bytes(b"png")

            with patch.object(sys, "argv", self.arguments(output_dir, marker)):
                MODULE.main()

            metadata = json.loads(
                scene_path.with_suffix(".run.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["model"], "qwen3.7-max")
            self.assertEqual(metadata["layout_solver"], "released DFS")
            self.assertEqual(metadata["scene_json"], str(scene_path))

    def test_rejects_false_success_without_new_scene(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            marker = output_dir / ".marker"
            marker.touch()

            with patch.object(sys, "argv", self.arguments(output_dir, marker)):
                with self.assertRaisesRegex(RuntimeError, "without creating"):
                    MODULE.main()


if __name__ == "__main__":
    unittest.main()
