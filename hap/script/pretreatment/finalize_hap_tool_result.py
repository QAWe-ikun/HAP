"""Merge HAP-Sim settle results into an existing HAP tool result JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from script.pretreatment.run_hap_tool import finalize_tool_output_with_physics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize HAP tool results after HAP-Sim execution")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--backend_name", default="hap_sim")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = finalize_tool_output_with_physics(
        Path(args.output_json),
        backend_name=args.backend_name,
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
