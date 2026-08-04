"""Make one minimal Qwen request through the Holodeck transport adapter."""

from __future__ import annotations

import sys
from pathlib import Path


ADAPTER_DIR = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTER_DIR))

from run_holodeck_qwen import QwenChatAdapter  # noqa: E402


def main() -> None:
    adapter = QwenChatAdapter(max_tokens=8)
    answer = adapter("Reply with exactly OK.")
    if answer.strip().upper().rstrip(".") != "OK":
        raise RuntimeError(f"Unexpected Qwen API check response: {answer!r}")
    print(f"QWEN_API_MODEL_OK={adapter.model}")
    print(f"QWEN_API_RESPONSE={answer.strip()}")


if __name__ == "__main__":
    main()
