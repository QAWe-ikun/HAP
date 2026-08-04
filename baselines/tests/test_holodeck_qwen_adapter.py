from __future__ import annotations

import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "baselines" / "adapters" / "run_holodeck_qwen.py"


def load_module():
    spec = importlib.util.spec_from_file_location("run_holodeck_qwen", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()
BASE_ENV = {
    "DASHSCOPE_API_KEY": "test-key",
    "HOLODECK_QWEN_BASE_URL": (
        "https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/"
    ),
    "HOLODECK_QWEN_MODEL": "qwen3.7-max",
    "HOLODECK_QWEN_ENABLE_THINKING": "false",
    "HOLODECK_QWEN_TEMPERATURE": "0.7",
    "HOLODECK_QWEN_TOP_P": "1.0",
    "HOLODECK_QWEN_TIMEOUT": "300",
    "HOLODECK_QWEN_MAX_RETRIES": "6",
}


class QwenAdapterTest(unittest.TestCase):
    def configured_adapter(self):
        return MODULE.QwenChatAdapter(max_tokens=2048)

    def test_payload_preserves_single_prompt_contract(self) -> None:
        with patch.dict(os.environ, BASE_ENV, clear=True):
            adapter = self.configured_adapter()
            payload = json.loads(adapter._payload("strict Holodeck prompt"))

        self.assertEqual(payload["model"], "qwen3.7-max")
        self.assertEqual(
            payload["messages"],
            [{"role": "user", "content": "strict Holodeck prompt"}],
        )
        self.assertEqual(payload["max_tokens"], 2048)
        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["top_p"], 1.0)
        self.assertIs(payload["enable_thinking"], False)
        self.assertIs(payload["stream"], False)

    def test_returns_only_answer_content(self) -> None:
        with patch.dict(os.environ, BASE_ENV, clear=True):
            adapter = self.configured_adapter()
        adapter._request_once = lambda _: {
            "choices": [
                {
                    "message": {
                        "reasoning_content": "do not pass this to Holodeck",
                        "content": "room | living room | [[0, 0], [4, 4]]",
                    }
                }
            ]
        }

        self.assertEqual(
            adapter("prompt"), "room | living room | [[0, 0], [4, 4]]"
        )

    def test_model_and_thinking_are_explicitly_configurable(self) -> None:
        configured = {
            **BASE_ENV,
            "HOLODECK_QWEN_MODEL": "qwen3.7-max-2026-05-20",
            "HOLODECK_QWEN_ENABLE_THINKING": "true",
        }
        with patch.dict(os.environ, configured, clear=True):
            adapter = self.configured_adapter()
            payload = json.loads(adapter._payload("prompt"))

        self.assertEqual(payload["model"], "qwen3.7-max-2026-05-20")
        self.assertIs(payload["enable_thinking"], True)

    def test_retries_transient_connection_failure(self) -> None:
        configured = {**BASE_ENV, "HOLODECK_QWEN_MAX_RETRIES": "1"}
        with patch.dict(os.environ, configured, clear=True):
            adapter = self.configured_adapter()
        responses = iter(
            [
                URLError("temporary"),
                {"choices": [{"message": {"content": "OK"}}]},
            ]
        )

        def request_once(_):
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        adapter._request_once = request_once
        with patch.object(MODULE.time, "sleep") as sleep:
            self.assertEqual(adapter("prompt"), "OK")
        sleep.assert_called_once_with(1)

    def test_terminal_connection_failure_is_nonzero_error(self) -> None:
        configured = {**BASE_ENV, "HOLODECK_QWEN_MAX_RETRIES": "0"}
        with patch.dict(os.environ, configured, clear=True):
            adapter = self.configured_adapter()
        adapter._request_once = lambda _: (_ for _ in ()).throw(URLError("offline"))

        with self.assertRaisesRegex(RuntimeError, "connection failed"):
            adapter("prompt")

    def test_sequential_pool_preserves_map_order(self) -> None:
        pool = MODULE._SequentialPool(processes=4)
        self.assertEqual(pool.map(lambda value: value * 2, [3, 1, 2]), [6, 2, 4])
        self.assertIsNone(pool.close())
        self.assertIsNone(pool.join())


if __name__ == "__main__":
    unittest.main()
