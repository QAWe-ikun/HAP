"""Run pinned Holodeck with a Qwen Chat Completions transport adapter.

The upstream prompts, parsers, retrieval models, layout solver, and simulator
remain unchanged. Only the legacy ``langchain.llms.OpenAI`` callable is
replaced because Qwen exposes a chat-completions endpoint.
"""

from __future__ import annotations

import json
import os
import runpy
import time
from http.client import IncompleteRead, RemoteDisconnected
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


class QwenChatAdapter:
    """Expose Qwen Chat Completions through Holodeck's ``str -> str`` API."""

    def __init__(
        self,
        model_name: str | None = None,
        max_tokens: int = 2048,
        openai_api_key: str | None = None,
        **_: Any,
    ) -> None:
        del model_name, openai_api_key
        self.api_key = os.environ.get("DASHSCOPE_API_KEY")
        self.base_url = os.environ.get("HOLODECK_QWEN_BASE_URL", "").rstrip("/")
        self.model = os.environ.get("HOLODECK_QWEN_MODEL", "qwen3.7-max")
        self.max_tokens = max_tokens
        self.temperature = float(os.environ.get("HOLODECK_QWEN_TEMPERATURE", "0.7"))
        self.top_p = float(os.environ.get("HOLODECK_QWEN_TOP_P", "1.0"))
        self.enable_thinking = _env_bool("HOLODECK_QWEN_ENABLE_THINKING", False)
        self.timeout = float(os.environ.get("HOLODECK_QWEN_TIMEOUT", "300"))
        self.max_retries = int(os.environ.get("HOLODECK_QWEN_MAX_RETRIES", "6"))

        if not self.api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not set")
        if not self.base_url:
            raise RuntimeError(
                "HOLODECK_QWEN_BASE_URL is not set; use the compatible-mode/v1 "
                "endpoint shown for your Model Studio workspace and region"
            )

        print(
            "Holodeck LLM adapter: "
            f"model={self.model}, base_url={self.base_url}, "
            f"enable_thinking={self.enable_thinking}"
        )

    def _payload(self, prompt: str) -> bytes:
        return json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "enable_thinking": self.enable_thinking,
                "stream": False,
            }
        ).encode("utf-8")

    def _request_once(self, prompt: str) -> dict[str, Any]:
        request = Request(
            f"{self.base_url}/chat/completions",
            data=self._payload(prompt),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def __call__(self, prompt: str) -> str:
        if not isinstance(prompt, str):
            raise TypeError(f"Holodeck prompt must be str, got {type(prompt).__name__}")

        for retry in range(self.max_retries + 1):
            retry_delay = min(2**retry, 30)
            try:
                response = self._request_once(prompt)
                content = response["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("Qwen returned empty message content")
                return content
            except HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:2000]
                retryable = error.code in {408, 409, 429} or error.code >= 500
                if not retryable or retry == self.max_retries:
                    raise RuntimeError(
                        f"Qwen API HTTP {error.code}: {detail}"
                    ) from error
                retry_after = error.headers.get("Retry-After")
                if retry_after:
                    try:
                        retry_delay = max(retry_delay, float(retry_after))
                    except ValueError:
                        pass
            except (
                URLError,
                TimeoutError,
                ConnectionError,
                IncompleteRead,
                RemoteDisconnected,
            ) as error:
                if retry == self.max_retries:
                    raise RuntimeError(f"Qwen API connection failed: {error}") from error
            except (KeyError, IndexError, TypeError) as error:
                raise RuntimeError("Unexpected Qwen Chat Completions response") from error
            except json.JSONDecodeError as error:
                if retry == self.max_retries:
                    raise RuntimeError("Qwen returned invalid JSON") from error

            time.sleep(retry_delay)

        raise AssertionError("unreachable")


class _SequentialPool:
    """Pool-compatible scheduler used to avoid post-PyTorch fork deadlocks."""

    def __init__(self, processes: int | None = None) -> None:
        self.processes = processes

    def map(self, function, iterable):
        return [function(item) for item in iterable]

    def close(self) -> None:
        return None

    def join(self) -> None:
        return None


def main() -> None:
    # Holodeck imports OpenAI into this module namespace. Replacing that symbol
    # before running its official CLI ensures every generator receives the same
    # adapter without editing the pinned upstream tree.
    import ai2holodeck.generation.holodeck as holodeck_module
    import ai2holodeck.generation.small_objects as small_objects_module
    from ai2holodeck.generation.object_selector import ObjectSelector

    holodeck_module.OpenAI = QwenChatAdapter
    original_object_selector_init = ObjectSelector.__init__

    def object_selector_init(self, *args: Any, **kwargs: Any) -> None:
        original_object_selector_init(self, *args, **kwargs)
        self.multiprocessing = _env_bool(
            "HOLODECK_OBJECT_SELECTION_MULTIPROCESSING", False
        )

    ObjectSelector.__init__ = object_selector_init
    small_object_multiprocessing = _env_bool(
        "HOLODECK_SMALL_OBJECT_MULTIPROCESSING", False
    )
    if not small_object_multiprocessing:
        small_objects_module.multiprocessing = SimpleNamespace(Pool=_SequentialPool)
    print(
        "Holodeck object selection multiprocessing="
        f"{_env_bool('HOLODECK_OBJECT_SELECTION_MULTIPROCESSING', False)}"
    )
    print(
        "Holodeck small-object multiprocessing="
        f"{small_object_multiprocessing}"
    )
    runpy.run_module("ai2holodeck.main", run_name="__main__")


if __name__ == "__main__":
    main()
