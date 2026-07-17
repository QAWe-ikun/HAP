# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime configuration for hosted model and asset-generation services.

Environment variables take precedence over ``client/key.json``.  This keeps
secrets out of source control while preserving the upstream launch workflow,
which starts MCP servers with ``client`` as their working directory.
"""

import json
import os
import sys
from pathlib import Path

def _load_config() -> dict:
    configured = os.getenv("SAGE_KEY_FILE")
    candidates = [
        Path(configured).expanduser() if configured else None,
        Path.cwd() / "key.json",
        Path(__file__).resolve().parents[1] / "client" / "key.json",
    ]
    for path in candidates:
        if path and path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
    return {}


key_dict = _load_config()


def _value(name: str, default=""):
    return os.getenv(name) or key_dict.get(name, default)


DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# VLM configuration. QWEN_API_KEY is preferred; API_TOKEN remains compatible
# with the original repository and its client scripts.
API_TOKEN = (
    os.getenv("QWEN_API_KEY")
    or os.getenv("DASHSCOPE_API_KEY")
    or _value("API_TOKEN")
)
API_URL_QWEN = _value("API_URL_QWEN", DASHSCOPE_BASE_URL)

# General-purpose LLM configuration. The former gpt-oss slot now defaults to
# Qwen3.7-Max through Alibaba Cloud Model Studio's OpenAI-compatible endpoint.
LLM_API_KEY = (
    os.getenv("LLM_API_KEY")
    or os.getenv("DASHSCOPE_API_KEY")
    or _value("LLM_API_TOKEN")
    or API_TOKEN
)
API_URL_OPENAI = _value("LLM_BASE_URL", _value("API_URL_OPENAI", DASHSCOPE_BASE_URL))

# Kept only for the optional legacy ``vlm_type='claude'`` path.
ANTHROPIC_API_KEY = _value("ANTHROPIC_API_KEY")

API_URL_DICT = {
    "qwen": API_URL_QWEN,
    "openai": API_URL_OPENAI,
    "glmv": _value("API_URL_GLMV", API_URL_QWEN),
}
API_TOKEN_DICT = {
    "qwen": API_TOKEN,
    "openai": LLM_API_KEY,
    "glmv": _value("GLMV_API_KEY", API_TOKEN),
}

legacy_models = key_dict.get("MODEL_DICT", {})
MODEL_DICT = {
    "qwen": (
        os.getenv("QWEN_VLM_MODEL")
        or key_dict.get("QWEN_VLM_MODEL")
        or key_dict.get("MODEL_NAME")
        or legacy_models.get("qwen")
        or "qwen3-vl-plus"
    ),
    "openai": (
        os.getenv("LLM_MODEL")
        or key_dict.get("LLM_MODEL")
        or legacy_models.get("openai")
        or "qwen3.7-max"
    ),
    "glmv": (
        os.getenv("GLMV_MODEL")
        or key_dict.get("GLMV_MODEL")
        or legacy_models.get("glmv")
        or "glm-4.5v"
    ),
}

SERVER_URL = _value("TRELLIS_SERVER_URL")
FLUX_SERVER_URL = _value("FLUX_SERVER_URL")

print("LLM endpoint/model:", API_URL_OPENAI, MODEL_DICT["openai"], file=sys.stderr)
print("TRELLIS SERVER_URL:", SERVER_URL or "<not configured>", file=sys.stderr)


def is_client_valid(api_service: str) -> bool:
    """Hosted API keys do not use the upstream four-hour corporate token."""
    return bool(get_client_api_key(api_service))


def get_client_api_key(api_service: str) -> str:
    if api_service in {"oai", "openai"}:
        return LLM_API_KEY
    if api_service in {"qwen", "glmv"}:
        return API_TOKEN_DICT[api_service]
    if api_service == "anthropic":
        return ANTHROPIC_API_KEY
    return ""


def setup_oai_client():
    """Create a client for the configured general-purpose online LLM."""
    from openai import OpenAI

    if not LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY or DASHSCOPE_API_KEY is not configured")
    return OpenAI(api_key=LLM_API_KEY, base_url=API_URL_OPENAI)


if __name__ == "__main__":
    print(json.dumps({
        "llm_model": MODEL_DICT["openai"],
        "llm_base_url": API_URL_OPENAI,
        "vlm_model": MODEL_DICT["qwen"],
        "vlm_base_url": API_URL_QWEN,
        "trellis_configured": bool(SERVER_URL),
        "flux_configured": bool(FLUX_SERVER_URL),
    }, indent=2))
