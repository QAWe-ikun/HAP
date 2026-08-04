"""Qwen multimodal API client for HAP-100K Phase-2 verbalization."""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


logger = logging.getLogger(__name__)


class VLMClient:
    def __init__(
        self,
        backend: str = "api",
        max_tokens: int = 256,
        temperature: float = 0.2,
        cache_enabled: bool = True,
        cache_path: Optional[Path] = None,
        api_base_url: Optional[str] = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        api_model: str = "qwen3.7-max-2026-06-08",
        api_workers: int = 8,
        api_timeout: float = 120.0,
        api_max_retries: int = 5,
        api_image_size: int = 768,
        enable_thinking: bool = False,
        env_file: Optional[Path] = None,
    ):
        if backend != "api":
            raise ValueError("HAP-100K Phase 2 backend must be 'api'")
        self.backend = backend
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.cache_enabled = bool(cache_enabled)
        self.cache_path = Path(cache_path) if cache_path else None
        self.api_base_url = api_base_url
        self.api_key_env = api_key_env
        self.api_model = api_model
        self.api_workers = max(1, int(api_workers))
        self.api_timeout = float(api_timeout)
        self.api_max_retries = max(1, int(api_max_retries))
        self.api_image_size = max(224, int(api_image_size))
        self.enable_thinking = bool(enable_thinking)
        self.env_file = Path(env_file) if env_file else None
        self._api_client = None
        self._cache: Dict[str, Any] = {}
        if self.cache_enabled and self.cache_path and self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as handle:
                    self._cache = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("VLM cache load failed: %s", exc)

    def _load_model(self):
        """Initialize the OpenAI-compatible Qwen API client lazily."""
        if self._api_client is not None:
            return
        if self.env_file:
            try:
                from dotenv import load_dotenv
            except ImportError as exc:
                raise RuntimeError("env_file requires python-dotenv") from exc
            load_dotenv(self.env_file, override=False)
        api_key = os.environ.get(self.api_key_env) or os.environ.get("QWEN_API_KEY")
        base_url = self.api_base_url or os.environ.get("API_URL_QWEN")
        if not api_key:
            raise RuntimeError(f"API key environment variable is missing: {self.api_key_env}")
        if not base_url:
            raise RuntimeError("Qwen API base URL is missing")
        from openai import OpenAI
        self._api_client = OpenAI(api_key=api_key, base_url=base_url, timeout=self.api_timeout)

    def _save_cache(self):
        if not self.cache_enabled or self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_name(self.cache_path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(self._cache, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, self.cache_path)

    def _image_data_url(self, image: np.ndarray) -> str:
        buffer = io.BytesIO()
        pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8))
        if max(pil_image.size) > self.api_image_size:
            pil_image.thumbnail((self.api_image_size, self.api_image_size), Image.Resampling.LANCZOS)
        pil_image.save(buffer, format="PNG", optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def _build_structured_prompt(instruction_spec: Dict) -> str:
        facts = json.dumps(instruction_spec, ensure_ascii=False, separators=(",", ":"))
        return (
            "Image 1 is the scene before placement. Image 2 is the same scene after placing the target. "
            "Image 3 is the target reference. The geometry facts are authoritative. "
            f"PLACEMENT_FACTS={facts}\n"
            "Write one concise English placement request expressing the support relation and every item in relations. "
            "Use reference IDs from mentioned_reference_ids. Return a JSON object with instruction, "
            "expressed_relations, and mentioned_reference_ids. instruction begins with 'Please place'. "
            "expressed_relations is a list of [relation_type, reference_id] pairs. Return JSON only."
        )

    @staticmethod
    def _normalize_instruction(value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        cleaned = " ".join(value.strip().split())
        if not cleaned.lower().startswith("please place ") or len(cleaned.split()) > 80:
            return None
        if cleaned[-1] not in ".!?":
            cleaned += "."
        return cleaned

    @classmethod
    def _clean_structured_response(cls, text: Optional[str], instruction_spec: Dict) -> Optional[Dict]:
        if not text:
            return None
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
        try:
            result = json.loads(value)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", value, flags=re.S)
            if match is None:
                return None
            try:
                result = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        if not isinstance(result, dict):
            return None
        instruction = cls._normalize_instruction(result.get("instruction"))
        mentioned = result.get("mentioned_reference_ids")
        expressed = result.get("expressed_relations")
        if instruction is None or not isinstance(mentioned, list) or not isinstance(expressed, list):
            return None
        allowed = set(instruction_spec.get("mentioned_reference_ids", []))
        forbidden = set(instruction_spec.get("forbidden_reference_ids", []))
        if not set(mentioned).issubset(allowed) or set(mentioned) & forbidden:
            return None
        normalized = []
        for item in expressed:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return None
            normalized.append([str(item[0]), str(item[1])])
        required = {
            (str(item["type"]), str(item["reference_id"]))
            for item in instruction_spec.get("relations", [])
        }
        support = instruction_spec.get("support", {})
        if support.get("relation") and support.get("reference_id"):
            required.add((str(support["relation"]), str(support["reference_id"])))
        if not required.issubset({tuple(item) for item in normalized}):
            return None
        if not {reference_id for _, reference_id in required}.issubset(set(map(str, mentioned))):
            return None
        return {
            "instruction": instruction,
            "expressed_relations": normalized,
            "mentioned_reference_ids": list(map(str, mentioned)),
        }

    def _generate_one(self, item: Dict) -> Optional[Dict]:
        content = [
            {"type": "text", "text": self._build_structured_prompt(item["instruction_spec"])},
            {"type": "image_url", "image_url": {"url": self._image_data_url(item["before_image"])}},
            {"type": "image_url", "image_url": {"url": self._image_data_url(item["after_image"])}},
            {"type": "image_url", "image_url": {"url": self._image_data_url(item["object_image"])}},
        ]
        last_error = None
        for attempt in range(self.api_max_retries):
            try:
                response = self._api_client.chat.completions.create(
                    model=self.api_model,
                    messages=[
                        {"role": "system", "content": "Verbalize authoritative spatial constraints."},
                        {"role": "user", "content": content},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body={"enable_thinking": self.enable_thinking},
                )
                result = self._clean_structured_response(
                    response.choices[0].message.content,
                    item["instruction_spec"],
                )
                if result:
                    return result
                last_error = RuntimeError("structured response validation failed")
            except Exception as exc:
                last_error = exc
            if attempt + 1 < self.api_max_retries:
                time.sleep(min(2 ** attempt, 16))
        logger.warning("Qwen structured request failed: %s", last_error)
        return None

    def get_cached_or_generate_structured_batch(self, items: List[Dict]) -> List[Optional[Dict]]:
        self._load_model()
        results: List[Optional[Dict]] = [None] * len(items)
        pending = []
        for index, item in enumerate(items):
            cached = self._cache.get(item["cache_key"]) if self.cache_enabled else None
            if isinstance(cached, dict):
                valid = self._clean_structured_response(json.dumps(cached), item["instruction_spec"])
                if valid:
                    results[index] = valid
                    continue
            pending.append((index, item))
        with ThreadPoolExecutor(max_workers=self.api_workers) as executor:
            futures = {executor.submit(self._generate_one, item): (index, item) for index, item in pending}
            for future in as_completed(futures):
                index, item = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    logger.warning("Qwen API worker failed: %s", exc)
                    result = None
                results[index] = result
                if result and self.cache_enabled:
                    self._cache[item["cache_key"]] = result
        if pending:
            self._save_cache()
        return results
