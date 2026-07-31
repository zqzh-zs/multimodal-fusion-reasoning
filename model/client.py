from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelUnavailableError(RuntimeError):
    pass


MODEL_CACHE_SCHEMA_VERSION = "2026-07-27.2"


class OpenAICompatibleClient:
    """Dependency-free client for OpenAI-compatible multimodal chat endpoints."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 120, cache_dir: Path | None = None, max_retries: int = 2):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.cache_dir = cache_dir
        self.max_retries = max_retries

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def complete(
        self,
        system: str,
        user: str,
        images: list[str] | None = None,
        temperature: float = 0,
    ) -> str:
        if not self.configured:
            raise ModelUnavailableError(
                "未配置 VLM API。请复制 .env.example 为 .env，并填写 "
                "VLM_BASE_URL、VLM_API_KEY、VLM_MODEL。"
            )
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for image in images or []:
            content.append({"type": "image_url", "image_url": {"url": self._as_data_url(image)}})
        payload = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        cache_path = self._cache_path(system, user, images or [])
        if cache_path and cache_path.exists():
            return cache_path.read_text(encoding="utf-8")
        response_text = self._request(payload)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(response_text, encoding="utf-8")
        return response_text

    def _request(self, payload: dict[str, Any]) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    return "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
                return str(content)
            except HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:800]
                # Some compatible endpoints accept JSON prompting but not response_format.
                if error.code == 400 and "response_format" in payload and attempt == 0:
                    payload = {key: value for key, value in payload.items() if key != "response_format"}
                    continue
                last_error = ModelUnavailableError(f"模型 API 返回 HTTP {error.code}: {detail}")
            except (URLError, KeyError, IndexError, json.JSONDecodeError) as error:
                last_error = ModelUnavailableError(f"模型 API 调用失败: {error}")
            if attempt < self.max_retries:
                time.sleep(1.5 * (2**attempt))
        assert last_error is not None
        raise last_error

    def _cache_path(self, system: str, user: str, images: list[str]) -> Path | None:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256()
        digest.update(MODEL_CACHE_SCHEMA_VERSION.encode("utf-8"))
        digest.update(self.model.encode("utf-8"))
        digest.update(system.encode("utf-8"))
        digest.update(user.encode("utf-8"))
        for image in images:
            path = Path(image)
            digest.update(path.read_bytes())
        return self.cache_dir / f"{digest.hexdigest()}.json"

    @staticmethod
    def _as_data_url(image_path: str) -> str:
        path = Path(image_path)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
