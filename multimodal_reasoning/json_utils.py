from __future__ import annotations

import json
import re
from typing import Any


def parse_json_object(text: str) -> dict[str, Any]:
    """Accept JSON, fenced JSON, and a model response containing one JSON object."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("模型没有返回 JSON 对象")
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("模型返回的 JSON 根节点必须是对象")
    return value


def request_json(model: Any, system: str, user: str, images: list[str] | None = None, attempts: int = 2) -> dict[str, Any]:
    """Request structured output and repair format drift without changing facts."""
    prompt = user
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            return parse_json_object(model.complete(system, prompt, images))
        except (ValueError, TypeError) as error:
            last_error = error
            prompt = (
                f"{user}\n\n上一次输出不是合法 JSON。请仅返回一个合法 JSON 对象，"
                "不要使用 Markdown，不要增加未在页面中观察到的事实。"
            )
    assert last_error is not None
    raise last_error
