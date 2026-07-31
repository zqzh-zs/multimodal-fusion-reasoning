from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .schemas import PageDocument


class ElementDetectorClient:
    """Optional detector-service adapter for seal/signature/fingerprint boxes.

    Endpoint contract: POST JSON `{"pages":[{"page":int,"image_base64":str}]}`
    and return `{"detections":[{"page":int,"label":str,"bbox":[...],"score":float}]}`.
    """

    def __init__(self, endpoint: str, timeout: int = 60):
        self.endpoint = endpoint
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.endpoint)

    def detect(self, pages: list[PageDocument]) -> list[dict[str, Any]]:
        if not self.configured or not pages:
            return []
        request_data = {
            "pages": [
                {"page": page.page_no, "image_base64": base64.b64encode(Path(page.image_path).read_bytes()).decode("ascii")}
                for page in pages
            ]
        }
        request = Request(
            self.endpoint,
            data=json.dumps(request_data).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            allowed = {page.page_no for page in pages}
            return [item for item in payload.get("detections", []) if isinstance(item, dict) and item.get("page") in allowed]
        except (HTTPError, URLError, ValueError) as error:
            raise RuntimeError(f"要素检测器调用失败: {error}") from error
