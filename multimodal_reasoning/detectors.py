from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from .schemas import PageDocument


class ElementDetectorClient:
    """Optional detector-service adapter for seal/signature/fingerprint boxes.

    Endpoint contract: POST JSON `{"pages":[{"page":int,"image_base64":str}]}`
    and return `{"detections":[{"page":int,"label":str,"bbox":[...],"score":float}]}`.
    """

    def __init__(
        self,
        endpoint: str = "",
        timeout: int = 60,
        model_path: str = "",
        confidence: float = 0.35,
        imgsz: int = 960,
        device: str = "",
    ):
        self.endpoint = endpoint
        self.timeout = timeout
        self.model_path = model_path
        self.confidence = confidence
        self.imgsz = imgsz
        self.device = device
        self._model = None
        self.last_status = "disabled"
        self.last_error = ""

    @property
    def configured(self) -> bool:
        return bool(self.endpoint or Path(self.model_path).is_file())

    def detect(self, pages: list[PageDocument]) -> list[dict[str, Any]]:
        if not self.configured or not pages:
            self.last_status = "disabled"
            return []
        self.last_error = ""
        try:
            if self.endpoint:
                detections = self._detect_remote(pages)
                self.last_status = "remote"
                return detections
            detections = self._detect_local(pages)
            self.last_status = "local"
            return detections
        except Exception as error:
            # Detection is an auxiliary signal. VLM inspection remains the
            # authoritative fallback when the optional detector is unavailable.
            self.last_error = str(error)
            self.last_status = "fallback_vlm"
            return []

    def _detect_remote(self, pages: list[PageDocument]) -> list[dict[str, Any]]:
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
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        allowed = {page.page_no for page in pages}
        return [
            item
            for item in payload.get("detections", [])
            if isinstance(item, dict) and item.get("page") in allowed
        ]

    def _detect_local(self, pages: list[PageDocument]) -> list[dict[str, Any]]:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError("未安装 ultralytics，跳过本地 YOLO 检测") from error
            self._model = YOLO(self.model_path)

        predictions = self._model.predict(
            source=[page.image_path for page in pages],
            imgsz=self.imgsz,
            conf=self.confidence,
            device=self.device or self._default_device(),
            verbose=False,
        )
        detections: list[dict[str, Any]] = []
        for page, result in zip(pages, predictions):
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            coordinates = boxes.xyxy.tolist()
            scores = boxes.conf.tolist()
            class_ids = boxes.cls.tolist()
            names = getattr(result, "names", None) or getattr(self._model, "names", {})
            for bbox, score, class_id in zip(coordinates, scores, class_ids):
                class_index = int(class_id)
                label = names.get(class_index, str(class_index)) if isinstance(names, dict) else str(class_index)
                detections.append(
                    {
                        "page": page.page_no,
                        "label": str(label),
                        "bbox": [round(float(value), 2) for value in bbox],
                        "score": round(float(score), 4),
                        "source": "local_yolo",
                    }
                )
        return detections

    @staticmethod
    def _default_device() -> str:
        try:
            import torch

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "0"
        except ImportError:
            pass
        return "cpu"
