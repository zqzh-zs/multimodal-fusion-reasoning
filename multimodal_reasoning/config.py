from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


def _read_dotenv(path: Path) -> None:
    """Tiny dotenv reader; avoids a mandatory dependency for a single config file."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Settings:
    work_dir: Path = Path(".cache/document_reasoning")
    dpi: int = 220
    top_k: int = 5
    vlm_base_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    detector_url: str = ""
    detector_model_path: str = "model/weights/detector/document-elements.pt"
    detector_confidence: float = 0.35
    detector_imgsz: int = 960
    detector_device: str = ""
    request_timeout_seconds: int = 120
    max_retries: int = 2
    enable_visual_rerank: bool = True
    enable_response_cache: bool = True
    enable_paddle_ocr: bool = False
    layout_engine: str = "basic"
    inspection_batch_size: int = 3
    debug: bool = False
    progress_callback: Optional[Callable[[str], None]] = None

    @classmethod
    def from_env(cls, root: Path | None = None) -> "Settings":
        _read_dotenv((root or Path.cwd()) / ".env")
        return cls(
            vlm_base_url=os.getenv("VLM_BASE_URL", "").rstrip("/"),
            vlm_api_key=os.getenv("VLM_API_KEY", ""),
            vlm_model=os.getenv("VLM_MODEL", ""),
            llm_base_url=os.getenv("LLM_BASE_URL", "").rstrip("/"),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").rstrip("/"),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", ""),
            embedding_model=os.getenv("EMBEDDING_MODEL", ""),
            detector_url=os.getenv("ELEMENT_DETECTOR_URL", "").rstrip("/"),
            detector_model_path=os.getenv(
                "ELEMENT_DETECTOR_MODEL",
                "model/weights/detector/document-elements.pt",
            ),
            detector_confidence=_float_env("ELEMENT_DETECTOR_CONF", 0.35, 0.0, 1.0),
            detector_imgsz=_int_env("ELEMENT_DETECTOR_IMGSZ", 960, 320),
            detector_device=os.getenv("ELEMENT_DETECTOR_DEVICE", "").strip(),
        )


def _float_env(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    return min(maximum, max(minimum, value))


def _int_env(name: str, default: int, minimum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(minimum, value)
