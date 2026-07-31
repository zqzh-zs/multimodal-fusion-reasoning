from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class InputRequest:
    pdf: str
    question: str


@dataclass
class OCRBox:
    text: str
    bbox: list[float] = field(default_factory=list)
    confidence: float | None = None


@dataclass
class PageDocument:
    page_no: int
    image_path: str
    ocr_text: str = ""
    ocr_boxes: list[OCRBox] = field(default_factory=list)
    layout_regions: list[dict[str, Any]] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    material_id: str | None = None
    material_name: str | None = None


@dataclass
class Material:
    material_id: str
    material_name: str
    pages: list[int]
    material_type: str = "未知材料"


@dataclass
class RetrievalHit:
    page_no: int
    score: float
    region_hint: str = ""
    material_name: str = "未知材料"


@dataclass
class Evidence:
    page: int
    evidence: str


@dataclass
class OutputResponse:
    answer: str
    reasoning: str
    evidences: list[Evidence]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_pdf_path(request_path: Path, pdf: str) -> Path:
    path = Path(pdf)
    return path if path.is_absolute() else (request_path.parent / path).resolve()
