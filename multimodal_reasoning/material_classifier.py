from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .json_utils import request_json
from .prompts import MATERIAL_PROMPT, SYSTEM_PROMPT
from .schemas import PageDocument


class MaterialClassifier:
    """VLM-assisted document title recognition for image-only PDFs."""

    def __init__(self, model: Any):
        self.model = model

    def classify(self, pages: list[PageDocument], output_dir: Path, progress_callback: Any = None) -> None:
        if not self.model.configured or not pages:
            return
        batches = _batches(pages, 4)
        for batch_index, batch in enumerate(batches, start=1):
            if progress_callback:
                progress_callback(f"材料识别：第 {batch_index}/{len(batches)} 批（PDF 第 {batch[0].page_no}-{batch[-1].page_no} 页）")
            thumbnails = [self._thumbnail(Path(page.image_path), output_dir) for page in batch]
            labels = "、".join(f"图{i + 1}=PDF第{page.page_no}页" for i, page in enumerate(batch))
            try:
                records = request_json(self.model, SYSTEM_PROMPT, MATERIAL_PROMPT.format(labels=labels), thumbnails).get("pages", [])
                for record in records if isinstance(records, list) else []:
                    if not isinstance(record, dict):
                        continue
                    page_no = record.get("page")
                    if not isinstance(page_no, int) or page_no not in {page.page_no for page in batch}:
                        continue
                    title = str(record.get("material_name", "")).strip()
                    if title:
                        page = next(page for page in batch if page.page_no == page_no)
                        page.ocr_text = f"{title}\n{page.ocr_text}".strip()
            except Exception:
                # One failed chunk must not discard recognized titles from other chunks.
                continue

    @staticmethod
    def _thumbnail(source: Path, output_dir: Path) -> str:
        target = output_dir / f"thumb-{source.stem}.jpg"
        if target.exists():
            return str(target)
        try:
            from PIL import Image

            with Image.open(source) as image:
                image.thumbnail((720, 1000))
                image.convert("RGB").save(target, "JPEG", quality=78, optimize=True)
            return str(target)
        except Exception:
            return str(source)


def _batches(items: list[PageDocument], size: int) -> list[list[PageDocument]]:
    return [items[index : index + size] for index in range(0, len(items), size)]
