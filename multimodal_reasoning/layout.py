from __future__ import annotations

import json
import os
from pathlib import Path

from .schemas import PageDocument


class BasicLayoutParser:
    """Dependency-free layout baseline built from PDF/OCR text boxes.

    A Docling or PP-Structure adapter can replace this class without changing
    the rest of the pipeline. It preserves the same `layout_regions` and
    `tables` fields required by the PRD.
    """

    def enrich(self, pages: list[PageDocument], progress_callback=None) -> None:
        for page in pages:
            if page.ocr_boxes:
                page.layout_regions = [
                    {"type": "text_line", "bbox": box.bbox, "text": box.text}
                    for box in page.ocr_boxes
                ]
            else:
                page.layout_regions = [{"type": "page_image", "bbox": [], "text": ""}]
            page.tables = self._tables_from_text(page.ocr_text)

    @staticmethod
    def _tables_from_text(text: str) -> list[str]:
        rows = [line.strip() for line in text.splitlines() if "|" in line or "\t" in line]
        return ["\n".join(rows)] if len(rows) >= 2 else []


class PPStructureV3Parser(BasicLayoutParser):
    """PaddleOCR PP-StructureV3 adapter for layout and table extraction."""

    def __init__(self):
        self._pipeline = None

    def enrich(self, pages: list[PageDocument], progress_callback=None) -> None:
        pipeline = self._get_pipeline(progress_callback)
        for index, page in enumerate(pages, start=1):
            cache_path = Path(page.image_path).with_suffix(".ppstructure.json")
            if cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                page.layout_regions = cached["layout_regions"]
                page.tables = cached["tables"]
                page.ocr_text = cached["ocr_text"]
                page.ocr_boxes = []
                if progress_callback:
                    progress_callback(f"PP-StructureV3：读取第 {index}/{len(pages)} 页缓存")
                continue
            if progress_callback:
                progress_callback(f"PP-StructureV3：解析第 {index}/{len(pages)} 页")
            results = pipeline.predict(
                page.image_path,
                use_table_recognition=True,
                use_seal_recognition=False,
                use_formula_recognition=False,
                use_chart_recognition=False,
                use_region_detection=False,
                format_block_content=True,
            )
            if not results:
                super().enrich([page])
                continue
            blocks = results[0]["parsing_res_list"]
            regions = [self._region(block) for block in blocks]
            page.layout_regions = regions
            page.tables = [region["text"] for region in regions if region["type"] == "table" and region["text"]]
            extracted_text = "\n".join(region["text"] for region in regions if region["text"] and region["type"] != "table")
            if extracted_text:
                page.ocr_text = extracted_text
                page.ocr_boxes = []
            cache_path.write_text(
                json.dumps(
                    {
                        "layout_regions": page.layout_regions,
                        "tables": page.tables,
                        "ocr_text": page.ocr_text,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    def _get_pipeline(self, progress_callback=None):
        if self._pipeline is not None:
            return self._pipeline
        try:
            # Avoid repeated remote availability probes once PaddleX can use its
            # locally cached official models.
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import PPStructureV3
        except ImportError as error:
            raise RuntimeError("未安装 PP-StructureV3 依赖。请执行 python3 -m pip install -r requirements-optional.txt") from error
        if progress_callback:
            progress_callback("PP-StructureV3：首次加载模型，可能自动下载版面与表格权重")
        self._pipeline = PPStructureV3(
            lang="ch",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            use_table_recognition=True,
            use_seal_recognition=False,
            use_formula_recognition=False,
            use_chart_recognition=False,
            use_region_detection=False,
            format_block_content=True,
        )
        return self._pipeline

    @staticmethod
    def _region(block) -> dict:
        label = str(getattr(block, "label", "text"))
        content = str(getattr(block, "content", "") or "")
        bbox = list(getattr(block, "bbox", []) or [])
        return {"type": label, "bbox": bbox, "text": content}


def create_layout_parser(engine: str):
    if engine == "ppstructure":
        return PPStructureV3Parser()
    if engine != "basic":
        raise ValueError(f"不支持的 layout engine: {engine}")
    return BasicLayoutParser()
