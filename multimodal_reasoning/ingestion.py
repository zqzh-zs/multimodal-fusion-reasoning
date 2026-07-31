from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .schemas import OCRBox, PageDocument


class PDFIngestor:
    """Render a PDF and preserve its text layer as a zero-cost OCR baseline."""

    def __init__(self, dpi: int = 220, enable_paddle_ocr: bool = False):
        self.dpi = dpi
        self.enable_paddle_ocr = enable_paddle_ocr
        self._paddle_ocr = None

    def ingest(self, pdf_path: Path, output_dir: Path) -> list[PageDocument]:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            return self._ingest_with_poppler(pdf_path, output_dir)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF 不存在: {pdf_path}")
        output_dir.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(pdf_path)
        scale = self.dpi / 72
        matrix = fitz.Matrix(scale, scale)
        pages: list[PageDocument] = []
        for index, pdf_page in enumerate(doc):
            page_no = index + 1
            image_path = output_dir / f"page-{page_no:04d}.png"
            if not image_path.exists():
                pdf_page.get_pixmap(matrix=matrix, alpha=False).save(image_path)
            text_dict = pdf_page.get_text("dict")
            boxes = self._extract_text_boxes(text_dict)
            text = "\n".join(item.text for item in boxes)
            if self.enable_paddle_ocr and not text.strip():
                text, boxes = self._run_paddle_ocr(image_path)
            pages.append(PageDocument(page_no, str(image_path), text, boxes))
        (output_dir / "pages.json").write_text(
            json.dumps([self._debug_dict(page) for page in pages], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return pages

    def _ingest_with_poppler(self, pdf_path: Path, output_dir: Path) -> list[PageDocument]:
        """Portable fallback for environments that only ship Poppler."""
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF 不存在: {pdf_path}")
        renderer = shutil.which("pdftoppm")
        if not renderer:
            raise RuntimeError("缺少 PDF 渲染依赖。请安装 PyMuPDF，或安装 Poppler 的 pdftoppm。")
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = output_dir / "page"
        existing = sorted(output_dir.glob("page-*.png"))
        if not existing:
            subprocess.run(
                [renderer, "-r", str(self.dpi), "-png", str(pdf_path), str(prefix)],
                check=True,
                capture_output=True,
                text=True,
            )
            existing = sorted(output_dir.glob("page-*.png"))
        pages = [PageDocument(index + 1, str(path)) for index, path in enumerate(existing)]
        (output_dir / "pages.json").write_text(
            json.dumps([self._debug_dict(page) for page in pages], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return pages

    @staticmethod
    def _extract_text_boxes(text_dict: dict) -> list[OCRBox]:
        output: list[OCRBox] = []
        for block in text_dict.get("blocks", []):
            for line in block.get("lines", []):
                text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
                if text:
                    output.append(OCRBox(text=text, bbox=list(line.get("bbox", []))))
        return output

    def _run_paddle_ocr(self, image_path: Path) -> tuple[str, list[OCRBox]]:
        ocr = self._get_paddle_ocr()
        result = ocr.predict(str(image_path))
        boxes: list[OCRBox] = []
        for record in result[0].get("rec_texts", []):
            if record:
                boxes.append(OCRBox(text=str(record)))
        return "\n".join(box.text for box in boxes), boxes

    def _get_paddle_ocr(self):
        if self._paddle_ocr is not None:
            return self._paddle_ocr
        try:
            from paddleocr import PaddleOCR
        except ImportError as error:
            raise RuntimeError("扫描件无文本层且未安装 PaddleOCR。请安装 paddleocr 后重试。") from error
        self._paddle_ocr = PaddleOCR(lang="ch", use_doc_orientation_classify=False, use_doc_unwarping=False)
        return self._paddle_ocr

    @staticmethod
    def _debug_dict(page: PageDocument) -> dict:
        return {
            "page_no": page.page_no,
            "image_path": page.image_path,
            "ocr_text": page.ocr_text,
            "ocr_boxes": [{"text": box.text, "bbox": box.bbox} for box in page.ocr_boxes],
        }
