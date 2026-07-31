from __future__ import annotations

from pathlib import Path
from typing import Any

from .json_utils import request_json
from .prompts import SYSTEM_PROMPT, VISUAL_RETRIEVAL_PROMPT
from .schemas import PageDocument


class VisualPageReranker:
    """VLM page-level visual retrieval when ColQwen/ColPali is not deployed."""

    def __init__(self, model: Any):
        self.model = model

    def rank(self, question: str, pages: list[PageDocument], output_dir: Path, limit: int, progress_callback: Any = None) -> list[int]:
        if not self.model.configured or not pages:
            return []
        candidates: list[PageDocument] = []
        batches = _batches(pages, 4)
        for batch_index, batch in enumerate(batches, start=1):
            if progress_callback:
                progress_callback(f"视觉检索：第 {batch_index}/{len(batches)} 批（PDF 第 {batch[0].page_no}-{batch[-1].page_no} 页）")
            ranked = self._rank_once(question, batch, output_dir, min(2, limit))
            candidates.extend(page for page in batch if page.page_no in ranked)
        candidates = list({page.page_no: page for page in candidates}.values())
        if len(candidates) == 1:
            return [page.page_no for page in candidates]
        if progress_callback:
            progress_callback(f"视觉检索：对 {len(candidates)} 张候选页进行最终重排")
        return self._rank_once(question, candidates, output_dir, limit)

    def _rank_once(self, question: str, pages: list[PageDocument], output_dir: Path, limit: int) -> list[int]:
        images = [self._thumbnail(Path(page.image_path), output_dir) for page in pages]
        mapping = "、".join(f"图{index}=PDF第{page.page_no}页({page.material_name or '未知材料'})" for index, page in enumerate(pages, start=1))
        try:
            ranked = request_json(
                self.model,
                SYSTEM_PROMPT,
                VISUAL_RETRIEVAL_PROMPT.format(question=question, mapping=mapping, limit=limit),
                images,
            ).get("pages", [])
            allowed = {page.page_no for page in pages}
            return [page_no for page_no in ranked if isinstance(page_no, int) and page_no in allowed][:limit]
        except Exception:
            return []

    @staticmethod
    def _thumbnail(source: Path, output_dir: Path) -> str:
        target = output_dir / f"retrieval-{source.stem}.jpg"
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
