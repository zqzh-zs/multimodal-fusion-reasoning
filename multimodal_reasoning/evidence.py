from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from .json_utils import request_json
from .prompts import SYSTEM_PROMPT, VERIFY_PROMPT
from .schemas import Evidence, PageDocument


class EvidenceVerifier:
    def __init__(self, model: Any):
        self.model = model
        self.last_report: dict[str, Any] = {}

    def verify(self, evidences: list[Evidence], pages: list[PageDocument]) -> list[Evidence]:
        valid_pages = {page.page_no for page in pages}
        canonical = self._canonicalize(evidences, valid_pages)
        if not canonical:
            self.last_report = {"status": "empty", "approved": 0}
            return []
        if not self.model.configured:
            self.last_report = {"status": "skipped_model_unavailable", "approved": len(canonical)}
            return canonical
        try:
            page_by_number = {page.page_no: page for page in pages}
            used_pages = sorted({item.page for item in canonical})
            page_mapping = "、".join(
                f"图{index}=PDF第{page_no}页({page_by_number[page_no].material_name or '未知材料'})"
                for index, page_no in enumerate(used_pages, start=1)
            )
            prompt = VERIFY_PROMPT.format(
                evidences=json.dumps([asdict(item) for item in canonical], ensure_ascii=False),
                pages=page_mapping,
            )
            payload = request_json(self.model, SYSTEM_PROMPT, prompt, [page_by_number[number].image_path for number in used_pages])
            results = payload.get("results", [])
            approved: list[Evidence] = []
            used_result_indexes: set[int] = set()
            for original in canonical:
                matching_index = self._find_result(results, used_result_indexes, original)
                matching = results[matching_index] if matching_index is not None else None
                if matching:
                    used_result_indexes.add(matching_index)
                    replacement = str(matching.get("replacement") or "").strip()
                    if matching.get("verified") is True:
                        approved.append(Evidence(original.page, replacement or original.evidence))
                    elif replacement:
                        # A conservative replacement is still a model-confirmed
                        # page fact, even when the original wording was too strong.
                        approved.append(Evidence(original.page, replacement))
            approved = self._deduplicate(approved)
            self.last_report = {"status": "verified_or_replaced", "input": len(canonical), "approved": len(approved)}
            return approved
        except Exception as error:
            self.last_report = {"status": "fallback_after_error", "approved": len(canonical), "error": str(error)}
            return canonical

    @staticmethod
    def _canonicalize(evidences: list[Evidence], valid_pages: set[int]) -> list[Evidence]:
        seen: set[tuple[int, str]] = set()
        output: list[Evidence] = []
        for evidence in evidences:
            text = evidence.evidence.strip()
            if evidence.page not in valid_pages or not text or (evidence.page, text) in seen:
                continue
            seen.add((evidence.page, text))
            output.append(Evidence(evidence.page, text))
        return output

    @staticmethod
    def _find_result(results: Any, used_indexes: set[int], original: Evidence) -> int | None:
        if not isinstance(results, list):
            return None
        original_text = EvidenceVerifier._compact(original.evidence)
        fallback: int | None = None
        for index, result in enumerate(results):
            if index in used_indexes or not isinstance(result, dict) or result.get("page") != original.page:
                continue
            if fallback is None:
                fallback = index
            if EvidenceVerifier._compact(str(result.get("evidence", ""))) == original_text:
                return index
        return fallback

    @staticmethod
    def _deduplicate(evidences: list[Evidence]) -> list[Evidence]:
        seen: set[tuple[int, str]] = set()
        output: list[Evidence] = []
        for evidence in evidences:
            key = (evidence.page, evidence.evidence.strip())
            if key not in seen:
                seen.add(key)
                output.append(evidence)
        return output

    @staticmethod
    def _compact(value: str) -> str:
        return "".join(value.split()).replace("“", "").replace("”", "").replace("'", "")
