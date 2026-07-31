from __future__ import annotations

import json
import re
from typing import Any

from .resume import normalize_resume_entries
from .schemas import Evidence, OutputResponse


class RuleEngine:
    """Explicit domain rules used to constrain the final language-model answer."""

    def audit(self, question: str, plan: dict[str, Any], inspection: dict[str, Any]) -> dict[str, Any]:
        findings = inspection.get("findings", [])
        expected = list(dict.fromkeys(str(field) for field in plan.get("fields", []) if str(field).strip()))
        by_field: dict[str, list[dict[str, Any]]] = {field: [] for field in expected}
        for finding in findings:
            if isinstance(finding, dict):
                by_field.setdefault(str(finding.get("field", "")).strip(), []).append(finding)
        statuses: list[dict[str, Any]] = []
        for field in expected:
            candidates = self._field_findings(field, findings) or by_field.get(field, [])
            valid = [item for item in candidates if self._is_valid(item, plan.get("task_type", "other"))]
            statuses.append({
                "field": field,
                "expected": True,
                "actual": bool(valid),
                "missing": not bool(valid),
                "pages": [item.get("page") for item in candidates if isinstance(item.get("page"), int)],
            })
        audit: dict[str, Any] = {
            "task_type": plan.get("task_type", "other"),
            "field_statuses": statuses,
            "expected_count": len(expected),
            "actual_count": sum(item["actual"] for item in statuses),
            "missing_fields": [item["field"] for item in statuses if item["missing"]],
            "rules": ["预印占位不计为实际填写", "日期须同时包含年、月、日；补零不强制"],
        }
        if plan.get("task_type") == "structured_extract":
            normalized_resume = normalize_resume_entries(inspection.get("resume_entries"))
            audit["normalized_resume"] = normalized_resume
            if normalized_resume:
                resume_pages = [item.get("page") for item in findings if isinstance(item, dict) and item.get("field") == "简历"]
                audit.update(
                    {
                        "field_statuses": [{"field": "任职履历", "expected": True, "actual": True, "missing": False, "pages": resume_pages}],
                        "expected_count": 1,
                        "actual_count": 1,
                        "missing_fields": [],
                    }
                )
        if plan.get("task_type") == "cross_document":
            audit["comparisons"] = self._compare_values(question, findings)
        return audit

    def enrich_answer(self, answer: str, question: str, audit: dict[str, Any]) -> str:
        """Ensure completeness answers expose the deterministic count audit."""
        if audit.get("task_type") not in {"completeness", "count", "date_format"}:
            return answer
        expected = int(audit.get("expected_count", 0))
        actual = int(audit.get("actual_count", 0))
        if not expected:
            return answer
        missing = [str(item) for item in audit.get("missing_fields", [])]
        noun, action = self._answer_terms(question)
        expected_phrase = f"应{action}{expected}处"
        actual_phrase = f"实{action}{actual}处"
        missing_phrase = f"缺{expected - actual}处"
        if all(phrase in answer for phrase in (expected_phrase, actual_phrase, missing_phrase)):
            return answer
        prefix = f"{noun}{'完整' if actual == expected else '不完整'}。应{action}{expected}处，实{action}{actual}处，缺{expected - actual}处"
        if missing:
            prefix += f"；缺失项为：{'、'.join(missing)}"
        else:
            fields = [str(item.get("field")) for item in audit.get("field_statuses", [])]
            if fields:
                prefix += f"；{'、'.join(fields)}均已完成"
        return prefix + "。"

    def structured_answer(self, answer: str, question: str, audit: dict[str, Any]) -> str:
        resume = audit.get("normalized_resume")
        if not resume:
            return answer
        name = self.extract_subject_name(question)
        payload: dict[str, Any] = {"resume": resume}
        if name:
            payload["name"] = name
            payload = {"name": name, "resume": resume}
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def extract_subject_name(question: str) -> str:
        patterns = (r"抽取([\u4e00-\u9fff]{2,4})的", r"([\u4e00-\u9fff]{2,4})的任职履历", r"([\u4e00-\u9fff]{2,4})履历")
        for pattern in patterns:
            match = re.search(pattern, question)
            if match:
                return match.group(1)
        return ""

    @staticmethod
    def _answer_terms(question: str) -> tuple[str, str]:
        if any(term in question for term in ("签名", "签字")):
            return "签名栏位", "签"
        if any(term in question for term in ("盖章", "公章", "印章")):
            return "盖章信息", "盖"
        if "日期" in question:
            return "日期字段", "填"
        if "捺印" in question:
            return "捺印信息", "填"
        return "信息", "填"

    @staticmethod
    def _field_findings(field: str, findings: list[Any]) -> list[dict[str, Any]]:
        compact = re.sub(r"[\s（）()，,。.]", "", field)
        output: list[dict[str, Any]] = []
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            candidate = re.sub(r"[\s（）()，,。.]", "", str(finding.get("field", "")))
            if compact and (compact in candidate or candidate in compact):
                output.append(finding)
        return output

    @staticmethod
    def _compare_values(question: str, findings: list[Any]) -> list[dict[str, Any]]:
        values: list[dict[str, Any]] = []
        date_pattern = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?")
        number_pattern = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)")
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            text = str(finding.get("actual_value", ""))
            match = date_pattern.search(text)
            if match:
                value: Any = tuple(int(part) for part in match.groups())
                kind = "date"
            else:
                numeric = number_pattern.search(text)
                if not numeric:
                    continue
                value = float(numeric.group(1))
                kind = "number"
            values.append({"page": finding.get("page"), "field": finding.get("field"), "value": value, "kind": kind})
        if len(values) < 2:
            return values
        relation = "equal"
        first, second = values[0], values[1]
        if first["kind"] == second["kind"]:
            relation = "later_than" if first["value"] > second["value"] else "earlier_than" if first["value"] < second["value"] else "equal"
        values.append({"comparison": relation, "question_relation": RuleEngine._question_relation(question)})
        return values

    @staticmethod
    def _question_relation(question: str) -> str:
        if any(word in question for word in ("晚于", "大于", "之后")):
            return "later_than"
        if any(word in question for word in ("早于", "小于", "之前")):
            return "earlier_than"
        return "compare"

    @staticmethod
    def _is_valid(finding: dict[str, Any], task_type: str) -> bool:
        if finding.get("status") not in {"present", "partial"}:
            return False
        # Models can correctly see handwriting while incorrectly retaining a
        # nearby printed-placeholder flag. Only reject an actual blank/printed
        # value, never a non-placeholder handwritten value.
        if finding.get("printed_placeholder") is True and RuleEngine._only_placeholder(finding.get("actual_value")):
            return False
        return bool(finding.get("date_complete")) if task_type == "date_format" else True

    @staticmethod
    def _only_placeholder(value: object) -> bool:
        text = re.sub(r"[\s（）()【】\[\]：:，,。.]", "", str(value or ""))
        if not text:
            return True
        markers = ("公章", "签字", "签名", "年月日", "年/月/日", "保管人", "提交人")
        return any(marker in text for marker in markers) and len(text) <= 8


class OutputValidator:
    """Deterministic output-schema and page-provenance guardrails."""

    def normalize(self, payload: dict[str, Any], valid_pages: set[int]) -> OutputResponse:
        answer = str(payload.get("answer", "")).strip()
        reasoning = str(payload.get("reasoning", "")).strip()
        if not answer:
            raise ValueError("模型输出缺少 answer")
        raw_evidences = payload.get("evidences", [])
        evidences: list[Evidence] = []
        if isinstance(raw_evidences, list):
            for item in raw_evidences:
                if not isinstance(item, dict):
                    continue
                try:
                    page = int(item.get("page"))
                except (TypeError, ValueError):
                    continue
                text = str(item.get("evidence", "")).strip()
                if page in valid_pages and text:
                    evidences.append(Evidence(page, text))
        if not evidences:
            raise ValueError("模型输出没有可追溯的 evidences")
        return OutputResponse(answer=answer, reasoning=reasoning, evidences=evidences)
