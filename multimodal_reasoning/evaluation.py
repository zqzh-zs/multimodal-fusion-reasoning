from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any


STOP_TERMS = {"完整", "缺失", "信息", "区域", "日期", "字段", "要求", "存在", "可见", "同时", "其中", "因此", "对应"}


def score_prediction(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, float]:
    reference = str(expected.get("answer", ""))
    answer = str(actual.get("answer", ""))
    answer_score = answer_similarity(reference, answer)
    expected_pages = {int(item["page"]) for item in expected.get("evidences", []) if "page" in item}
    actual_pages = {int(item["page"]) for item in actual.get("evidences", []) if "page" in item}
    intersection = len(expected_pages & actual_pages)
    precision = intersection / len(actual_pages) if actual_pages else 0.0
    recall = intersection / len(expected_pages) if expected_pages else 1.0
    expected_count = len(expected.get("evidences", []))
    actual_count = len(actual.get("evidences", []))
    sufficiency = min(actual_count / expected_count, 1.0) if expected_count else 1.0
    return {
        "answer_similarity": round(answer_score, 4),
        "evidence_page_precision": round(precision, 4),
        "evidence_page_recall": round(recall, 4),
        "evidence_sufficiency": round(sufficiency, 4),
    }


def answer_similarity(reference: str, answer: str) -> float:
    try:
        left, right = json.loads(reference), json.loads(answer)
        if isinstance(left, dict) and isinstance(right, dict):
            return 1.0 if left == right else _token_f1(json.dumps(left, ensure_ascii=False), json.dumps(right, ensure_ascii=False))
    except (ValueError, TypeError):
        pass
    return _token_f1(reference, answer)


def _token_f1(left: str, right: str) -> float:
    if _compact(left) == _compact(right):
        return 1.0
    left_terms = [term for term in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9.]+", left) if term not in STOP_TERMS]
    right_terms = [term for term in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9.]+", right) if term not in STOP_TERMS]
    if not left_terms or not right_terms:
        return 0.0
    common = sum((Counter(left_terms) & Counter(right_terms)).values())
    precision, recall = common / len(right_terms), common / len(left_terms)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    metrics = ["answer_similarity", "evidence_page_precision", "evidence_page_recall", "evidence_sufficiency"]
    successful = [row["metrics"] for row in rows if "metrics" in row]
    return {
        metric: round(sum(float(row[metric]) for row in successful) / len(successful), 4) if successful else 0.0
        for metric in metrics
    }


def _compact(value: str) -> str:
    return re.sub(r"\s+", "", value).replace("，", ",").replace("。", "")
