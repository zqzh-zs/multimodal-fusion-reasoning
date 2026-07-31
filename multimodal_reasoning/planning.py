from __future__ import annotations

import re
from typing import Any

from .json_utils import request_json
from .prompts import PLANNING_PROMPT, SYSTEM_PROMPT


class QuestionPlanner:
    def __init__(self, model: Any):
        self.model = model

    def plan(self, question: str) -> dict[str, Any]:
        fallback = self._fallback(question)
        if not self.model.configured:
            return fallback
        try:
            result = request_json(self.model, SYSTEM_PROMPT, PLANNING_PROMPT.format(question=question))
            return {
                "task_type": self._task_type(question, str(result.get("task_type") or fallback["task_type"])),
                "material_name": str(result.get("material_name") or fallback["material_name"]),
                "material_names": self._string_list(result.get("material_names")) or fallback["material_names"],
                "fields": self._string_list(result.get("fields")) or fallback["fields"],
                "requirements": self._string_list(result.get("requirements")) or fallback["requirements"],
                "search_query": str(result.get("search_query") or fallback["search_query"]),
            }
        except Exception:
            # Planning is a convenience stage. Retrieval has a deterministic fallback.
            return fallback

    @staticmethod
    def _string_list(value: object) -> list[str]:
        return [str(item) for item in value] if isinstance(value, list) else []

    @staticmethod
    def _fallback(question: str) -> dict[str, Any]:
        names = [f"《{value}》" for value in re.findall(r"《([^》]+)》", question)]
        if "日期" in question and ("格式" in question or "年月日" in question):
            task_type = "date_format"
        elif any(word in question for word in ("履历", "抽取", "分别列出")):
            task_type = "structured_extract"
        elif any(word in question for word in ("比对", "早于", "晚于", "跨")):
            task_type = "cross_document"
        elif any(word in question for word in ("数量", "几处", "多少")):
            task_type = "count"
        else:
            task_type = "completeness"
        fields = re.findall(r"([\u4e00-\u9fff]{2,20}(?:区域|栏|意见|日期|确认))", question)
        return {
            "task_type": task_type,
            "material_name": names[0] if names else "",
            "material_names": list(dict.fromkeys(names)),
            "fields": list(dict.fromkeys(fields)),
            "requirements": ["仅依据页面事实输出证据"],
            "search_query": question,
        }

    @staticmethod
    def _task_type(question: str, model_type: str) -> str:
        """Question wording has precedence over occasional planner misclassification."""
        if any(word in question for word in ("履历", "任职", "职位", "分别列出")):
            return "structured_extract"
        if "日期" in question and any(word in question for word in ("年月日", "格式", "完整", "缺失")):
            return "date_format"
        if any(word in question for word in ("比对", "早于", "晚于", "之前", "之后")):
            return "cross_document"
        return model_type
