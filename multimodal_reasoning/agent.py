from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .retrieval import DenseTextRetriever, HybridRetriever
from .schemas import PageDocument, RetrievalHit
from .visual_retrieval import VisualPageReranker


@dataclass
class AgentRun:
    hits: list[RetrievalHit]
    trace: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"hits": [asdict(hit) for hit in self.hits], "trace": self.trace}


class DocumentAgent:
    """Plan-and-execute coordinator with explicit retrieval tool calls.

    The VLM plans the task, while this component owns page provenance and the
    deterministic selection/recovery policy.
    """

    def __init__(self, visual_reranker: VisualPageReranker, dense_retriever: DenseTextRetriever | None = None):
        self.visual_reranker = visual_reranker
        self.dense_retriever = dense_retriever

    def retrieve(
        self,
        question: str,
        plan: dict[str, Any],
        pages: list[PageDocument],
        lexical: HybridRetriever,
        work_dir: Path,
        top_k: int,
        enable_visual_rerank: bool,
        progress_callback: Any = None,
    ) -> AgentRun:
        task_type = plan.get("task_type", "other")
        candidate_count = max(top_k, 7 if task_type in {"cross_document", "structured_extract"} else top_k)
        trace: list[dict[str, Any]] = []
        dense_scores: dict[int, float] = {}
        dense_error = ""
        if self.dense_retriever:
            try:
                dense_scores = self.dense_retriever.score(plan["search_query"])
            except Exception as error:
                dense_error = str(error)
        trace.append({"tool": "dense_text_retrieval", "enabled": bool(dense_scores), "scores": dense_scores, "error": dense_error})
        visual_ranking = []
        if enable_visual_rerank:
            visual_ranking = self.visual_reranker.rank(question, pages, work_dir, candidate_count, progress_callback)
        trace.append({"tool": "visual_page_retrieval", "pages": visual_ranking})
        hits = lexical.retrieve(
            plan["search_query"],
            plan.get("material_name"),
            candidate_count,
            dense_scores=dense_scores,
            visual_ranking=visual_ranking,
        )
        material_names = [str(name) for name in plan.get("material_names", []) if str(name).strip()]
        if task_type == "cross_document" and not material_names and plan.get("material_name"):
            material_names = [str(plan["material_name"])]
        coverage = self._cover_materials(material_names, lexical, plan["search_query"], hits)
        if coverage:
            existing = {hit.page_no for hit in hits}
            hits.extend(hit for hit in coverage if hit.page_no not in existing)
            trace.append({"tool": "cross_material_coverage", "materials": material_names, "added_pages": [hit.page_no for hit in coverage]})
        trace.append({"tool": "rrf_fusion", "pages": [hit.page_no for hit in hits]})
        return AgentRun(hits=hits, trace=trace)

    @staticmethod
    def _cover_materials(material_names: list[str], lexical: HybridRetriever, query: str, current: list[RetrievalHit]) -> list[RetrievalHit]:
        output: list[RetrievalHit] = []
        current_pages = {hit.page_no for hit in current}
        for name in material_names:
            normalized = name.replace("《", "").replace("》", "")
            candidates = [
                hit for hit in lexical.lexical_ranking(query, name)
                if normalized and normalized in hit.material_name and hit.page_no not in current_pages
            ]
            if candidates:
                output.append(candidates[0])
                current_pages.add(candidates[0].page_no)
        return output
