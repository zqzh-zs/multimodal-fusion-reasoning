from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

from .schemas import PageDocument, RetrievalHit


def tokenize(text: str) -> list[str]:
    chinese_terms = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_.-]+", text)
    tokens: list[str] = []
    for term in chinese_terms:
        tokens.append(term.lower())
        if len(term) > 2 and re.fullmatch(r"[\u4e00-\u9fff]+", term):
            tokens.extend(term[i : i + 2] for i in range(len(term) - 1))
    return tokens


class HybridRetriever:
    """BM25, optional dense retrieval, and reciprocal-rank fusion."""

    def __init__(self, pages: list[PageDocument]):
        self.pages = pages
        self.docs = [tokenize(f"{page.material_name or ''} {page.ocr_text}") for page in pages]
        self.doc_frequency = Counter(token for doc in self.docs for token in set(doc))
        self.avg_len = sum(map(len, self.docs)) / max(len(self.docs), 1)

    def lexical_ranking(self, query: str, material_name: str | None = None) -> list[RetrievalHit]:
        terms = tokenize(query)
        n_docs = len(self.docs)
        scored: list[RetrievalHit] = []
        for page, doc in zip(self.pages, self.docs):
            counts = Counter(doc)
            score = 0.0
            for term in terms:
                if not counts[term]:
                    continue
                idf = math.log(1 + (n_docs - self.doc_frequency[term] + 0.5) / (self.doc_frequency[term] + 0.5))
                score += idf * counts[term] * 2.0 / (counts[term] + 1.2 * (0.25 + 0.75 * len(doc) / max(self.avg_len, 1)))
            if material_name and material_name.replace("《", "").replace("》", "") in (page.material_name or ""):
                score += 10.0
            scored.append(RetrievalHit(page.page_no, score, material_name=page.material_name or "未知材料"))
        return sorted(scored, key=lambda hit: hit.score, reverse=True)

    def retrieve(
        self,
        query: str,
        material_name: str | None = None,
        top_k: int = 5,
        dense_scores: dict[int, float] | None = None,
        visual_ranking: list[int] | None = None,
    ) -> list[RetrievalHit]:
        lexical = self.lexical_ranking(query, material_name)
        rankings: list[list[int]] = [[item.page_no for item in lexical]]
        if dense_scores:
            rankings.append([page_no for page_no, _ in sorted(dense_scores.items(), key=lambda item: item[1], reverse=True)])
        if visual_ranking:
            # Scanned PDFs often have an empty OCR layer, so visual evidence
            # receives a higher fusion weight than an arbitrary lexical tie.
            rankings.extend([visual_ranking, visual_ranking])
        fused = reciprocal_rank_fusion(rankings)
        by_page = {item.page_no: item for item in lexical}
        ordered = sorted(fused, key=fused.get, reverse=True)
        return [
            RetrievalHit(
                page_no=page_no,
                score=fused[page_no],
                material_name=by_page[page_no].material_name,
                region_hint="视觉重排" if visual_ranking and page_no in visual_ranking else "文本检索",
            )
            for page_no in ordered[: min(top_k, len(ordered))]
        ]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, page_no in enumerate(ranking, start=1):
            scores[page_no] = scores.get(page_no, 0.0) + 1.0 / (k + rank)
    return scores


class EmbeddingClient(Protocol):
    @property
    def configured(self) -> bool: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class DenseTextRetriever:
    """Optional semantic retrieval backed by an embedding API or local BGE adapter."""

    def __init__(self, pages: list[PageDocument], client: EmbeddingClient | None = None):
        self.pages = pages
        self.client = client
        self._page_vectors: list[list[float]] | None = None

    def score(self, query: str) -> dict[int, float]:
        if not self.client or not self.client.configured:
            return {}
        texts = [f"{page.material_name or ''}\n{page.ocr_text}"[:6000] for page in self.pages]
        if self._page_vectors is None:
            self._page_vectors = self.client.embed(texts)
        query_vectors = self.client.embed([query])
        if not query_vectors or len(self._page_vectors) != len(self.pages):
            return {}
        return {
            page.page_no: cosine_similarity(query_vectors[0], vector)
            for page, vector in zip(self.pages, self._page_vectors)
        }


def cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0
