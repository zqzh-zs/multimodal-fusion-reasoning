from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from model import OpenAICompatibleClient, OpenAIEmbeddingClient

from .agent import DocumentAgent
from .config import Settings
from .detectors import ElementDetectorClient
from .evidence import EvidenceVerifier
from .ingestion import PDFIngestor
from .json_utils import request_json
from .material_classifier import MaterialClassifier
from .layout import BasicLayoutParser, create_layout_parser
from .planning import QuestionPlanner
from .prompts import INSPECTION_PROMPT, SYNTHESIS_PROMPT, SYSTEM_PROMPT
from .retrieval import DenseTextRetriever, HybridRetriever
from .rules import OutputValidator, RuleEngine
from .schemas import Evidence, InputRequest, OutputResponse
from .structuring import MaterialStructurer
from .visual_retrieval import VisualPageReranker


class DocumentReasoningPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = OpenAICompatibleClient(
            settings.vlm_base_url,
            settings.vlm_api_key,
            settings.vlm_model,
            settings.request_timeout_seconds,
            cache_dir=settings.work_dir / "model_responses" if settings.enable_response_cache else None,
            max_retries=settings.max_retries,
        )
        self.reasoner = OpenAICompatibleClient(
            settings.llm_base_url or settings.vlm_base_url,
            settings.llm_api_key or settings.vlm_api_key,
            settings.llm_model or settings.vlm_model,
            settings.request_timeout_seconds,
            cache_dir=settings.work_dir / "model_responses" if settings.enable_response_cache else None,
            max_retries=settings.max_retries,
        )
        self.embedding_client = OpenAIEmbeddingClient(
            settings.embedding_base_url,
            settings.embedding_api_key,
            settings.embedding_model,
            settings.request_timeout_seconds,
        )
        self.ingestor = PDFIngestor(dpi=settings.dpi, enable_paddle_ocr=settings.enable_paddle_ocr)
        self.basic_layout_parser = BasicLayoutParser()
        self.layout_parser = create_layout_parser(settings.layout_engine)
        self.detector = ElementDetectorClient(
            endpoint=settings.detector_url,
            timeout=settings.request_timeout_seconds,
            model_path=settings.detector_model_path,
            confidence=settings.detector_confidence,
            imgsz=settings.detector_imgsz,
            device=settings.detector_device,
        )
        self.structurer = MaterialStructurer()
        self.material_classifier = MaterialClassifier(self.model)
        self.planner = QuestionPlanner(self.reasoner)
        self.verifier = EvidenceVerifier(self.model)
        self.visual_reranker = VisualPageReranker(self.model)
        self.rule_engine = RuleEngine()
        self.validator = OutputValidator()

    def run(self, request: InputRequest) -> OutputResponse:
        if not self.model.configured:
            # Ingestion can run without a model, but claiming a visual conclusion cannot.
            self.model.complete("", "")
        run_dir = self._run_directory(request.pdf)
        self._progress("开始渲染 PDF 页面")
        pages = self.ingestor.ingest(Path(request.pdf), run_dir / "pages")
        self._progress(f"PDF 渲染完成，共 {len(pages)} 页；开始基础版面解析")
        self.basic_layout_parser.enrich(pages, self._progress)
        self.material_classifier.classify(pages, run_dir / "pages", self._progress)
        self._progress("材料识别完成；开始问题规划")
        materials = self.structurer.structure(pages)
        plan = self.planner.plan(request.question)
        self._progress(f"问题规划完成，任务类型：{plan.get('task_type', 'other')}；开始检索")
        retriever = HybridRetriever(pages)
        agent = DocumentAgent(self.visual_reranker, DenseTextRetriever(pages, self.embedding_client))
        agent_run = agent.retrieve(
            request.question,
            plan,
            pages,
            retriever,
            run_dir / "pages",
            self.settings.top_k,
            self.settings.enable_visual_rerank,
            self._progress,
        )
        hits = agent_run.hits
        page_by_number = {page.page_no: page for page in pages}
        selected_pages = [page_by_number[hit.page_no] for hit in hits]
        if not selected_pages:
            raise RuntimeError("没有可供分析的候选页")
        if self.settings.layout_engine == "ppstructure":
            self._progress(f"检索完成；对 {len(selected_pages)} 张候选页运行 PP-StructureV3")
            self.layout_parser.enrich(selected_pages, self._progress)
        self._progress(f"检索完成，选中 PDF 第 {[page.page_no for page in selected_pages]} 页；开始要素判定")
        detections = self.detector.detect(selected_pages)
        if self.detector.last_status == "local":
            self._progress(f"YOLO 印章检测完成，共发现 {len(detections)} 个候选框；VLM 负责语义复核")
        elif self.detector.last_status == "fallback_vlm":
            self._progress("YOLO 检测器不可用，回退 VLM 视觉判定")
        inspection = self._inspect(request.question, plan, selected_pages, detections)
        self._progress("要素判定完成；开始规则审计和结论汇总")
        audit = self.rule_engine.audit(request.question, plan, inspection)
        output = self._synthesize(request.question, plan, inspection, audit, selected_pages)
        output.answer = self.rule_engine.structured_answer(output.answer, request.question, audit)
        output.answer = self.rule_engine.enrich_answer(output.answer, request.question, audit)
        self._ensure_structured_evidences(output, request.question, plan, audit, selected_pages)
        self._progress("结论汇总完成；开始证据复核")
        output.evidences = self.verifier.verify(output.evidences, selected_pages)
        if not output.evidences:
            raise RuntimeError("证据复核后没有保留可用证据")
        if self.settings.debug:
            self._write_debug(
                run_dir,
                pages,
                materials,
                plan,
                agent_run.to_dict(),
                inspection,
                audit,
                self.verifier.last_report,
                output,
                {
                    "status": self.detector.last_status,
                    "error": self.detector.last_error,
                    "detections": detections,
                },
            )
        self._progress("处理完成")
        return output

    def _progress(self, message: str) -> None:
        if self.settings.progress_callback:
            self.settings.progress_callback(message)

    def _inspect(self, question: str, plan: dict[str, Any], pages: list[Any], detections: list[dict[str, Any]]) -> dict[str, Any]:
        findings: list[dict[str, Any]] = []
        resume_entries: list[dict[str, Any]] = []
        is_structured_extract = plan.get("task_type") == "structured_extract"
        # Long-table/resume pages are expensive for thinking VLMs. Read the
        # highest-ranked page first and stop once it yields usable records.
        batch_size = 1 if is_structured_extract else self.settings.inspection_batch_size
        for start in range(0, len(pages), batch_size):
            batch = pages[start : start + batch_size]
            self._progress(f"页面判定：第 {start // batch_size + 1}/{(len(pages) + batch_size - 1) // batch_size} 批")
            payload = self._inspect_batch(question, plan, batch, detections)
            findings.extend(payload["findings"])
            batch_resume_entries = [item for item in payload.get("resume_entries", []) if isinstance(item, dict)]
            resume_entries.extend(batch_resume_entries)
            if is_structured_extract and batch_resume_entries:
                if not payload["findings"]:
                    findings.append(self._resume_finding(batch[0], len(batch_resume_entries)))
                self._progress(f"结构化抽取：第 {batch[0].page_no} 页已获得履历记录，停止扩展候选页")
                break
        if not findings:
            raise ValueError("页面判定没有返回候选页内的发现")
        return {"findings": findings, "resume_entries": resume_entries}

    @staticmethod
    def _resume_finding(page: Any, entry_count: int) -> dict[str, Any]:
        material = page.material_name or "该材料"
        return {
            "page": page.page_no,
            "material_name": material,
            "field": "简历",
            "status": "present",
            "actual_value": f"已抽取{entry_count}条任职履历记录",
            "printed_placeholder": False,
            "count": entry_count,
            "date_complete": None,
            "bbox": [],
            "evidence": f"{material}中简历栏为：已抽取{entry_count}条任职履历记录。",
        }

    def _inspect_batch(self, question: str, plan: dict[str, Any], pages: list[Any], detections: list[dict[str, Any]]) -> dict[str, Any]:
        include_tables = plan.get("task_type") == "structured_extract" or any(word in question for word in ("表格", "清单", "履历", "职位"))
        page_numbers = {page.page_no for page in pages}
        batch_detections = [item for item in detections if item.get("page") in page_numbers]
        labels = [
            f"第{page.page_no}页，材料：{page.material_name or '未知'}，"
            f"OCR 摘要：{page.ocr_text[:1200]}"
            + (f"，表格摘要：{self._table_summary(page.tables)}" if include_tables else "")
            for page in pages
        ]
        prompt = INSPECTION_PROMPT.format(
            question=question,
            plan=json.dumps(plan, ensure_ascii=False),
            detections=json.dumps(batch_detections, ensure_ascii=False),
            pages="\n".join(labels),
        )
        payload = request_json(self.model, SYSTEM_PROMPT, prompt, [page.image_path for page in pages])
        findings = payload.get("findings")
        if not isinstance(findings, list):
            raise ValueError("页面判定输出缺少 findings 列表")
        allowed = {page.page_no for page in pages}
        normalized: list[dict[str, Any]] = []
        for item in findings:
            if not isinstance(item, dict):
                continue
            try:
                page_no = int(item.get("page"))
            except (TypeError, ValueError):
                continue
            if page_no in allowed:
                item["page"] = page_no
                normalized.append(item)
        payload["findings"] = normalized
        return payload

    @staticmethod
    def _table_summary(tables: list[str], per_table_limit: int = 1200) -> str:
        return "\n---\n".join(table[:per_table_limit] for table in tables[:2])

    def _ensure_structured_evidences(self, output: OutputResponse, question: str, plan: dict[str, Any], audit: dict[str, Any], pages: list[Any]) -> None:
        if plan.get("task_type") != "structured_extract" or len(output.evidences) >= 2:
            return
        name = self.rule_engine.extract_subject_name(question)
        if not name:
            return
        resume_pages = audit.get("field_statuses", [{}])[0].get("pages", [])
        page_no = next((page for page in resume_pages if isinstance(page, int)), output.evidences[0].page if output.evidences else None)
        page = next((item for item in pages if item.page_no == page_no), None)
        if not page:
            return
        material = page.material_name or "该材料"
        output.evidences.insert(0, Evidence(page_no, f"{material}中姓名栏为：{name}。"))

    def _synthesize(self, question: str, plan: dict[str, Any], inspection: dict[str, Any], audit: dict[str, Any], pages: list[Any]) -> OutputResponse:
        prompt = SYNTHESIS_PROMPT.format(
            question=question,
            plan=json.dumps(plan, ensure_ascii=False),
            findings=json.dumps(inspection["findings"], ensure_ascii=False),
            audit=json.dumps(audit, ensure_ascii=False),
        )
        response = self.validator.normalize(request_json(self.reasoner, SYSTEM_PROMPT, prompt), {page.page_no for page in pages})
        return response

    def _run_directory(self, pdf: str) -> Path:
        stem = Path(pdf).stem.replace(" ", "_")
        path = self.settings.work_dir / stem
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _write_debug(run_dir: Path, pages: list[Any], materials: list[Any], plan: dict[str, Any], agent_run: dict[str, Any], inspection: dict[str, Any], audit: dict[str, Any], verification: dict[str, Any], output: OutputResponse, detector: dict[str, Any]) -> None:
        payload = {
            "pages": [
                {
                    "page_no": page.page_no,
                    "material_name": page.material_name,
                    "ocr_text": page.ocr_text,
                    "layout_regions": page.layout_regions,
                    "tables": page.tables,
                }
                for page in pages
            ],
            "materials": [asdict(item) for item in materials],
            "plan": plan,
            "agent": agent_run,
            "inspection": inspection,
            "rule_audit": audit,
            "evidence_verification": verification,
            "detector": detector,
            "output": output.to_dict(),
        }
        (run_dir / "debug.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
