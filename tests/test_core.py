from multimodal_reasoning.evaluation import score_prediction
from multimodal_reasoning.detectors import ElementDetectorClient
from multimodal_reasoning.evidence import EvidenceVerifier
from multimodal_reasoning.layout import BasicLayoutParser, create_layout_parser
from model.embedding_client import OpenAIEmbeddingClient
from multimodal_reasoning.planning import QuestionPlanner
from multimodal_reasoning.pipeline import DocumentReasoningPipeline
from multimodal_reasoning.retrieval import HybridRetriever
from multimodal_reasoning.resume import normalize_resume_entries
from multimodal_reasoning.rules import OutputValidator, RuleEngine
from multimodal_reasoning.schemas import PageDocument
from multimodal_reasoning.schemas import Evidence
from multimodal_reasoning.structuring import MaterialStructurer


def test_structuring_uses_quoted_material_name():
    page = PageDocument(1, "page.png", "《接受证据清单》\n提交人")
    materials = MaterialStructurer().structure([page])
    assert materials[0].material_name == "《接受证据清单》"
    assert page.material_name == "《接受证据清单》"


def test_retrieval_boosts_requested_material():
    pages = [
        PageDocument(1, "a.png", "签名", material_name="《A审批表》"),
        PageDocument(2, "b.png", "签名", material_name="《B审批表》"),
    ]
    hits = HybridRetriever(pages).retrieve("签名", "《B审批表》", top_k=1)
    assert hits[0].page_no == 2


def test_validator_rejects_non_candidate_page():
    payload = {"answer": "完成", "reasoning": "", "evidences": [{"page": 9, "evidence": "x"}, {"page": 3, "evidence": "y"}]}
    output = OutputValidator().normalize(payload, {3})
    assert [item.page for item in output.evidences] == [3]


def test_rrf_promotes_visual_page_for_scanned_document():
    pages = [PageDocument(index, f"{index}.png", material_name=f"《第{index}页》") for index in range(1, 4)]
    hits = HybridRetriever(pages).retrieve("签名", top_k=1, visual_ranking=[3, 2, 1])
    assert hits[0].page_no == 3


def test_rule_engine_does_not_count_printed_placeholder():
    audit = RuleEngine().audit(
        "请核验盖章完整性",
        {"task_type": "completeness", "fields": ["县综改办审批意见"]},
        {"findings": [{"field": "县综改办审批意见", "status": "present", "printed_placeholder": True, "page": 4}]},
    )
    assert audit["actual_count"] == 0
    assert audit["missing_fields"] == ["县综改办审批意见"]


def test_resume_normalizer_merges_adjacent_periods_only():
    resume = normalize_resume_entries([
        {"position": "办公室主任", "time_range": "1999.04—2000.01"},
        {"position": "办公室主任", "time_range": "2000.01—2002.12"},
        {"position": "副县长", "time_range": "2003.02—2006.11"},
    ])
    assert {item["position"] for item in resume} == {"办公室主任", "副县长"}
    assert any(item["time_range"] == "1999.04—2002.12" for item in resume)


def test_cross_material_rule_compares_dates():
    audit = RuleEngine().audit(
        "初核处置审批表时间晚于初步核实报告时间吗？",
        {"task_type": "cross_document", "fields": []},
        {"findings": [
            {"page": 1, "field": "审批时间", "actual_value": "2026年4月21日"},
            {"page": 2, "field": "报告时间", "actual_value": "2026年4月20日"},
        ]},
    )
    assert audit["comparisons"][-1]["comparison"] == "later_than"


def test_evaluation_scores_evidence_pages():
    metrics = score_prediction(
        {"answer": "日期完整", "evidences": [{"page": 2, "evidence": "x"}]},
        {"answer": "日期完整", "evidences": [{"page": 2, "evidence": "y"}]},
    )
    assert metrics["answer_similarity"] == 1.0
    assert metrics["evidence_page_recall"] == 1.0


def test_planner_fallback_collects_all_material_names():
    class Unavailable:
        configured = False

    plan = QuestionPlanner(Unavailable()).plan("比较《材料A》与《材料B》的日期")
    assert plan["material_names"] == ["《材料A》", "《材料B》"]


def test_evidence_verifier_keeps_conservative_replacement():
    class VerifierModel:
        configured = True

        def complete(self, *args, **kwargs):
            return '{"results":[{"page":1,"verified":false,"replacement":"《材料》中签字栏为：可见手写签名。"}]}'

    page = PageDocument(1, "tests/test_core.py", material_name="《材料》")
    result = EvidenceVerifier(VerifierModel()).verify([Evidence(1, "过强表述")], [page])
    assert result[0].evidence == "《材料》中签字栏为：可见手写签名。"


def test_rule_engine_expands_overly_short_completeness_answer():
    answer = RuleEngine().enrich_answer(
        "是",
        "三个签名栏位是否均有签名？",
        {
            "task_type": "completeness",
            "expected_count": 3,
            "actual_count": 3,
            "missing_fields": [],
            "field_statuses": [{"field": "项目单位意见"}, {"field": "投资办意见"}, {"field": "投资委审批意见"}],
        },
    )
    assert "应签3处，实签3处，缺0处" in answer


def test_handwritten_value_overrides_incorrect_placeholder_flag():
    audit = RuleEngine().audit(
        "签名是否完整？",
        {"task_type": "completeness", "fields": ["项目单位意见"]},
        {"findings": [{"field": "项目单位意见", "status": "present", "actual_value": "周XX", "printed_placeholder": True, "page": 4}]},
    )
    assert audit["actual_count"] == 1


def test_evidence_verifier_matches_distinct_results_on_same_page():
    class VerifierModel:
        configured = True

        def complete(self, *args, **kwargs):
            return '''{"results":[
              {"page":1,"evidence":"字段A","verified":false,"replacement":"替代A"},
              {"page":1,"evidence":"字段B","verified":false,"replacement":"替代B"}
            ]}'''

    page = PageDocument(1, "tests/test_core.py", material_name="《材料》")
    result = EvidenceVerifier(VerifierModel()).verify([Evidence(1, "字段A"), Evidence(1, "字段B")], [page])
    assert [item.evidence for item in result] == ["替代A", "替代B"]


def test_basic_layout_parser_extracts_text_table():
    page = PageDocument(1, "page.png", "姓名|职务\n刘凯|主任")
    BasicLayoutParser().enrich([page])
    assert page.tables == ["姓名|职务\n刘凯|主任"]
    assert create_layout_parser("basic").__class__ is BasicLayoutParser


def test_table_summary_limits_prompt_payload():
    summary = DocumentReasoningPipeline._table_summary(["a" * 2000, "b" * 2000], per_table_limit=10)
    assert summary == "a" * 10 + "\n---\n" + "b" * 10


def test_planner_forces_date_task_type_from_question():
    class PlannedAsCompleteness:
        configured = True

        def complete(self, *args, **kwargs):
            return '{"task_type":"completeness","material_name":"","material_names":[],"fields":["提交人日期"],"requirements":[],"search_query":"日期"}'

    plan = QuestionPlanner(PlannedAsCompleteness()).plan("请审查三个日期字段是否满足完整年月日格式要求")
    assert plan["task_type"] == "date_format"


def test_structured_inspection_uses_single_page_progressively():
    pipeline = DocumentReasoningPipeline.__new__(DocumentReasoningPipeline)
    pipeline.settings = type("Settings", (), {"inspection_batch_size": 3})()
    messages = []
    pipeline._progress = messages.append
    calls = []

    def inspect_batch(question, plan, pages, detections):
        calls.append(pages[0].page_no)
        return {
            "findings": [],
            "resume_entries": [{"position": "主任", "time_range": "2020.01—至今"}],
        }

    pipeline._inspect_batch = inspect_batch
    pages = [PageDocument(7, "a.png"), PageDocument(2, "b.png")]
    result = pipeline._inspect("抽取履历", {"task_type": "structured_extract"}, pages, [])
    assert calls == [7]
    assert result["resume_entries"]
    assert result["findings"][0]["page"] == 7


def test_structured_audit_accepts_resume_entries_as_complete():
    audit = RuleEngine().audit(
        "抽取刘凯履历",
        {"task_type": "structured_extract", "fields": ["职位名称", "任职时间段"]},
        {"findings": [{"page": 7, "field": "简历", "status": "present"}], "resume_entries": [{"position": "主任", "time_range": "2020.01—至今"}]},
    )
    assert audit["actual_count"] == 1
    assert audit["missing_fields"] == []


def test_structured_answer_has_name_and_split_positions():
    engine = RuleEngine()
    audit = {"normalized_resume": normalize_resume_entries([{"position": "通江县委办公室干事、秘书", "time_range": "1980.09—1993.11"}])}
    answer = engine.structured_answer("ignored", "抽取刘凯的任职履历", audit)
    payload = __import__("json").loads(answer)
    assert payload["name"] == "刘凯"
    assert [item["position"] for item in payload["resume"]] == ["通江县委办公室干事", "通江县委办公室秘书"]


def test_resume_normalizer_repairs_dropped_county_character_in_county_mayor_title():
    resume = normalize_resume_entries([{"position": "南江县长", "time_range": "2009.01—2011.10"}])
    assert resume == [{"position": "南江县县长", "time_range": "2009.01—2011.10"}]


def test_embedding_client_batches_requests():
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"data":[{"index":0,"embedding":[1.0]}]}'

    class BatchClient(OpenAIEmbeddingClient):
        def _embed_batch(self, texts):
            return [[float(len(text))] for text in texts]

    client = BatchClient("url", "key", "model", batch_size=2)
    assert client.embed(["a", "bb", "ccc", "dddd", "eeeee"]) == [[1.0], [2.0], [3.0], [4.0], [5.0]]


def test_local_detector_serializes_yolo_boxes(tmp_path):
    class Boxes:
        xyxy = type("Values", (), {"tolist": lambda self: [[1, 2, 30, 40]]})()
        conf = type("Values", (), {"tolist": lambda self: [0.91]})()
        cls = type("Values", (), {"tolist": lambda self: [0]})()

    class Result:
        boxes = Boxes()
        names = {0: "seal"}

    class FakeModel:
        names = {0: "seal"}

        def predict(self, **kwargs):
            assert kwargs["conf"] == 0.35
            return [Result()]

    model_path = tmp_path / "weights.pt"
    model_path.write_bytes(b"placeholder")
    client = ElementDetectorClient(model_path=str(model_path))
    client._model = FakeModel()
    detections = client.detect([PageDocument(4, "unused.png")])
    assert client.last_status == "local"
    assert detections == [{
        "page": 4,
        "label": "seal",
        "bbox": [1.0, 2.0, 30.0, 40.0],
        "score": 0.91,
        "source": "local_yolo",
    }]
