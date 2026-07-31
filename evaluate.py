from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from multimodal_reasoning.config import Settings
from multimodal_reasoning.evaluation import score_prediction, summarize
from multimodal_reasoning.pipeline import DocumentReasoningPipeline
from multimodal_reasoning.schemas import InputRequest, resolve_pdf_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="样例集回归评测")
    parser.add_argument("--questions", default="demo/question.json", help="带参考答案的题集 JSON")
    parser.add_argument("--ids", nargs="*", help="仅评测指定 ID，例如 Q01 Q03")
    parser.add_argument("--output", default="evaluation-result.json", help="评测报告输出路径")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--request-timeout", type=int, default=120)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = Path(args.questions).resolve()
    dataset = json.loads(source.read_text(encoding="utf-8"))
    selected = set(args.ids or [])
    settings = Settings.from_env(Path.cwd())
    settings.top_k = max(1, args.top_k)
    settings.request_timeout_seconds = max(10, args.request_timeout)
    settings.max_retries = max(0, args.max_retries)
    settings.debug = args.debug
    current_id = {"value": "初始化"}
    settings.progress_callback = lambda message: print(
        f"[{datetime.now().strftime('%H:%M:%S')}] {current_id['value']}：{message}", flush=True
    )
    pipeline = DocumentReasoningPipeline(settings)
    rows: list[dict[str, object]] = []
    for question in dataset.get("questions", []):
        if selected and question.get("id") not in selected:
            continue
        started = time.monotonic()
        current_id["value"] = str(question.get("id", "未知题目"))
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {current_id['value']}：开始评测", flush=True)
        try:
            request = InputRequest(
                pdf=str(resolve_pdf_path(source, str(question["pdf_path"]))),
                question=str(question["question"]),
            )
            prediction = pipeline.run(request).to_dict()
            rows.append({
                "id": question.get("id"),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "metrics": score_prediction(question, prediction),
                "prediction": prediction,
            })
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] {current_id['value']}：完成，"
                f"耗时 {rows[-1]['elapsed_seconds']} 秒，指标 {rows[-1]['metrics']}",
                flush=True,
            )
        except Exception as error:
            rows.append({"id": question.get("id"), "elapsed_seconds": round(time.monotonic() - started, 2), "error": str(error)})
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {current_id['value']}：失败：{error}", flush=True)
    report = {"questions": rows, "summary": summarize(rows)}
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
