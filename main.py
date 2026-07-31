from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from multimodal_reasoning.config import Settings
from multimodal_reasoning.pipeline import DocumentReasoningPipeline
from multimodal_reasoning.schemas import InputRequest, resolve_pdf_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多页图像内容抽取与判定")
    parser.add_argument("--input", required=True, help="单题 JSON 文件路径")
    parser.add_argument("--output", help="输出 JSON 文件路径，缺省时输出到标准输出")
    parser.add_argument("--work-dir", default=".cache/document_reasoning", help="渲染页图和调试信息目录")
    parser.add_argument("--top-k", type=int, default=5, help="送入 VLM 的候选页数")
    parser.add_argument("--dpi", type=int, default=220, help="PDF 渲染 DPI")
    parser.add_argument("--paddle-ocr", action="store_true", help="对无文本层扫描件启用 PaddleOCR（需另行安装）")
    parser.add_argument("--layout-engine", choices=["basic", "ppstructure"], default="basic", help="版面与表格解析引擎")
    parser.add_argument("--inspection-batch-size", type=int, default=3, help="单次送入 VLM 判定的候选页数")
    parser.add_argument("--no-visual-rerank", action="store_true", help="关闭 VLM 缩略页视觉检索，仅使用文本检索")
    parser.add_argument("--no-response-cache", action="store_true", help="不复用模型响应缓存")
    parser.add_argument("--request-timeout", type=int, default=90, help="单次模型请求超时秒数")
    parser.add_argument("--max-retries", type=int, default=1, help="单次模型请求失败后的重试次数")
    parser.add_argument("--debug", action="store_true", help="保存各阶段中间结果")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).resolve()
    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        request = InputRequest(pdf=str(resolve_pdf_path(input_path, str(raw["pdf"]))), question=str(raw["question"]))
        if not request.question.strip():
            raise ValueError("question 不能为空")
        settings = Settings.from_env(Path.cwd())
        settings.work_dir = Path(args.work_dir)
        settings.top_k = max(1, args.top_k)
        settings.dpi = max(72, args.dpi)
        settings.enable_paddle_ocr = args.paddle_ocr
        settings.layout_engine = args.layout_engine
        settings.inspection_batch_size = max(1, args.inspection_batch_size)
        settings.enable_visual_rerank = not args.no_visual_rerank
        settings.enable_response_cache = not args.no_response_cache
        settings.request_timeout_seconds = max(10, args.request_timeout)
        settings.max_retries = max(0, args.max_retries)
        settings.debug = args.debug
        settings.progress_callback = lambda message: print(
            f"[{datetime.now().strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True
        )
        result = DocumentReasoningPipeline(settings).run(request).to_dict()
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    except Exception as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
