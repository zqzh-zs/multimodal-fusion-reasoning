# 多页图像内容抽取与判定

按 PRD 实现的可运行基线：PDF 摄入、OCR 文本层、材料结构化、页级混合检索、任务规划、VLM 字段判定、规则校验、证据生成与复核。

运行环境：Python 3.9+。Python 3.10+ 可获得更好的类型标注支持，但不是必需条件。

## 运行

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# 在 .env 中填写兼容 OpenAI Chat Completions 的多模态 API 配置
.venv/bin/python main.py --input demo/request.json
```

输入为单题 JSON：`{"pdf":"/absolute/path/to/file.pdf","question":"..."}`。输出会写入标准输出，也可以使用 `--output result.json` 保存。相对 PDF 路径按输入 JSON 所在目录解析。

模型/API 适配、提示词和本地模型位置均在 [`model/`](model/README.md)；默认只要求一个具备图像输入能力、支持 JSON 输出的 OpenAI 兼容 VLM 接口。系统不会自动下载或训练模型。

```bash
.venv/bin/python main.py --input demo/request.json --work-dir .cache --debug
```

`--debug` 会将页级 OCR、检索分数、规划结果、原始 VLM 结构化结果保存在工作目录，方便校准提示词和规则。

扫描 PDF 可加 `--paddle-ocr` 启用 PaddleOCR；未安装该可选依赖时，系统仍会由 VLM 缩略页材料识别和页面视觉判定完成闭环。

```bash
pip install -r requirements-optional.txt
python3 main.py --input demo/request.json --paddle-ocr --top-k 3 --debug
```

`requirements-optional.txt` 只安装 OCR；Docling、YOLO、BGE/ColQwen 等重型运行时按实际部署方案单独启用，权重目录和接口见 `model/`。

若 PaddleOCR 报 `Engine 'paddle_static' is unavailable`，说明只安装了 OCR 包而缺少推理运行时，执行 `python3 -m pip install -r requirements-optional.txt` 后再运行。

启用 PP-StructureV3 版面和表格解析：

```bash
python3 main.py --input demo/request.json --layout-engine ppstructure --top-k 3 --debug
```

首次启用会自动下载版面与表格模型。为控制 CPU、内存与时间，程序先用轻量解析检索全页，再只对 Top-K 候选页运行 PP-StructureV3；解析结果写入 `debug.json` 的页面 `layout_regions` 与 `tables`。
PaddleOCR 3.x 还需要 PaddleX OCR 扩展，统一执行 `python3 -m pip install -r requirements-optional.txt` 即可安装。
PP-StructureV3 的页级结果会缓存为同目录的 `.ppstructure.json` 文件；重试同一 PDF 时不会重复解析。结构化题才会将截断后的表格摘要送入 VLM，普通签名/盖章题不会携带大表格内容。

候选页较多时，页面判定默认每批发送 3 页，避免高分辨率图像请求过大；可用 `--inspection-batch-size 2` 进一步降低单次请求体积。

首次运行扫描 PDF 时，系统会对缩略页分批做材料识别和视觉检索，因此可能需要一两分钟。模型响应默认缓存在 `.cache/document_reasoning/model_responses/`；相同 PDF、问题和模型版本再次运行会复用缓存。`--no-visual-rerank` 可关闭视觉检索以节省调用，但扫描件的页码定位准确率会下降。

命令行会实时显示处理阶段。若单次 API 长时间无响应，可缩短等待和关闭重试：

```bash
python3 main.py --input demo/request.json --top-k 3 --debug --request-timeout 60 --max-retries 0
```

## 目录

- `multimodal_reasoning/`: 与 PRD 阶段对应的业务流水线。
- `model/`: API 客户端、模型配置、提示词以及本地权重预留目录。
- `tests/`: 不需 API 的规则、输入输出和检索测试。

## PRD 增强模块

- BM25、可选 Embedding API、VLM 视觉页级重排通过 RRF 融合。
- Agent 记录每次检索工具调用与候选页来源；规则引擎独立核算占位、日期、应填/实填/缺失。
- 履历题提供同职位相邻区间合并；检测器和版面/表格解析保留可替换接口。

## 回归评测

```bash
python3 evaluate.py --questions demo/question.json --ids Q01 --top-k 3 --output evaluation-q01.json
python3 evaluate.py --questions demo/question.json --top-k 5 --output evaluation-all.json
```

报告包含答案词元相似度、证据页码精确率/召回率和证据充分性。它用于版本间回归比较；最终隐藏集效果仍以官方评测为准。
评测脚本会实时显示当前题号和处理阶段；建议先用 `--ids Q01` 验证单题，再跑完整题集。
