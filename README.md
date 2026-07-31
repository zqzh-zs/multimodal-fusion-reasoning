# 多页图像内容抽取与判定

面向扫描 PDF 的多模态文档审查系统。系统根据自然语言问题，在多页材料中定位相关页面，识别签名、印章、捺印、日期、意见和表格内容，按规则生成结论，并返回可追溯的页码证据。

## 已实现能力

- PDF 多页渲染和页级信息管理。
- PDF 文本层读取；扫描件可选用 PaddleOCR。
- VLM 辅助识别材料标题和材料类型。
- BM25 文本检索、可选文本向量检索和 VLM 视觉页级重排。
- 任务规划和候选页选择，支持完整性、数量、日期格式、结构化抽取和跨材料问题。
- PP-StructureV3 版面与表格解析。
- 本地 YOLO 印章候选检测。
- VLM 对 YOLO 检测框进行语义复核，并区分真实印章、手写签名和预印占位文字。
- 规则审计：应填、实填、缺失、日期年月日完整性、预印占位不计入。
- 履历结构化抽取、相邻任职区间合并和跨材料时间比较。
- 证据页码校验、证据复核和重复证据去重。
- JSON 输入输出、调试文件和样例回归评测。

## 工作流程

```text
输入 PDF + 自然语言问题
        |
        v
PDF 渲染与文本/OCR 提取
        |
        v
材料标题识别与材料页范围整理
        |
        v
BM25 + 文本向量 + VLM 视觉重排
        |
        v
候选页上的 YOLO 印章检测
        |
        v
VLM 页面判定与字段抽取
        |
        v
规则审计与结论汇总
        |
        v
证据页码和内容复核
        |
        v
answer + reasoning + evidences
```

YOLO 只提供候选框和置信度，不直接决定最终结论。最终事实由 VLM 结合页面图像、检测框和预印占位规则确认。YOLO 模型无法加载或推理失败时，系统自动回退到 VLM 页面判定。

## 环境要求

- Python 3.9 或更高版本。
- 一个支持图像输入和 JSON 输出的 OpenAI 兼容 VLM API。
- 本地印章检测需要 `ultralytics` 和 PyTorch。
- PaddleOCR/PP-StructureV3 为版面和表格解析依赖。

## 安装

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-optional.txt
```

如果只运行 VLM 主流程，安装 `requirements.txt` 即可。启用本地 YOLO 或 PP-StructureV3 时，使用 `requirements-optional.txt`。

## API 配置

复制配置模板：

```bash
cp .env.example .env
```

在 `.env` 中填写实际 API 配置，不要将 `.env` 提交到代码仓库：

```dotenv
VLM_BASE_URL=https://your-openai-compatible-host/v1
VLM_API_KEY=your-vlm-api-key
VLM_MODEL=qwen3-vl-235b-a22b-thinking

# 可选：不填写时使用 VLM 作为规划和汇总模型
LLM_BASE_URL=
LLM_API_KEY=
LLM_MODEL=

# 可选：启用文本稠密检索
EMBEDDING_BASE_URL=https://your-openai-compatible-host/v1
EMBEDDING_API_KEY=your-embedding-api-key
EMBEDDING_MODEL=text-embedding-v4
```

VLM API 需要兼容：

```text
POST {VLM_BASE_URL}/chat/completions
```

并支持 `image_url` 图片消息。Embedding API 需要兼容：

```text
POST {EMBEDDING_BASE_URL}/embeddings
```

## 本地 YOLO 印章检测

当前主流程会自动查找：

```text
model/weights/detector/document-elements.pt
```

也可以在 `.env` 中调整：

```dotenv
ELEMENT_DETECTOR_MODEL=model/weights/detector/document-elements.pt
ELEMENT_DETECTOR_CONF=0.35
ELEMENT_DETECTOR_IMGSZ=960
# 留空时自动选择 mps、CUDA 或 cpu
ELEMENT_DETECTOR_DEVICE=
```

如果配置了 `ELEMENT_DETECTOR_URL`，系统优先调用该 HTTP 检测接口：

```dotenv
ELEMENT_DETECTOR_URL=http://127.0.0.1:8001/detect
```

HTTP 接口输入输出格式：

```json
{
  "pages": [
    {"page": 4, "image_base64": "..."}
  ]
}
```

```json
{
  "detections": [
    {
      "page": 4,
      "label": "seal",
      "bbox": [100, 200, 400, 500],
      "score": 0.93
    }
  ]
}
```

## 印章检测数据集

印章检测模型使用 **DocBank Document Enhancement Dataset** 中准备的公开数据样本训练，数据目录为：

```text
seal-10000-1/
seal-10000-2/
doc_img/
```

其中 `seal-10000-1` 和 `seal-10000-2` 提供印章图像，`doc_img` 提供空白文档负样本。项目通过以下脚本将源数据整理为 YOLO 格式，并按文档组划分训练集、验证集和测试集：

```bash
python3 scripts/prepare_balanced_seal_dataset.py \
  --seal-source seal-10000-1 \
  --seal-source seal-10000-2 \
  --blank-source doc_img \
  --output data/seal_yolo_10k_portable
```

当前首期检测类别为：

```yaml
names:
  0: seal
```

训练使用 YOLO11s 基座：

```bash
python3 scripts/train_seal_detector.py \
  --data data/seal_yolo_10k_portable/data.yaml \
  --epochs 15 \
  --imgsz 960 \
  --batch 16 \
  --device 0
```

训练完成后，最佳权重发布到：

```text
model/weights/detector/document-elements.pt
```

完整图片和标签数据集不提交到 GitHub。仓库只保留数据配置、准备报告和处理/训练脚本，便于在遵守 DocBank Document Enhancement Dataset 上游许可证的前提下重新准备数据。使用数据集时应自行核对上游来源、许可证和再分发要求；不得将包含敏感信息的原始文档上传到公共仓库。

## 单题运行

输入文件格式：

```json
{
  "pdf": "demo/documents/dataset.pdf",
  "question": "三个签字栏位是否均有签名？"
}
```

运行：

```bash
.venv/bin/python main.py \
  --input demo/request.json \
  --top-k 3 \
  --debug \
  --request-timeout 120 \
  --max-retries 0
```

输出格式：

```json
{
  "answer": "签名栏位完整。应签3处，实签3处，缺0处；项目单位意见、投资办意见、投资委审批意见均已完成。",
  "reasoning": "三个需签字栏位均有手写签名且日期完整，无缺失字段",
  "evidences": [
    {
      "page": 4,
      "evidence": "《六安市城市建设项目任务审批表》中项目单位意见为：可见手写签名。"
    }
  ]
}
```

`--output result.json` 可以将结果同时保存到指定文件。相对 PDF 路径按输入 JSON 文件所在目录解析。

## 版面与表格解析

启用 PP-StructureV3：

```bash
.venv/bin/python main.py \
  --input demo/request.json \
  --layout-engine ppstructure \
  --top-k 3 \
  --debug \
  --request-timeout 120 \
  --max-retries 0
```

系统先完成全页轻量解析和检索，再对候选页运行 PP-StructureV3，以控制模型加载和推理成本。版面区域和表格结果会写入调试目录，解析结果会缓存为 `.ppstructure.json`。

扫描 PDF 也可以单独启用 PaddleOCR：

```bash
.venv/bin/python main.py \
  --input demo/request.json \
  --paddle-ocr \
  --top-k 3 \
  --debug
```

## 调试产物

使用 `--debug` 后，默认在以下目录生成中间结果：

```text
.cache/document_reasoning/<pdf-name>/
├── pages/
│   ├── page-0001.png
│   ├── pages.json
│   └── *.ppstructure.json
├── retrieval-*.jpg
├── debug.json
└── model_responses/
```

`debug.json` 包含：

- 页级 OCR 和材料信息；
- 材料结构化结果；
- 任务规划结果；
- 检索候选页和 RRF 过程；
- YOLO 检测状态、类别、框和置信度；
- VLM 字段发现；
- 规则审计；
- 证据复核结果；
- 最终输出。

模型响应默认缓存到 `model_responses/`。重复运行相同 PDF、问题和模型版本时会复用缓存。需要强制重新请求时增加：

```bash
--no-response-cache
```

## 运行参数

| 参数 | 说明 |
|---|---|
| `--input` | 必填，单题 JSON 文件 |
| `--output` | 可选，输出 JSON 文件 |
| `--work-dir` | 中间文件和缓存目录 |
| `--top-k` | 送入 VLM 判定的候选页数量 |
| `--dpi` | PDF 渲染 DPI，默认 220 |
| `--paddle-ocr` | 启用 PaddleOCR |
| `--layout-engine` | `basic` 或 `ppstructure` |
| `--inspection-batch-size` | VLM 单批判定页数 |
| `--no-visual-rerank` | 关闭 VLM 视觉重排 |
| `--no-response-cache` | 关闭模型响应缓存 |
| `--request-timeout` | 单次模型请求超时秒数 |
| `--max-retries` | 模型请求失败后的重试次数 |
| `--debug` | 保存完整中间结果 |

## 回归评测

评测脚本使用 `demo/question.json` 中的参考答案，输出答案相似度、证据页码精确率、证据页码召回率和证据充分性：

```bash
.venv/bin/python evaluate.py \
  --questions demo/question.json \
  --top-k 3 \
  --request-timeout 240 \
  --max-retries 0 \
  --output evaluation-top3.json
```

只评测指定问题：

```bash
.venv/bin/python evaluate.py \
  --questions demo/question.json \
  --ids Q03 Q04 Q05 \
  --top-k 3 \
  --request-timeout 240 \
  --max-retries 0 \
  --output evaluation-selected.json
```

本地规则和核心模块测试：

```bash
PYTHONPATH=. pytest -q
```

## 目录结构

```text
多模态融合推理/
├── main.py
├── evaluate.py
├── multimodal_reasoning/       # 业务流水线、检索、规则和证据复核
├── model/                      # API 客户端、提示词和模型权重
│   └── weights/
│       ├── base/yolo11s.pt
│       └── detector/document-elements.pt
├── demo/                       # 示例输入、问题和 PDF
├── data/                       # YOLO 数据集及配置
├── scripts/                    # 数据准备和 YOLO 训练脚本
└── tests/                      # 不依赖远程 API 的自动化测试
```

## 扩展接口

工程为后续能力保留了以下接口，不影响当前 API 主流程：

- `model/local_adapters.py`：本地 VLM、文本向量模型和视觉向量模型适配器。
- `ELEMENT_DETECTOR_URL`：外部 YOLO/RT-DETR 检测服务接口。
- `model/weights/retriever/`：ColQwen2、ColPali、BGE 等本地检索模型目录。
- `PP-StructureV3`：版面、表格和结构化解析引擎替换入口。

## 安全注意事项

- API Key 只放在本地 `.env`，不要提交到 Git 或写入 README。
- `.env` 已加入 `.gitignore`。
- 公开暴露过的 API Key 应在服务商控制台撤销并重新生成。
