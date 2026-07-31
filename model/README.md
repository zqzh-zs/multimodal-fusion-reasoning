# 模型与 API 预留目录

本目录是模型相关资产的唯一入口，业务流水线不绑定某个厂商或权重。

- `client.py`: OpenAI Chat Completions 兼容的 VLM/LLM 客户端。
- `prompts/`: 固化的结构化提示词，提交时可追溯版本。
- `config.example.yaml`: 本地模型、检索模型和检测模型的部署位说明。
- `weights/`: 本地权重预留位置，已由 `.gitignore` 排除。

## API 模式（默认）

在项目根目录创建 `.env`，至少填写：

```dotenv
VLM_BASE_URL=https://your-provider.example/v1
VLM_API_KEY=your-key
VLM_MODEL=your-vision-model
```

端点必须兼容 `POST /chat/completions`，并支持图像 URL 的 `image_url` 消息内容。使用 OpenAI、Qwen 兼容服务、vLLM、OneAPI 等时只需替换环境变量，不改业务代码。

## 本地模型模式

可将 Qwen2.5-VL、ColQwen2/BGE、YOLO/RT-DETR 权重分别放在 `weights/vlm/`、`weights/retriever/`、`weights/detector/`。当前 YOLO 印章权重会由主流程自动加载（文件存在且安装了 `ultralytics` 时），检测框作为 VLM 的交叉核验提示；YOLO 加载失败时自动回退 VLM。ColQwen2/BGE 仍保留在 `local_adapters.py` 中作为后续本地检索扩展。

可选 API：配置 `EMBEDDING_*` 后启用 OpenAI 兼容 `/embeddings` 稠密文本检索；配置 `ELEMENT_DETECTOR_URL` 后调用自建的 YOLO/RT-DETR 检测服务（优先于本地 YOLO）。本地 YOLO 和 HTTP 检测器都不是主流程的必需项，失败时由 VLM 继续完成判定。

`model/config.example.yaml` 是部署清单，不承载密钥。
