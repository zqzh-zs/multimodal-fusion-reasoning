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

可将 Qwen2.5-VL、ColQwen2/BGE、YOLO/RT-DETR 权重分别放在 `weights/vlm/`、`weights/retriever/`、`weights/detector/`。它们的运行时适配器在 `local_adapters.py` 中预留；启用前需要安装对应推理框架并实现该适配器。当前默认 API 路线可直接端到端运行，避免大权重下载和环境耦合。

可选 API：配置 `EMBEDDING_*` 后启用 OpenAI 兼容 `/embeddings` 稠密文本检索；配置 `ELEMENT_DETECTOR_URL` 后调用自建的 YOLO/RT-DETR 检测服务。二者均不是主流程的必需项。

`model/config.example.yaml` 是部署清单，不承载密钥。
