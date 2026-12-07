# qwen4-35b-a3b-ocr

本地 **Qwen4-35B-A3B + PP-OCRv6 + HunyuanOCR** 商业险识别服务。
从当前商业险生产方案抽取，提供图片/PDF上传页面、异步识别接口，以及单保单命令行入口。

默认启用 `direct24` 独立首读与 `three_model_verification_quick` 校验，包含局部补读、
角色与原文证据约束、原色印章复核、混元重复输出检测及异常降级。MTP继续关闭，需在模型服务端维持此配置。

## 运行依赖

- Python 3.12（生产依赖版本见 `requirements.txt`）。
- 三个已运行的模型服务；本仓库调用模型接口，不包含模型权重或推理服务器。
- Node.js 24.12或更高版本，用于前端构建及前端测试；运行已构建页面的后端不需要Node。

`config/models.example.yaml` 提供现有内网地址：35B在170服务器的4407端口，
PP-OCR在160服务器的8280端口，混元在160服务器的4406端口。
地址可按实际部署修改。现有混元服务通过 `HUNYUAN_OCR_API_KEY` 环境变量读取密钥，
请在运行前配置，或在已忽略的 `config/models.local.yaml` 中设置 `api_key`。

## 启动

在仓库根目录执行（Windows PowerShell）；以下 `python` 应指向Python 3.12解释器：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
Copy-Item config/models.example.yaml config/models.local.yaml
$env:HUNYUAN_OCR_API_KEY='填写混元服务密钥'
npm --prefix frontend ci
npm --prefix frontend run build
.venv/Scripts/python.exe scripts/serve.py --port 8101
```

Linux使用 `.venv/bin/python`，复制配置使用 `cp`；其余步骤相同。
打开 `http://127.0.0.1:8101/`；接口文档位于 `/api-docs`，健康检查位于 `/api/health`。
若需从其他电脑访问，可增加 `--host 0.0.0.0`。

前端开发：先启动后端，再执行 `npm --prefix frontend run dev`。
Vite默认将 `/api` 转发至本机8101端口。

## 命令行识别

```powershell
.venv/Scripts/python.exe scripts/recognize.py "D:/samples/policy.pdf"
.venv/Scripts/python.exe scripts/recognize.py "page1.png" "page2.jpg" --output-root data/manual
```

一次请求对应同一份保单，默认最多5页、20MB。多份保单应分别请求。
运行目录保留 `initial.qwen.json`、`initial.business_result.json`、`business_result.json`、
`verification.metrics.json`、原始模型响应和证据记录。
CLI退出码0表示流程已提交；仍应检查 `output_status` 和各字段复核状态。

## API

提交：`POST /api/v1/ocr/sessions`，使用 `multipart/form-data` 上传 `files`。
`document` 默认 `commercial_insurance`，`execution_mode` 默认 `three_model_verification_quick`。
返回会话 `id` 后，轮询 `GET /api/v1/ocr/sessions/{id}`；结果通过
`GET /api/v1/ocr/sessions/{id}/downloads/result` 下载。
本接口接收上传文件；35B自身的OpenAI兼容接口是另一层服务，不要混用请求协议。

## 流程与核心代码

![商业险识别全流程](docs/workflow.png)

| 文件 | 作用 |
| --- | --- |
| `backend/harness_ocr/three_model_verification.py` | 三路首读、逐字段核验、原文候选与局部补读 |
| `backend/harness_ocr/commercial_primary.py` | 24项首读、保单范围选择、保留未验证候选 |
| `backend/harness_ocr/verification_*.py` | 引用、标签、行列、格式、语义及最终回写约束 |
| `backend/harness_ocr/reader_repetition.py` | 混元流式重复输出保护 |
| `backend/harness_ocr/local_capacity.py` | 本地单并发容量与上下文预算 |
| `backend/harness_ocr/visual_review.py` | 原色印章与特别约定范围处理 |
| `config/field_schemas/commercial_insurance.json` | 商业险字段定义与语义约束 |
| `config/commercial_direct24_prompt.json` | 固定首读提示词 |
| `config/settings.json` | 默认本地35B组合参数 |

独立来源和可回查原文决定是否自动确认。同模型多次调用不增加独立证据数量。
证据不足保留待复核；`complete`表示来源调用完整，不代表所有字段正确。
通用协议、Schema和测试保留了少量其他材料的内部类型依赖，但服务只开放商业险入口。
原Python包名 `harness_ocr` 保留以维持导入兼容，运行不依赖Harness、MCP或旧主项目。

## 验证

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -m pytest -q
npm --prefix frontend test
npm --prefix frontend run build
```

自动回归使用合成数据与模拟模型响应，不请求真实模型。泛化校验测试显式使用
`backend/tests/fixtures/verification_standard.json`；商业险入口与首读集成测试使用仓库默认新方案配置。
独立运行与来源说明见 [抽取记录](docs/EXTRACTION.md)，已执行的检查见 [验证记录](docs/VALIDATION.md)。

私有配置 `config/models.local.yaml`、上传材料、历史会话、评测标准答案和构建产物均不提交Git。
本次仓库抽取不会更新现有服务器服务。
