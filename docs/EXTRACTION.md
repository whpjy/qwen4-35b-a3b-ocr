# 抽取记录

- 日期：2026-12-07（Asia/Shanghai）。
- 来源：`huitong_ocr_extract/integrations/harness-ocr`。
- 来源提交：`5651a7983b004a2247ff58f85f87d5546e1ac16a`。
- 默认方案：本地Qwen4-35B-A3B + PP-OCRv6 + HunyuanOCR；快速校验；混元重复输出保护。

核心识别、证据约束和视觉复核文件保留源码内容、统一LF换行，生产默认参数来自
`settings.commercial.local35b.json`。改动仅集中在独立服务入口、启动默认值、
模型配置示例、前端入口与测试依赖；逐文件来源和哈希见 `source-manifest.json`。

服务移除了旧API路由与旧执行模式，前端移除了旧工作台入口。
`runner.py`、`controller_proxy.py`、`mcp_server.py`、旧 `api.py` 和Agent运行时不包含在仓库中。
共享协议及Schema保留其内部依赖，避免抽取时改写识别算法。
`HARNESS_OCR_CONFIG` 和 `HARNESS_OCR_SETTINGS` 环境变量名称保留兼容，可指定仓库外私有配置。

自动测试以合成数据验证核心流程、精确引用、候选选择、异常降级、重复输出、角色约束、
本地容量和商业险接口。已有测试中对旧 `runner.prepare` 的引用替换为同一生产使用的
`preparation.prepare`；旧Agent测试没有带入。新仓库并未重新运行50份或全量真实业务准确率评测。

原仓库上传数据、私有配置、密钥、标准答案、历史报告及Git历史未复制。
默认YAML仅含公开于本次项目上下文的内网服务地址，不包含鉴权信息。
当前三路内网服务均配置为无需API密钥；混元识别接口已实测在不带Authorization时返回HTTP 200。
本次创建本地独立Git仓库；没有创建或推送远程仓库，也没有更改线上服务。
