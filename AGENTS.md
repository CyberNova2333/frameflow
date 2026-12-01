# AGENTS.md —— FrameFlow 协作与维护约定

## 常用验证命令

```sh
# 1. 快速 CPU 单元测试（PyTorch GameFI / GameSR + Node 运行时加载器与节拍器）
make test

# 2. Intel Xe-LPG 无头 Edge 157 双后端数值对齐校验（需可用硬件 GPU / Vulkan）
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json .venv/bin/python scripts/verify_backends.py
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json .venv/bin/python scripts/verify_sr_backends.py
```

## 模型与架构边界

- **命名分层**：`FrameFlow` 为仓库、工作流与浏览器运行时系列总称；`GameFI`（`GameFI-Std` / `GameFI-Lite`）指光流插帧模型，`GameSR`（`GameSR-Std` / `GameSR-Lite`）指 2× 超分模型。Python 侧同时保留 `FrameFlowNet` / `FrameFlowLoss` 向后兼容别名（`GameFINet = FrameFlowNet`、`GameFILoss = FrameFlowLoss`）。
- **权重隔离红线**：仓库严禁提交二进制模型权重（`*.bin` / `*.pt` / `*.pth`）、`dist/`、`dist_sr/`、`checkpoints/`、`artifacts/` 或原始训练媒体；权重统一通过 `scripts/package_release.py` 附带五份许可合规文本与 `DATA_PROVENANCE.json` / `SHA256SUMS.txt` 发往 GitHub Release 或 CNB OCI。
- **许可与数据源边界**：所有训练媒体与公开数据源必须在 `ASSETS_LICENSES.md` 与 `DATA_PROVENANCE.json` 明确溯源；严禁引入非商业许可（如 `CC BY-NC`）或来源不明的模型权重及素材，运行时不从参考仓复制非兼容代码。
- **后端兼容约束**：WebGPU（Compute）与 WebGL2（`RGBA16F` + MRT）须与 PyTorch 参考导出保持 `>= 50 dB` PSNR 对齐；热路径不得出现同步 `mapAsync` 回读阻塞，不支持半浮点/浮点渲染目标的设备优雅报告不支持，不做 CPU/WASM 软推理兜底。

## 提交与签名约定

- 提交标题遵循 Conventional Commits：`type(scope): 中文描述`（允许 `feat`、`fix`、`docs`、`style`、`refactor`、`perf`、`test`、`build`、`ci`、`chore`、`revert`、`data`，不超过 100 字符）。
- 人类贡献者为 Git `Author`，AI 编程助手仅作为 `Co-authored-by` 尾注参与者（只写通用工具名，不写具体模型档位或版本）。
- 非初始提交使用人类维护者已配置的 SSH 签名密钥签名（`gpg.format=ssh`）。
- 请勿包含会话链接、内部凭据或未核实数据。

## Repo docs

`repo-docs/` is the living guide; start with [the reading path](repo-docs/README.md) and [the main walkthrough](repo-docs/walkthroughs/one-real-run.md).
This repo's `repo-docs/` guide is reader-facing Chinese documentation. When updating reader-facing guide pages, use `repo-docs-zh` when available; keep Chinese reader handles in the prose and preserve exact source identifiers for lookup.
Read current source, scripts and tests before treating the guide as implementation truth. Repo questions, behavior changes, user uncertainty, stable knowledge discovered in conversation, and knowledge about to be saved to memory trigger a foreground sync gate with `repo-docs` Sync mode when available (otherwise inspect the guide and source manually).
Choose `none`, `answer-only`, `foreground patch`, or `background sync`. Patch the smallest owning page before the final answer when a durable local gap would mislead; use background sync only with a real tracked handoff and no answer-critical gap. Do not rewrite docs for transient debug state.
Update the walkthrough for input/output or boundary changes and the code map for responsibility changes. Record meaningful guide changes and actual verification in `repo-docs/change-log.md` with `Synced through <sha>`; do not imply unrun tests passed.

文档站统一复用同作者仓库共享主题（蓝网格、纯享模式、`<DiagramFrame>` 与 `<ApiExplorer>` 组件，构建输出独立于模型与运行时仓库目录）。

## 项目简介与主页元数据 (`meta.json`)

- **项目名称**：FrameFlow · 跨浏览器 WebGPU/WebGL2 光流插帧与超分工作流套件
- **仓库地址**：`https://github.com/CyberNova2333/frameflow`
- **分类与主语言**：`media-engine` · `Python` / `JavaScript`
- **同步规则**：修改核心模型家族、预设规格或主要能力时，须同步检查并更新根目录 [`meta.json`](meta.json) 与中英文 README。

## 文档维护与发布边界 / Documentation publication boundary

- 本仓库文档源码为唯一维护源；统一文档站仅收集经批准的编译产物，不建立第二份 Markdown 源码。
- 仅对具有明确授权的原创文档内容适用 CC BY-SA 4.0 独立授权；具体范围见 `ASSETS_LICENSES.md` 与 `CONTRIBUTING.md`。不修改现有 AGPLv3 附加条款。
- 修复文档必须回到本项目；不得手工修改中央生成页面或未经授权跨仓提交。发布与域名切换遵循本项目现有分支和部署门禁。
- 记录来源提交、构建及许可校验结果；未获公开批准的内容不得进入公开产物。文档构建不能代替业务验收。

## 在线体验站

- 入口使用 frameflow.cbnv.me，文档仍在 docs.cbnv.me/frameflow/。独立手动 playground-pages.yml 构建公开体验站，固定模型 Release 归档的大小和 SHA-256，禁止提交权重、原始训练媒体或未审查模型；不修改文档 CI。
- 在线体验仅做浏览器内单次图像推理；用户图片不上传。保持 WebGPU / WebGL2 原生后端，无应用层 CPU/WASM 推理后备。结果回读仅用于单次输出与保存，不是实时热路径或性能基准。
- 本地测试：python3 -m unittest discover -s tests -p test_playground_package.py -v；构建后 node tests/check_playground_models.mjs <site>。实际 GPU 推理、浏览器与线上部署另行验证。
