# 指南变更记录

| Timestamp | Request | Actions | Verification | Result |
| --- | --- | --- | --- | --- |
| 2026-12-20 Asia/Shanghai | 路线 1：新增合规自研合成游戏场景渲染器与精确光流/HUD 监督 | 新增 `frameflow/synth_game.py` 程序化渲染器（刚体角色、视差场景、点阵字体 HUD、低分辨率重采样与色深量化，解析输出 flow/vis/hud 真值）、`scripts/prepare_synthetic_game_data.py`、`scripts/eval_synthetic_game.py`、`SyntheticGameDataset/SyntheticGameFileDataset`、`FrameFlowLoss(w_flow_gt)` 与训练/验证 EPE 接入；同步代码地图、训练模块与 Makefile | `python -m unittest discover -s tests -v`（17/17 通过，含合成渲染光流反向翘曲 MAE < 0.035、确定性、数据集/物化/评测脚本与 GT 流损失）；使用仓库虚拟环境 PATH 后 `node --test tests/test_runtime_node.mjs`（3/3 通过）；`prepare_synthetic_game_data.py` 480×288 预览与 `eval_synthetic_game.py` 单样本冒烟通过；`train.py --preset lite` 在线 `--synthetic-game --flow-gt-weight 0.5` 与离线 `--synthetic-game-data --flow-gt-weight 0.2` 各 1–2 步冒烟及验证 EPE 输出通过；未重训正式权重 | Synced through 3cdeb5fa30055d33f1eb8e0110389294db2c2452；本条对应随后提交的工作树，未发布新权重 |
| 2026-12-03 21:00 Asia/Shanghai | 修复窄桌面文档导航控件出界 | 将既有折叠菜单范围扩展至 1439px，继续复用原汉堡菜单与键盘操作；1440px 起保留完整桌面导航 | 11/11 Node 文档测试与 /frameflow/ 生产构建通过；Edge 实测中英各 1280、1439、1440、768、390 五种宽度的深页、菜单键盘操作、GitHub/模式控件、语言切换 query/hash 与历史均通过，10 场景无页面错误或失败请求；线上发布另行核对 | Synced through 8ece6d2b0de731971692d7504de6fa8f3c352025；修复上条留证的 1280px 导航限制，不改模型、运行时或体验站发布 |
| 2026-12-03 17:08 Asia/Shanghai | 修复中央文档明确语言入口与切换参数 | 按实际 base 识别语言，仅中立首页按偏好导流；同项目对等语言菜单保留查询参数及目标锚点；现有显示偏好读写局部处理存储限制；语言回归接入 docs:build | 文档构建含 11/11 Node 测试通过；旧源码同语言夹具 4 项失败；Edge 实测 8 个语言/显示场景及 3 个桌面/手机菜单历史场景通过功能检查；拒绝存储仍记录 1 个 VitePress check-dark-mode 启动异常，1280 宽英文导航按钮出界另行留证；线上发布另行核对 | Synced through 590b7486b0c10ed1848b656d5d1269e9f95ca2ba；不改模型、体验站产物或文档 CI 权限 |
| 2026-12-03 16:02 Asia/Shanghai | 补齐公开体验站三个已知旧文档入口 | 在现有静态打包阶段生成中英文跳转页，保留固定目标、canonical、无脚本后备及查询参数/锚点语义；同步体验站维护说明与主流程 | 三个中央目标 HTTP 200；make test（Python 10/10、Node 3/3）、完整静态打包、四模型三尺寸计划及跳转断言通过；Edge 本地 6 个 JS/无 JS 跳转用例通过（目标响应受控）；正式部署与线上验收单独留证 | Synced through aedc662e08ef0041892d4363086b265beb1402a5；不宣称未知历史路径均已兼容 |
| 2026-11-25 12:22 Asia/Shanghai | 同步其余文档站共享主题、`<ApiExplorer>`、`<DiagramFrame>` 架构交互图与统一样式编排 | 引入 `.vitepress/theme/`（蓝网格、纯享模式、字体与动效含 `i18n/toggle` 清理修复）、新增 `frameflow-architecture.html` 与双语 `api-spec.ts`、统一首页/侧栏/文档分级结构，并补齐 `AGENTS.md` 与 `ASSETS_LICENSES.md` | 同步后将复跑 `validate_repo_docs.py`、`docs-site` 测试与生产构建、`meta.json`/UTF-8 及 `make test` | Synced through a4ea13ae312f5eab8dece9d16937031e52e1861c；本条随当前主题同步提交生效 |
| 2026-11-25 11:04 Asia/Shanghai | 补齐 FrameFlow `repo-docs/` 中文源码指南并接入 VitePress 双语文档站与 Pages 工作流 | 新建 Standard 模式源码指南（总览、五步主流程、代码地图、三篇专题模块、术语表、源码证据、读者复核），更新 `AGENTS.md`/`CLAUDE.md`、`meta.json`/`README*`，并构建 `docs-site/` 与 `.github/workflows/docs-pages.yml` | `validate_repo_docs.py`（0 errors, 2既有许可文本警告）；`pnpm --dir docs-site test`（1/1 通过）；`vitepress build --base /frameflow/`（2.04s 通过）；`make test`（Python 6/6 + Node 3/3 通过）；`meta.json` & UTF-8 校验通过 | Synced through f328c3d82bfff02b380689f1e1c2525bfdc07d07；上述校验已于本次提交前完整实跑通过 |

## 本轮验证与范围边界

- 本文档指南与文档站构建输出（VitePress 默认主题）相互独立，站点产物不包含任何 `.pt` 或 `.bin` 模型权重与训练数据素材。
- 纯代码与文档构建校验均已在提交前通过；涉及硬件驱动与浏览器的 GPU 数值对齐基准（`scripts/verify_backends.py`、`scripts/verify_sr_backends.py`）沿用既定基准记录边界，未在本轮纯文档变更中重跑。

Synced through f328c3d82bfff02b380689f1e1c2525bfdc07d07
