# 开源许可数据、训练与双端发版流程

自研模型权重若夹带来源不清或附带非商业约束（例如 `CC BY-NC`）的影视或游戏爬取素材，将导致无法与 AGPLv3 开源项目配合合法分发。FrameFlow 把训练素材下载切分、领域合成增强、教师学生蒸馏以及多文件合规发版固化为一套可复现的命令行与流水线流程。

## 开放许可数据构成与防泄漏切分

仓库在 `.gitignore` 中明确隔离原始训练数据、检查点与打包产物目录，所有公开数据源及其许可归属在构建前记录入清单：
- **插帧数据源**（[插帧数据脚本](../../scripts/prepare_data.py)）：使用可断点续传拉取的开源电影与广播测试序列（Blender `CC-BY 3.0` 与 Xiph/SVT 开放测试序列），并允许开发者在本地私有用目录下补充自有录制片段。提取三连帧时同时计算帧差直方图与黑帧阈值，严格防止训练三元组跨越硬切镜头或停留在纯黑过渡画面。
- **超分数据源**（[超分数据脚本](../../scripts/prepare_sr_data.py)）：除开放高清影视截帧外，混入 MIT 许可的合成线稿集以及本地矢量字体引擎即时渲染的中日英游戏介面状态栏文字卡片，专门缓解普通自然图像超分在模拟器像素 UI 与文字边缘上产生的糊化或振铃。
- **确定性哈希切分**：所有样本按来源标识或序列键哈希到训练集与验证集，默认按 95% 与 5% 划分，从数据源层面杜绝同一镜头相邻帧跨集合泄漏。

## 合规自研合成游戏场景数据与精确光流监督

在不能使用商业游戏截图/录屏、又需要覆盖赛璐璐硬边、低分辨率重采样、静态 HUD 文字与大幅非刚性肢体的约束下，仓库提供完全自研、零第三方素材的程序化渲染器 [`frameflow/synth_game.py`](../../frameflow/synth_game.py)：

- **渲染内容**：程序化 2D/2.5D 场景（多主题视差背景、透视地砖网格、前景遮挡物）、分段刚体角色骨架（跑步/行走/跳跃/挥砍/冲刺/旋转/待机，含裙摆与发尾摆动）、弹幕粒子，以及使用自研 5×7 点阵字体绘制的静态 HUD；可选 0.5×/0.75×/1× 内部渲染后最近邻或双线性放大，并做 5/6 位色深量化与可选有序抖动模拟低分辨率游戏输出。
- **精确真值**：每个刚体部件由解析仿射位姿驱动，渲染三元组 `A / GT(t) / B` 时直接给出全分辨率像素单位的精确中点光流 `flow_gt`（与 `backward_warp` 同号约定）、基于部件 ID 缓冲的 `vis_gt` 可见性掩码、静态 `hud_mask`；HUD 区域强制零光流。可见性掩码按目标采样点完整覆盖的四邻像素判定，运动边界处保守排除。
- **时间一致性修正（`synth-game-v2`）**：相机缩放/旋转/震动与角色步态/动作的振荡频率按 `min(motion_scale, 2)` 缩放并封顶在每帧间隔 0.30 个周期；否则大 `motion_scale` 会让 A、B 落在几乎相同相位而 GT 位于另一相位，三元组不再具备可插值的中间帧语义（该缺陷曾使高运动验证样本 EPE 被人为放大）。
- **数据与评测**：[`scripts/prepare_synthetic_game_data.py`](../../scripts/prepare_synthetic_game_data.py) 可物化三元组（RGB PNG + `*_gt.npz` + `meta.jsonl` + `manifest.json`）或连续帧 clip（供现有 `SequenceFrameDataset` 读取）；[`frameflow/dataset.py`](../../frameflow/dataset.py) 新增在线生成 `SyntheticGameDataset` 与离线读取 `SyntheticGameFileDataset`（后者支持 `crop_size` 随机裁剪）；[`scripts/eval_synthetic_game.py`](../../scripts/eval_synthetic_game.py) 输出模型与线性混合的 PSNR、HUD MAD、精确光流 EPE 及对比拼图。
- **训练接入**：`FrameFlowLoss(w_flow_gt=...)` 在可见区域用 `flow_gt` 监督 `flow_tq`，并扩展到多尺度：`coarse_flow`/`flow` 先按时间相位缩放（A 通道 `2t`、B 通道 `2(1-t)`）再与 GT 比较，`flow_pre`（半分辨率细化前）与最终 `flow_tq` 分别以 0.25/0.5/0.5/1.0 因子加权；`scripts/train.py` 支持 `--synthetic-game`、`--synthetic-game-data`、`--synthetic-val-data`、`--flow-gt-weight`、`--hud-weight`、`--hud-flow-weight`（默认 0.5，原硬编码 0.05），并在验证中记录 `val_flow_epe`。验证前向固定关闭 autocast 以 fp32 计算，避免 bf16 舍入使 HUD MAD 在训练日志与评测脚本之间不一致。当同时提供 `--synthetic-game-data` 与 `--data` 时，按 `--synthetic-weight`（默认 0.5）混批；合成帧大于 `--crop` 时对 A/GT/B 与 flow/vis/HUD 真值做一致随机裁剪，使 480×288 合成帧的像素运动尺度可与 `--crop 256` 电影裁剪混训；非合成样本通过 `OptionalFlowGTDataset` 补齐零权重掩码。
- **v2 迁移与蒸馏锚定**：`scripts/train.py --preset std_v2|lite_v2` 启用更宽粗/细搜索与 1/2 分辨率细化；`--init-from` 可从旧 `std`/`lite` 检查点迁移形状兼容权重，并对粗/细 SAD 代价体通道按偏移坐标重映射到更宽半径；`--freeze-except halfnet` 仅训练 1/2 分辨率细化头；`--teacher` + `--kd-unlabeled-only` 只对无光流 GT 的电影样本施加教师蒸馏（`--kd-flow-weight`/`--kd-render-weight`），防止牺牲电影域表现；KD 对跨分辨率师生光流先双线性对齐再计算。导出图与运行时保持 `format_version = 1`。
- **v2 实测（2026-12-20）**：`make data-synth-game-v2`（480×288，训练 seed 20261221 / 1024 条，验证 seed 20261222 / 32 条）后执行 `make train-v2-std`（从 `checkpoints/std/best.pt` 迁移，冻结主干仅训练 `halfnet`，混合 50% 合成随机裁剪 + 50% 电影裁剪，KD 锚定，2500 步，lr 5e-4）。评测结果：合成验证集 PSNR 26.47 dB（原 `GameFI-Std` 26.25 dB，线性混合 25.20 dB）、精确流 EPE 0.84 px（原 0.95 px）、HUD MAD 1.13/255（原 1.13）；电影验证集 PSNR 31.85 dB（原 31.95 dB）。`make train-v2-lite`（同配方 2000 步）合成 PSNR 26.35 dB、EPE 0.94 px、电影 30.39 dB（原 `GameFI-Lite` 合成 26.26 dB / EPE 0.98 px / 电影 30.83 dB），收益不稳定，仍属实验。
- **许可边界**：场景、点阵字体与所有像素均由本仓库代码生成，不引入第三方视频、截图、贴图或字体文件；产物仅作为合成数据与游戏域代理评测集，不宣称等价于真实游戏画面。`data/` 下的生成物保持 gitignore。

## 游戏画面特性针对性训练损失与增强

游戏画面区别于普通实拍视频的难点在于静态叠加血条与小地图在运动物体前方完全静止。若不针对性处理，光流模型会把背景运动拖曳到前景血条上造成重影撕裂：
- **静态 UI 叠加与零光流监督**：插帧数据集通过 `overlay_synthetic_hud` 在输入三连帧同一位置以完全一致的像素贴上程序生成血条、分值牌或小地图，同时返回精确的二值遮罩。损失函数对命中遮罩区域单独施加零光流惩罚与更高的像素保真权重。
- **教师到轻量学生蒸馏**：先以大容量的 `GameFI-Std` 或 `GameSR-Std` 收敛为基准教师，再冻结教师权重并启用知识蒸馏项引导 `GameFI-Lite` 或 `GameSR-Lite` 学习运动边界与细节锐化，压缩七成参数量后仍能保留近似的轮廓表现。

对应源码：[数据集生成](../../frameflow/dataset.py)、[插帧损失](../../frameflow/losses.py) 与 [超分损失](../../frameflow/sr_losses.py)。

## 打包发版流水线与合规随包物边界

训练完毕并在检查点目录自动写出最优验证导出后，`package_release.py` 负责组装最终发布产物，保证无论从 GitHub Release 还是 CNB OCI 仓库获取权重压缩包，消费者均收到一致的许可依据与哈希校验凭据：

```mermaid
flowchart LR
    C["训练检查点目录<br/>best.pt + export_best + metrics.jsonl"] --> PK["scripts/package_release.py<br/>整理散文件与压缩包"]
    DM["数据清单 manifest.json"] --> PK
    LIC["5 份根许可文本"] --> PK
    PK --> D["dist/ 发行产物<br/>*.tar.gz + SHA256SUMS.txt + RELEASE_NOTES.md"]
    D -->|"CNB 流水线"| OCI["CNB OCI 制品仓库"]
    D -->|"gh CLI 或 token"| REL["GitHub Release 附件"]
```

每份生成压缩包内置七类内容：`graph.json`、`model.json`、`model.bin`、仓库根目录全部五份许可证与附加条款文件、数据来源清单 `DATA_PROVENANCE.json` 以及训练指标流水 `metrics.jsonl`，并在同级目录输出覆盖全部发布文件的 `SHA256SUMS.txt`。双端云平台配置（`.cnb.yml`、`.cnb/web_trigger.yml` 及 `.github/workflows/train-and-release.yml`）复用上述完全相同的打包命令，差异仅在于云平台默认产出直传 OCI 制品或 Workflow 产物并在显式指定发布标签时追加外部 Release。

对应源码：[发版打包脚本](../../scripts/package_release.py)、[GitHub 发布脚本](../../scripts/publish_github_release.sh) 与 [双端训练文档](../../docs/TRAINING.md)。

证据状态：除特别标注外，本页基于当前源码已确认；云端耗时数据估算援引自原训练指引，具体机器视显卡与数据规模而定。
