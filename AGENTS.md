# AGENTS.md — 协作智能体须知

按任务查阅本文件。实验与 workflow 见第 2 节，目录与 README 见第 3、4 节，环境和配对协议见第 6、7 节。第 1、5 节的通用约束始终适用。
目录说明见根 [README.md](README.md) 第 3 节。

---

## 1. 动手前

- **默认直接在 `main` 修改、验证、提交，完成后及时 `git push origin main`**（用户已授权，优先于全局“不自动 commit”）。先 `git fetch` 核对远端并更新主线，推送须为快进；只 `add` 本任务涉及的文件，不为普通任务另开 feature 分支或 worktree。现有 worktree 不删除，其他人的未提交改动不覆盖、不顺手提交。
- 修改前先读目标文件。涉及版本、路径、权重和产物的结论以当前磁盘核验为准，旧记录只作线索。
- **常规训练／测试默认使用当前架构和训练分支中最新、已完整提交且通过相应验收的 checkpoint**。开跑前报告所选路径、SHA256、来源／父链与训练阶段；不能只按文件mtime或跨分支的最大step号选权重。选定后整轮绑定同一SHA，不在运行中追随可变`latest`指针。
- **历史权重只用于明确标注的对照、消融、回归或显式初始化**。开始前说明锁定的历史起点及原因；对照各臂必须同父权重，评价使用各臂实际新产物。不能把最新代码等同于最新权重，或加载旧权重后称为最新。
- **迁移／扩任务前核对完整预训练祖先**，同时审计上游已完成主线（例如Bilibili20000步），列明哪些能力已继承、哪些未继承。支线时间最新不等于已接入全项目最新训练成果；不能跳过上游权重审计后直接扩大训练。继承结论须有实际SHA、checkpoint parent／initialization及迁移张量记录。
- **Native V7 系训练默认初始化**：统一使用 Bilibili20k→V7 迁移权重 `bilibili20k-v7-dual192new.pt`；完整路径、SHA256、继承链及回读校验细则见 [Native V7 与提示词生产规范](docs/V7_AND_PROMPT_GEN_SPEC.md#1-native-v7-系训练默认初始化2026-11-22-指定)。每次使用前仍须核对磁盘上是否有更新的合格迁移产物。
- **Qwen基座、冻结evaluator和条件缓存继续按实验manifest固定版本／SHA**，不因Adapter更新而自动替换；更换时重新绑定缓存与门禁。Native V7近期交付权重与复用命令见[`Source身份／背景保持实验`](experiments/hi4d_qwen21_dual_20260930/native-v7-source-preservation-20261121/README.md)，每次仍须核对磁盘上是否有更新的合格产物。
- 任何删除/移动先做**只读审计 + dry-run**，列清单给人确认后再落地。
- 远端与本地会双向漂移。动远端前先 `git log` 核对，快照带时间戳。

---

## 2. 开一个新实验

### 2.1 先归族，再建目录

实验统一放 `experiments/` 下，**先看有没有对应的实验族目录，有就进去建，没有才新建族**。



> **⚠️ 两侧结构不一致**：本地 `experiments/` 是「平铺每个实验目录 + README 索引」；
> 服务器 `sg:/home/shangguanrz/project/pic-edit/experiments/` 按技术线分 9 族 ——
> `1.deepgen experiment` / `2.qwen-test` / `3.singel man` / `4.two-man` / `5.workflow` / `6.qwen-controlnet union` / `7.tiktok` / `8.HIA` / `9.hi4d`（部分名字带空格与拼写错误，未清理），族外另有根级 `README.md` 与 `实验中文索引.md` 两个索引文件。
> **动手前先 `ls` 确认自己在哪一侧**，不要假设结构。族内归类的原则两边一致：按任务目标，不按时间或人名。

**命名**：**后续新实验与实验分组一律使用中文直白写出实验内容与分组含义**（目录名、分组名一看即知在测什么，可按需附日期），例如实验目录 `双人面部局部超分与身份控制六组消融-20261219`、分组名 `1_基线_纯Qwen无超分` / `2_基线加AB面部超分给Qwen` 等；历史已锁定实验目录保持原名不动。

### 2.2 实验目录内部结构

一个实验是**自包含**的：别人只靠这个目录 + README 就能复现。按需建，不要一次建全套空目录：

```
experiments/<你的实验>/
├── README.md            # 必须有，见第 4 节
├── input/               # 原始输入（参考图、待处理素材、参数文件）
├── source/              # 从别处拷来的源素材，保留原样不改写
├── output/              # 全部产物：生成图、指标、报告图
│   ├── images/
│   └── results.json
├── scripts/             # 只服务本实验的脚本
├── data/                # 本实验的数据集切片、pairs、缓存索引
├── logs/                # 运行日志
└── report/              # 汇总报告、面板图,docx
```

参照样本：`experiments/bfs_body_face_joint_pilot_20261008/`（大实验，子目录切得细）、
`experiments/qwen-2.1-test/`（中等实验，`data/` + `experiment/{code,results}` 两层）。

### 2.3 脚本放哪

- **只服务本实验** → 实验目录内的 `scripts/`
- **跨实验可复用** → 提升到仓级 `scripts/`，按职责进子目录：

```
scripts/
├── train/    # 正式训练入口
├── eval/     # 量化评测入口
├── run/      # 单例推理与编排
├── data/     # 数据预处理与几何准备
└── audit/    # 架构与权重一致性审计
```

- 仓库根目录只保留被 `tests/` 导入的少量脚本（如 `conftest.py`、`bfs_explore.py`）。临时探针优先在内存运行，不散落到仓库根目录。清理已有探针时遵守第 1、5 节的审计、dry-run 和确认要求。

### 2.4 如果你在改 workflow

`workflow/` 是独立的单人动作迁移流水线，有**自己的两套目录约定**，不要和 `experiments/` 混：

```
workflow/
├── run.sh / batch.sh          # 入口
├── run.py                     # 编排
├── smplx_worker.py / pe_worker.py / generate_worker.py   # 四阶段中的三个阶段
├── pose_transfer/             # 几何与提示词核心逻辑
├── tests/
├── runs/<run_name>/           # 每个 run 四阶段产物
│   ├── inputs/                #   prepare
│   ├── geometry/              #   SMPLest-X → DWPose 骨架
│   ├── prompt/                #   PE-I2I 重写
│   └── generation/            #   Qwen 基座出图
└── scripts/<工具名>/
    ├── script/                #   可执行脚本
    ├── output/                #   产物
    └── README.md
```

`runs/` 下每个 run 的 `stage.json` 记录输入 SHA256 与产物 SHA256，**改产物会被 `--verify` 发现**。
`workflow/scripts/six-picture-create/` 是工具目录的标准样板。

---

## 3. 目录职责速查

| 目录 | 放什么 | 不放什么 |
|---|---|---|
| `src/` | 核心源码（适配器、pipeline、条件构建） | 实验脚本、一次性探针 |
| `scripts/` | 跨实验复用的训练、推理、量化评测、数据与审计入口 | 实验私有逻辑、契约与回归测试 |
| `experiments/` | 每个实验自包含的目录 | 共享代码、模型权重本体 |
| `workflow/` | 动作迁移流水线及其 runs | 训练代码、数据集 |
| `docs/` | 设计规范、审查与整改记录、调研报告 | 运行日志、指标 json |
| `reports/` | Word/PPT 汇报成果 | 中间产物 |
| `research/` | 专题调研与审计证据 | 正在跑的代码 |
| `tests/` | 契约与回归测试 | 手动跑的实验 |
| `datasets/` `models/` | 数据与权重本体（服务器路径，本地多为软链或说明） | 任何新写的文件 |


`datasets/` 与 `models/` 在服务器上，本地这份仓库里通常是软链或说明文档。**新产物默认落服务器的 `/data/shangguanrz/`**（`/` 盘常年紧张）。

---

## 4. README 怎么写

### 4.1 什么时候必须写

- 新建实验目录 → 写 `<实验>/README.md`
- 新建工具目录 → 写 `<工具>/README.md`
- 在已有目录里新增一类产物 → 更新该目录 README，不要新开一个

### 4.2 要写成什么样

**参考样板**：`experiments/qwen-2.1-test/README.md`（实验 README）、
[`workflow/README.md`](workflow/README.md)（流水线 README，两侧都有）。

这两个的共同点：**具体、有数字、能照着做**。四段结构：

1. **实验目的** —— 一两句说清要验证什么，不要写"本研究旨在…"
2. **里面有什么** —— 逐个文件/子目录说，写清楚它是什么、怎么用
3. **关键结论** —— 带具体数字（PSNR 从多少到多少、多少样本、什么阈值）
4. **与其他实验的关系** —— 上游是谁、喂给谁、取代了谁

### 4.3 不要写成什么样

❌ **生成层空话**。10-12 已经全仓清掉过一批，典型症状：

> - **`data/`**: 该子目录下的专门功能模块或产物。
> - **文件总数**: 3 个文件
> - 本目录下的所有文件均遵循项目统一的代码风格与数据管理规范。

这种句子没有任何信息量，等于没写。

❌ **正确的废话**。"提升了效果"、"具有重要价值"、"为后续研究奠定基础"——全部删掉，换成数字。

❌ **罗列用不到的文件**。README 是地图，不是 `ls` 输出。只写别人需要知道的。

❌ **过度结构化**。三四层嵌套标题 + 满页表格，不如三段实在话。

### 4.4 语言

中文。术语保留英文原文（如 `Adapter`、`PCK`、`stage.json`），不要自造译名。

### 4.5 图文对比中的源图、目标 GT、目标骨架与生成结果

整理飞书文档、实验报告或可视化对比时，每组案例按顺序并排展示四张图：源图 A、目标 GT 原图 B、目标骨架、对应生成结果。标明任务与候选编号。同组多个候选可共用前三张图。局部裁图和评分明细放在整图对照之后。

按配对记录或 manifest 核对四张图的对应关系。优先展示实验实际使用的目标骨架，单独标注，不能代替 GT。缺图或无法核实时，写明原因。区分报告展示与模型实际输入，注明 GT 和骨架各自是否参与生成或评分。

---

## 5. 硬性红线

1. **图片/视频永不删移**。
2. **删除前先审计**：按「文件名 + 尺寸」查唯一性，先 dry-run，列清单，人确认后执行。
3. **沙箱/权限被拒即终止**，不绕。
4. **不静默改实验变量**。拷贝 run 目录做实验时，`request.json` 里的路径是**绝对路径**，不会随复制改写——不手动改的话，worker 会读写源目录，实验白做。检测标准：副本产物与对照的 SHA256 完全相同 = 副本没生效。
5. **不覆盖既有产物**。重跑加 `--force` 或换 `--name`，别把上一轮结果冲掉。
6. **大文件不进 Git**。`.pt` / `.safetensors` / 条件缓存默认忽略，服务器持久盘与归档盘保留。
7. **不向 `qwen21` 环境塞不兼容的包**。`diffusers 0.41.0.dev0` 是为 Qwen-Image-2.1 专门保留的版本，装包前先想清楚会不会破坏它。
8. **骨架（姿态估计与姿态评分）全项目统一使用 SDPose-Wholebody + YOLO11x（唯一骨架标准）**。评分范围包括在线 RL 的候选图 Pose/Hand Reward、训练门禁、留出集评测、单人/双人 workflow 的生成图评分，以及姿态结果汇总；新增骨架产物（条件骨架图、评分 JSON、骨架缓存）同样一律 SDPose 来源，条件骨架生成入口为 `scripts/data/generate_sdpose_skeletons.py`。先沿入口追到实际读图打分的 worker，再确认随数据记录的模型来源。复用 [`src/evaluation/sdpose.py`](src/evaluation/sdpose.py) 的 `load_scoring_runtime()` 和 `score_people()`，按任务选 geometry 134 槽位或由 `coco17()` 映射 Body17。默认关节置信度 `>= 0.30`，检查坐标有限且在有效画布内。RL 的目标可见关节和 Reward 资格在 rollout 前固定，生成漏检计作失分，评测器异常写明失败并停止该批更新。运行用本节下方的 SDPose 环境，保留 `pose_backend=sdpose`、槽位序、阈值、模型或代码 SHA。依赖或权重缺失时直接报错，禁止静默回退到 DWPose。DWPose 估计器仅剩三类合法用途：(1) 既有生成条件渲染与标注/缓存读取（只读，不新产）；(2) 明确标注的历史对照与一致性审计（如 `scripts/audit/check_sdpose_vs_dwpose_agreement.py`、四骨架对照研究）；(3) `dwpose134`/`dwpose_2d`/`B_3d_dwpose` 等命名是仓库 134 槽位布局与条件产物名，与估计器无关，不因切换 SDPose 而重命名。`src/evaluation/no_gt_metrics.py` 的 `dwpose134_on_image()` 自此为 legacy 对照原语，不得用于新评分。更换评分器须用新结果名和新实验签名，已锁定实验沿用原快照。槽位、阈值及评测细则见 [SDPose 规范](docs/SDPOSE_POSE_EVAL_SPEC.md)。

---

**Qwen 2.1 新训练与推理默认保留原图像素。** Source 和配对目标各按原图宽高补齐至 32 的倍数，不缩放。训练损失排除 padding，交付图按有效区域裁回。配对目标按目标原图尺寸，源图动作迁移按 A 图尺寸。缓存必须与实际画布一致。显存不足须明确报错，不自动缩小。已锁定历史快照和用户指定的分辨率对照保持原协议。

## 6. 环境与路径

| 项 | 值 |
|---|---|
| 本地 | `D:\codeplus\pictureedit` |
| 远端 | `ssh sg` → node01（用户 `shangguanrz`，RTX 6000D 85GB） |
| 远端主项目 | `/home/shangguanrz/project/pic-edit` |
| DeepGen 环境 | `miniconda3/envs/deepgen/bin/python` |
| Qwen21 环境 | `nihaochen/envs/qwen21/bin/python` |
| SMPLest-X 环境 | `add/envs/smplestx_bw/bin/python`（`pyrender` 需 EGL） |
| SDPose 评测环境 | `/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python` |
| SDPose 权重与代码 | `/data/shangguanrz/models/SDpose/{SDPose-Wholebody,SDPose-OOD}` |
| 新产物落盘 | `/data/shangguanrz/` |
| 飞书 CLI 读写文档 | 用 `npx` 缓存的 `lark-cli >= 1.0.101` + `--as user`（勿用 `qoder` 旧版 `1.0.98`）；详见 [`docs/FEISHU_CLI_GUIDE.md`](docs/FEISHU_CLI_GUIDE.md) |

**SSH 投递纪律**：向远端送含转义或重格式的脚本/文档，**一律 `scp` 直传**。本机 bash 的 heredoc 经 `ssh` 传送时曾把 `\n` 污染成 `/n`，改过的远端文件必须 `py_compile` 或等价校验。

---

## 7. 配对数据与 RL 口径

新 RL 训练的候选采样、留出验证、独立测试和最终出图统一用 40 步。历史对照按原快照复现。

单双人 SFT/RL 配对门限、RL 背景奖励（Source A）、SpatialReward `face-hand` 协议、手部与视觉选点、区域 RL 的 validation ODE 门禁、双人手部提示词 Q4_K_M 规范，全文见 [`docs/PAIR_DATA_AND_RL_SPEC.md`](docs/PAIR_DATA_AND_RL_SPEC.md)。做相关任务前必须先读该文档。
