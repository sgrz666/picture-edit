# Qwen-Image-Edit-2511 双人动作迁移基模零样本对照（2026-12-19）

## 1. 实验目的

核验服务器上是否已具备 `Qwen/Qwen-Image-Edit-2511` 权重，并在**不训练、不加 LoRA/Adapter** 的零样本前提下，与最新 `Qwen-Image-2.1` RL 实验（`gpu1-forty-helium-r15-20261219T1030Z/eval-40` 的 Step 11 / Step 13 / Step 16）使用相同的 4 对双人留出样本、分辨率、种子和提示词内容做同口径对比，评估 2511 基模在双人任务上的能力与短板。

## 2. 里面有什么

- 模型实体（已存在于服务器，无需重新下载）：`/data/shangguanrz/models/Qwen-Image-Edit-20B`（软链 `models/Qwen-Image-Edit-20B` → `model-qwen-edit`），对应 `Qwen/Qwen-Image-Edit-2511`，53.76 GiB，35/35 文件完整（2026-09-12 下载完成），`transformer/config.json` 含 `zero_cond_t: true`、`num_layers: 60`。
- `scripts/run_2511_eval.py`：两阶段低显存安全推理脚本（Stage 1 仅载入 `Qwen2_5_VLForConditionalGeneration` 编码正负提示词与条件图并释放显存；Stage 2 载入 `transformer` + `vae` + `scheduler`，`free>=50 GB` 时自动全驻留 GPU，`offload_mode=none`），读取 `eval-40/eval.json` 锁定的源图/骨架 SHA256、`hw`、seed `20261214` 与提示词原文（将 `<image1>/<image2>` 适配为 `QwenImageEditPlusPipeline` 原生的 `Picture 1/Picture 2`），使用官方默认 `true_cfg_scale=4.0, negative_prompt=" ", steps=40`。
- `scripts/score_and_compare.py`：复用 `eval-40` 同源评测代码快照 `pilot-helium16-20261219T0745Z`（统一 `SDPose-Wholebody + YOLO11x`，`pose_backend=sdpose`、`glintr100` 身份、`Source A` 背景）完成打分与 6 列对比面板合成。
- `output/results.json` 与 `output/comparison_summary.json`：推理耗时、峰值显存、输出 SHA256 与逐对/汇总指标。
- `output/overview_grid.jpg` 与 `output/panels/*_compare.png`：4 对样本的 6 列并排对比图（`Source A | Target Pose | Qwen2.1 RL Step11 | Step13 | Step16 | Qwen-Edit-2511 Base`）。
- 远端完整输出目录（含原始 4 张 PNG）：`/data/shangguanrz/pic-edit-experiments/RL/qwen-edit-2511-dual-baseline-20261219/run_cfg4_steps40/`。

## 3. 关键结论

### 3.1 4 对双人留出汇总对比（seed `20261214`，40 步）

| 模型 / 臂 | 姿态 OKS | 身份余弦 (`glintr100`) | Source A 背景 | 手位 (`Hands42`) | 相对腕点手势 | 最差腕踝 | 双人人数正确率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.1 RL Step 11 (`CFG=1.0`) | 0.9806 | 0.2254 (n=3) | 0.4782 | 0.9548 | 0.4424 | 0.9729 | 1.000 (4/4) |
| Qwen2.1 RL Step 13 (`CFG=1.0`) | 0.9805 | 0.2219 (n=3) | 0.4778 | 0.9549 | 0.4444 | 0.9726 | 1.000 (4/4) |
| Qwen2.1 RL Step 16 (`CFG=1.0`) | 0.9804 | 0.2369 (n=3) | 0.4783 | 0.9546 | 0.4431 | 0.9729 | 1.000 (4/4) |
| **Qwen-Edit-2511 Base (`CFG=4.0`)** | **0.8088** | **0.2012 (n=4)** | **0.1099** | **0.6130** | **0.2153** | **0.6710** | **1.000 (4/4)** |

注：RL 三臂在 `1291` 上未测出 `identity_cosine`（n=3），2511 在全部 4 对上均有检出（`1291` 为 `-0.019`）。

### 3.2 逐对指标（`Step 16` vs `2511 Base`）

| 样本 (`W×H`) | OKS | 身份余弦 | Source A 背景 | 手位 | 手势 | 最差腕踝 | 检测人数 |
|---|---|---|---|---|---|---|---|
| `1291` (`736×960`) | 0.992 → **0.751** | n/a → -0.019 | 0.453 → 0.097 | 0.944 → 0.353 | 0.571 → 0.192 | 0.981 → 0.588 | 2/2 → 2/2 |
| `1410` (`736×1280`) | 0.986 → **0.951** | 0.141 → **0.315** | 0.678 → 0.123 | 0.914 → 0.828 | 0.120 → 0.082 | 0.962 → 0.877 | 2/2 → 2/2 |
| `1375` (`736×960`) | 0.982 → **0.571** | 0.126 → **0.130** | 0.609 → 0.133 | 0.988 → 0.294 | 0.521 → 0.187 | 0.978 → 0.288 | 2/2 → 2/2 |
| `1211` (`736×1280`) | 0.960 → **0.962** | 0.444 → 0.379 | 0.174 → 0.086 | 0.973 → **0.976** | 0.560 → 0.401 | 0.971 → 0.932 | 2/2 → 2/2 |

### 3.3 视觉核验与定位

- **零样本双人一致性与干净度出色**：4/4 严格检出 2 人（`raw_detections=2`），无多余人物、无残影或旧姿态残留，服装、面部与光影自然度高；`1410` 身份余弦达 `0.315`（为 Step 16 `0.141` 的 2.2 倍），`1211` 的 OKS (`0.962`) 和手位 (`0.976`) 甚至略高于 Step 16 (`0.960 / 0.973`)。
- **`BG` 与部分 `OKS` 大幅偏低的主因是构图轻微漂移而非场景崩坏**：目视 `overview_grid.jpg`，4 对样本均保留了 `Source A` 同一场景（砖墙棕榈树、楼梯间灯光、海滩海平线、林荫跑道），但因 2511 无骨架 Control/Adapter 像素锁定，生成图存在轻微缩放/平移/曝光偏移（尤以 `1291`、`1375` 明显），直接拉低像素对齐型的 `BG`、`OKS` 和 `HandP` 指标。
- **精细手势与推理成本短板**：相对腕点手势 4 对全部低于 Qwen 2.1 RL（均值 `0.215` vs `0.443`）；`1375` 两人内侧手距离偏近；`1410` 右侧人物抬腿运动模糊略重。单张 40 步（`CFG=4.0` 双路前向）耗时 `163.9–175.2s`，`mode=none` 峰值显存 `44.15–45.15 GB`。

## 4. 与其他实验的关系

- 直接对照上游：[group-semantic-reward-rollout-20261214](../group-semantic-reward-rollout-20261214/README.md) 的 `gpu1-forty-helium-r15-20261219T1030Z/eval-40`（Step 11 / 13 / 16）。
- 注意事项：本轮是**零样本基模**对比**任务微调 + RL 权重**，且 2511 使用官方 `CFG=4.0`、`Picture 1/2` 标签。若需进一步评估 2511 潜力，建议优先在 `508 / 1343 / 1354 / 1374` 等 Qwen 2.1 曾出现多人物/旧姿残留的困难样本上补测零样本表现，再决定是否投入 2511 骨架微调 / LoRA。
- 另注：服务器 `node01` 的 `nvidia-smi` 当前报错 `NVML Driver/library version mismatch`（内核模块 `580.178.04` vs 用户态库 `580.196.07`），但 PyTorch CUDA 本身正常可用（`torch 2.8.0+cu128`），本次全部在 `gpu2` 顺利完成。
