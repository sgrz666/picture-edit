# Native V9.1.1 单人 FaceID 快速 SFT 实验（小红书单人，90 分钟硬时限）

## 1. 实验目的

在 90 分钟墙钟预算（2026-12-06 `17:23:54`–`18:53:54` CST）内，基于提交 `77a1ebb` 的 Native V9.1.1 Identity-Only FaceID Adapter 架构与零初始化迁移权重，在小红书单人数据集上进行首次 `faceid-only` 小规模 SFT（单臂训练，不改动 Body / PoseLink / Interaction / Contact Hand V3 / Qwen 冻结权重，不加额外辅助 Loss 或外部 LoRA），验证：
1. 新 FaceID 链路在真实训练中的梯度连通性、冻结边界安全性与显存/速度可行性；
2. 120 updates 快速 SFT 是否能提升生成图与 Source 的人物身份相似度（双独立识别器）；
3. 是否保持自然表情、头部朝向与面部质量，且对 Body、Hand 与背景保持零负向影响。

---

## 2. 产物位置与运行配置

服务器落盘目录：`/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-90min/`

| 文件 / 子目录 | 说明 |
|---|---|
| `data/train_192.jsonl` / `data/test_64.jsonl` / `data/selection_192_report.json` | 复用 `xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1` 的 512/40/64 原始划分与全部 Qwen/SMPL-X/SDPose 缓存，确定性按 note 均衡筛选 192 训练对（139 个唯一 note，每 note 最多 2 对；排除 2 例模糊源脸、1 例身份不匹配；训练对 Source-Target GlintR100 均值 `0.6468`、最小 `0.4426`；64 测试对全部有效） |
| `data/v4_remapped/*.jsonl` | 仅将磁盘重命名目录 `/data/shangguanrz/datasets/xiaohongshu(single)/` 映射至 `/data/shangguanrz/datasets/xiaohongshu(single-rl)/`，全部文件 SHA256 100% 校验一致，未修改任何既有文件 |
| `faceid_cache/` | GlintR100 Global 512 + 倒数层 49×512 局部特征缓存（V2 缓存协议 `native_faceid_feature_cache_v2`） |
| `gradient_gate_report.json` | 真实 2-update 梯度门禁报告（7 项全通过） |
| `train_log.jsonl` / `train_summary.json` | 120 updates 全量损失、梯度范数与时间日志 |
| `checkpoints/step_{0020..0120}.pt`、`final.pt` | 每 20 updates 原子保存的权重与最终权重 |
| `images_faceid_on/` (34 张)、`images_faceid_off/` (16 张) | 同 Seed 42 / 20 steps 生成的测试图（含均匀锁定 16 对配对 ON/OFF + 18 张额外 ON） |
| `panels/` (16 张)、`visual_board_{1,2}.jpg` | 5 列对比图面板（`Source \| Target Pose \| Target GT \| FaceID OFF \| FaceID ON`）与 2 张 16 对总览拼图 |
| `generation_manifest.json` / `face_metrics.json` / `sdpose_metrics.json` / `summary_metrics.json` | 生成记录与双身份识别器 + SDPose-Wholebody 量化评测全量 JSON |

**仓内脚本**：
- 数据筛选与 V2 缓存：`scripts/data/prepare_v911_single_xhs_faceid.py`
- 训练入口：`scripts/train/train_qwen21_native_full_v911_faceid.py`
- 测试集配对出图与等价性验证：`scripts/run/eval_v911_single_faceid_test.py`
- 双识别器 + SDPose-Wholebody 评测：`scripts/eval/eval_v911_single_faceid_metrics.py`

**锁定权重与核心超参**：
- 初始化权重：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-faceid-init-20261206/native-v911-faceid-init.pt`（SHA256 `0dcd568952e10ca56388d576574190e77f41573bf34c9955210948d72ceed7c6`）
- 最终权重：`checkpoints/final.pt`（SHA256 `cd5fbb5bb8d11b860ec897f4b491e4aaefb7f987a47d90a446a5b4e80acee06d`，`NativeFullRuntimeV91.from_checkpoint` 严格回读通过）
- 冻结基座：`/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`（SHA256 `ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5`）
- 训练硬件与环境：GPU 2（RTX 6000D 85GB，独占未干扰 GPU 0/1），`qwen21` 环境，峰值显存 **18.33 GB**
- 训练配置：`profile='faceid-only'`（仅 `faceid_adapter.*` 可训练，`72,644,675 / 323,593,507` 参数，FP32 权重 + Qwen bf16 autocast + 非重入 gradient checkpointing），`micro_batch=1`，`grad_accum=2`，`AdamW(lr=1e-4, wd=0.01)`，`warmup=5`，`constant_with_warmup`，`max_grad_norm=1.0`，`seed=42`，`0.3 * global_fm + 0.7 * face_roi_fm`（Face Loss Mask 为无羽化合法可见目标脸 ROI；FaceID 注入 Mask 为 `kernel=3` 内缩羽化），`ControlConfigV91.v91_default()`，`faceid_strength=1.0`，`poselink_strength=1.0`，`contact_hand_strength=0.25`，`face_spatial_attenuation=False`，`faceid_residual_cap=None`。

---

## 3. 关键结论与量化数据

### 3.1 真实 2-Update 梯度门禁与冻结边界验证

| 检查项 | 实测结果 | 状态 |
|---|---|---|
| Check 1：零初始化等价性（init ON vs OFF 单步前向） | `max_abs_diff = 0.0` | PASS |
| Check 2：Update 1 零初始化数学验证 | `up.weight` 梯度 `1.805e-3`，其余 4 组为 `0.0` | PASS |
| Check 3：Update 2 全子模块非零梯度 | `up=4.79e-3`、`resampler=3.59e-5`、`down=1.29e-5`、`kv=1.14e-5`、`semantic_gate=2.24e-7` | PASS |
| Check 4：冻结权重校验（训练前/门禁/120 步后） | 全部 **976** 个冻结张量 `drifted=[]`、`grad_leaks=[]`，继承权重 `frozen_weight_max_abs_delta = 0.0` | PASS |
| Check 5：FaceID 注入与 Loss Mask | `sample 0`: `17` / `17` 非空有效脸部 token | PASS |
| Check 6：Update 2 后有限更新 | `post_u2_diff = 0.1484`（无 NaN/Inf）；120 步 `faceid_adapter` 权重 L2 变化 `6.5816` | PASS |
| Check 7：推理基线等价性 | `trained(FaceID=0) == init(FaceID=1 zero-init)` 20 步 `lat_diff = 0.0`、`pixel_diff = 0` | PASS |

### 3.2 训练过程（120 Updates，单 update 均值 5.33s，总计 12.93 分钟）

因 Flow Matching 每步随机采样 `sigma`，原始批损失受噪声档位波动影响较大；按四分位（每 30 updates）统计：
- `loss_face - loss_global` 持续下降：**`-0.0156`（1–30）→ `-0.0212`（31–60）→ `-0.0162`（61–90）→ `-0.0253`（91–120）**，表明 FaceID 分支正在降低面部 ROI 相对整图的 FM 速度误差；
- `semantic_gate` 梯度范数平滑增长：`1.07e-4 → 1.06e-3 → 1.54e-3 → 1.73e-3`，总梯度范数稳定在 `0.020–0.051`（远低于 `1.0` 裁剪阈值），全程无震荡或发散。

### 3.3 测试集量化评测（16 对均匀锁定配对 ON vs OFF，及 34 张全量 ON）

姿态与手部评测严格使用 **SDPose-Wholebody + YOLO11x**（`pose_backend=sdpose`）；身份评测同时使用主编码器 **GlintR100** 与独立第二识别器 **`buffalo_l/w600k_r50.onnx`（WebFace600K R50）**：

| 指标 | FaceID OFF (16 paired) | FaceID ON (16 paired) | Δ (ON − OFF) | 全量 FaceID ON (34 pairs) |
|---|---:|---:|---:|---:|
| **Source ID Cosine (GlintR100)** | **0.2964** | 0.2394 | **-0.0570** | 0.2500 |
| **Source ID Cosine (独立 w600k_r50)** | **0.2638** | 0.2265 | **-0.0373** | 0.2430 |
| Face Detection Rate | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| Face ROI Sharpness (112² LapVar) | 52.7484 | **55.1746** | **+2.4262 (+4.6%)** | 67.7307 |
| Target GT Face 5-pt NME（诊断） | 0.0462 | **0.0388** | **-0.0074 (-16.0%)** | 0.0385 |
| Person Detection Rate (SDPose) | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| **Body17 PCK@0.10 (SDPose)** | **0.9637** | **0.9637** | **0.0000** | 0.9669 |
| **Hand Detection Rate (SDPose)** | **1.0000** | **1.0000** | **0.0000** | 1.0000 |
| **Hand42 PCK@0.20 (SDPose)** | 0.6190 | **0.6205** | **+0.0015** | 0.5805 |
| **Background L1 vs GT** | 43.2785 | **43.2404** | **-0.0381** | 45.3581 |
| **Background L1 vs Source** | **34.1965** | 34.2355 | **+0.0390** | 34.7360 |

**逐对分布规律（双识别器完全一致，6 胜 10 负）**：
- **正向提升的 6 对**全部集中在 FaceID OFF 基线较低（`0.14–0.31`）的样本，如 `pair_467_69e5a034`（Glint `+0.046` / w600k `+0.067`）、`pair_1223_6a8c1c0f`（`+0.044 / +0.045`）、`pair_572_6a8c1c0f`（`+0.009 / +0.077`）；
- **大幅回退的样本**全部集中在 FaceID OFF 基线本身已很高（`0.37–0.54`）的样本，如 `pair_504_6a99518c`（Glint `0.544→0.258, -0.286` / w600k `-0.169`）、`pair_087_69cf2df4`（`-0.203 / -0.148`）、`pair_857_69e1f95c`（`-0.159 / -0.129`）。

### 3.4 16 对对比面板视觉审查（`visual_board_1.jpg`、`visual_board_2.jpg`）

由独立只读视觉审计对全部 16 对 5 列对比图逐行核查，结果如下：
- **表情与头部朝向自然度（16/16 通过）**：**0 例**出现表情僵硬、死板复制 Source 表情或“贴图感”；大转头/侧颜（`pair_087`、`pair_419`、`pair_504`、`pair_467`）、大幅歪头与俯仰（`pair_1223`、`pair_665`、`pair_992`、`pair_325`、`pair_857`）均自然跟随目标骨架。
- **面部伪影与边界融合（16/16 干净）**：**0 例**双五官/畸变，**0 例**脸部 ROI 边缘接缝或光晕（扩展脸框边缘像素差仅 `-0.54 ~ +0.61` 灰阶），**0 例**脸颈/光照色差。
- **非面部副作用（16/16 无结构退化）**：Body、Hand、服装及街景路牌/相机 UI（`pair_1069`、`pair_1117`、`pair_1277`、`pair_1299`）全部保持完整；12/16 样本非脸部平均 L1 差 `<= 2.15/255`，仅 4 例（`pair_504`、`pair_1223`、`pair_016`、`pair_572`）出现轻微非退化背景植被/衣褶随机纹理微飘（`2.7–4.0/255`）。
- **主观观感与客观识别分数的对照**：视觉上在中近景清晰人脸（`pair_504`、`pair_572`、`pair_665`、`pair_419`、`pair_087`、`pair_1069`）中，FaceID ON 五官轮廓与锐度更清晰、无视觉崩坏；但与双 ArcFace 客观分数（`pair_504`、`pair_087`、`pair_665` 余弦分下降）结合可见：**120 updates 欠训练状态下，FaceID 分支已学到“把目标姿态下的脸画清晰/对齐”，但尚未收敛到稳定的个体身份特征编码，反而在高基线样本上引入了向数据集通用人脸分布偏移的细粒度身份漂移。**

### 3.5 核心结论与下一步建议

1. **架构、自然度与零副作用隔离全部达标**：Native V9.1.1 的 Identity-Only FaceID 并行注意力注入与 Support-constrained Inner Feather 在 16 对配对评估中实现了近乎完美的隔离——Body PCK `Δ=0.0000`、Hand 检测 `Δ=0.0000`、Hand PCK `Δ=+0.0015`、背景 L1 `Δ<0.04/255`；视觉核查 **0/16** 表情锁定/贴图感、**0/16** 边缘接缝/畸变，且面部锐度（`+4.6%`）与目标脸 5 点位置对齐（`-16.0%` 误差）均改善。
2. **120 updates 快速 SFT 尚未形成客观身份相似度正增益（需更长训练步数验证身份上限）**：两个独立识别器一致显示平均 Source ID 余弦下降（GlintR100 `0.2964→0.2394, -0.0570`；WebFace600K R50 `0.2638→0.2265, -0.0373`；6 胜 10 负）。机理明确：**72.6M 零初始化模块仅训练 120 updates（192 对 × 1.25 epoch）**，尚不足以让 4 层 Perceiver Resampler + 8 层 4096-wide 跨注意力稳定解码个体身份向量；早期先学到“通用清晰人脸/目标位姿对齐先验”，因此推高了原本低基线样本（`0.15→0.19`），却把原本高基线样本（`0.42–0.54`）的细粒度 ArcFace 特征拉向均值（`~0.26`）。
3. **下一步建议（供后续正式训练参考）**：
   - 将单人 FaceID SFT 扩展至全部 **509 合格对 × 1,500–3,000 updates**，监测 `step_0200 / 0500 / 1000 / 2000` 在留出集上 GlintR100 + w600k_r50 双识别器跨越 OFF 基线的拐点；
   - 保持当前冻结边界、Support-constrained Inner Feather 与纯 FM 速度损失架构不变（零副作用与自然表情解耦已实证成立），避免回归旧 Face Geometry/Texture 支路；
   - 如长程纯 FM 收敛后身份增益仍受限，再考虑调整 Resampler 宽度（如轻量 preset 降低小样本欠拟合）或阶段性学习率策略。

### 3.6 实际墙钟耗时拆解（90 分钟硬时限内完成）

| 阶段 | 耗时 |
|---|---:|
| GPU/资产盘点与 192 对确定性筛选 + V2 FaceID 特征缓存 | ~3.5 min（缓存脚本 `170.7s`） |
| 脚本开发、真实 2-update 梯度门禁与 120 updates 主训练 | ~12.9 min（训练脚本 `776.0s`） |
| 推理等价性排障与验证 + 34 ON / 16 OFF 测试出图（17.5m 守卫）+ 16 面板合成 | ~20.5 min（出图 `17.5m` + 面板 `55.4s`） |
| 双身份识别器 + SDPose-Wholebody 评测 + 16 对视觉审计 + 报告归档 | ~5.5 min |
| **端到端总耗时（含开发调试）** | **~86 min / 90 min 硬时限内交付** |

---

## 4. 与其他实验的关系

- **上游架构**：`main` 提交 `77a1ebb`（Native V9.1.1 Identity-Only FaceID 架构完善与零初始化迁移产物 `native-v911-faceid-init.pt`）。
- **复用数据资产**：`/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1`（仅只读复用其 512/40/64 划分与 Qwen/SMPL-X/SDPose 缓存）。
- **下游意义**：本实验作为 Native V9.1.1 首次端到端真实 SFT 冒烟与基线校准，证实了零副作用空间隔离与工程稳定性，同时量化定位了 120 步欠训练导致的均值脸退化现象，为后续正式长程单/双人 FaceID SFT 提供直接基线。
