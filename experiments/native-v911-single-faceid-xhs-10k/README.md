# Native V9.1.1 单人 FaceID 扩规模 10,000 步正式 SFT（小红书全量严格 SFT）

## 1. 实验目的

承接前次 192 对 × 120 updates 快速试点（`experiments/native-v911-single-faceid-xhs-90min/`，已证实架构零副作用隔离成立，但 120 步严重欠训练导致 `Glint -0.0570 / w600k -0.0373`），本实验将小红书单人严格 SFT 数据规模扩大 **28.8 倍**（`5,527` 对 / `921` 唯一 note）、训练预算扩大 **83.3 倍**（`10,000 updates` × `eff_batch=4` = `40,000` 样本步 ≈ `7.24 epoch`），在最新 **Native V9.1.1（`NativeFullRuntimeV91` + Identity-Only FaceID Adapter）** 上验证纯 Flow-Matching（FM）速度场 SFT 能否在独立留出集 `test_64` 上稳定超越 FaceID OFF 基线，并拆解长程训练后的身份保持、姿态对齐与空间隔离边界。

---

## 2. 数据、权重、工程配置与目录产物

服务器主落盘目录：`/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/`

### 2.1 全量小红书单人严格 SFT 数据（零 val/test 泄漏）

来源：`/data/shangguanrz/datasets/xiaohongshu(single-rl)/`（共 `10,882` 单人配对，已具备 `sdpose_opt` SMPL-X 与 SDPose 134 关键点几何）。

按 `AGENTS.md` 第 7 节严格 SFT 门限（`bg_sim >= 0.83`、`l1_bg <= 26`、`person_col_sim >= 0.52`、`face_sim >= 0.38`）并剔除 `xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1` 的全部 **36 个 val/test 留出 note** 后：

- **训练集（`data/train_full.jsonl`）**：**`5,527` 对**严格 SFT 样本，覆盖 **`921` 个唯一小红书 note**（`4,309` 唯一帧；剔除 17 例 GlintR100 身份不符与 3 例无效目标脸 ROI；GlintR100 源-目标对余弦均值 **`0.6916`**，目标脸平均 **`23.1` tokens**）。
  - 来源分布：`picv5_rl` 2,515 / `author2` 1,386 / `picv4_rl` 631 / `sft_single` 542 / `picv3` 432 / `author1` 21。
  - 采用 **Note 均衡采样（`NoteBalancedSampler`）** 按 921 个唯一 note 均匀轮转，避免高频博主主导梯度。
- **验证留出集（`data/val_40.jsonl` / `data/val_16.jsonl`）**：复用 `expanded-v1` 的 40 对验证集及其中均匀抽样的 16 对，用于第 500 及每 1,000 updates 双识别器选点。
- **测试留出集（`data/test_64.jsonl`）**：复用 `expanded-v1` 的 **64 对（20 个唯一 note）** 独立测试集，训练与选点期间全程不触碰，仅在选定验证最优 checkpoint 后执行一次性最终评测。
- **零泄漏校验**：`holdout_note_overlap = 0`。

### 2.2 锁定权重、训练参数与低内存流式重构

| 项 | 值 |
|---|---|
| 架构 | Native V9.1.1（`native_full_v91`，旧 Face Geometry / DINO Texture / Detail Bridge 永久关闭） |
| 初始化权重 | `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-faceid-init-20261206/native-v911-faceid-init.pt`（SHA256 `0dcd568952e10ca56388d576574190e77f41573bf34c9955210948d72ceed7c6`） |
| 冻结基座 | `/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`（SHA256 `ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5`） |
| 可训练范围 | `profile='faceid-only'`（仅 `faceid_adapter.*`，`72,644,675 / 323,593,507` 参数，FP32；其余 **976 个张量全部冻结**） |
| 硬件与并行 | 双卡 RTX 6000D（`CUDA_VISIBLE_DEVICES=1,2`，`torchrun --nproc_per_node=2 --dist-backend gloo` 打包梯度平均，绕过宿主机 NVML 驱动不匹配；峰值显存 **`18.57 GB/GPU`**） |
| 低内存流式 I/O | 第 500 步后从 `--cache-capacity 512`（双卡常驻约 `96.4 GB` RSS 压满宿主机内存与 Swap）切换为 `--cache-capacity 0` + `MicroStepPrefetcher(prefetch=2)` + `val_16` 按需加载 + 每 25 步 `gc.collect()`，双卡总 RSS 降至 **`~8.3 GB`（-91%）**，步速稳定 **`4.2–4.5 s/update`** |
| 训练步数与批大小 | `max_updates=10,000`，`micro_batch=1/GPU`，`grad_accum=2` → **有效 batch = 4**（累计 `40,000` 样本步 ≈ `7.24 epoch`），总耗时 **`15.98 h`** |
| 优化器与学习率 | `AdamW(lr=1e-4, wd=0.01)`，`warmup=200` + Cosine 衰减 `1e-4 → 1e-5`，`max_grad_norm=1.0`，`seed=42` |
| 损失与控制配置 | `0.3 * global_fm + 0.7 * face_roi_fm`（无羽化目标脸 ROI Loss Mask vs `kernel=3` 羽化 FaceID 注入 Mask）；`ControlConfigV91.v91_default()`；`faceid_strength=1.0`、`poselink_strength=1.0`、`contact_hand_strength=0.25` |

### 2.3 仓内脚本与服务器关键产物

- 数据准备：`scripts/data/prepare_v911_single_xhs_10k.py`
- 双卡 10,000 步训练：`scripts/train/train_qwen21_native_full_v911_faceid_10k.py`
- 独立 `test_64` 生成与双识别器 + SDPose 评测：`scripts/run/eval_v911_single_faceid_test.py`
- 关键权重与评测目录（服务器）：
  - **验证最优权重（`test_64` 评测对象）**：`checkpoints/step_07000.pt`（SHA256 `ccc2557ae8cd8f0547546d3b89b81f734c3da2ae1a2ea1a19a87f277e71a2f0c`）
  - **末步完整权重**：`checkpoints/final.pt`（SHA256 `114ee5d8b1a5f39f99b94d152132288426ba3fa975ee9b3bde06a7548387c805`，共留存 `step_00500`–`step_10000` 每 250 步共 41 个 checkpoint）
  - **验证曲线与对比图**：`val_history.jsonl`、`val_monitor/val16_off_summary.json`、`val_monitor/board_step_XXXXX.jpg`
  - **`test_64` 最终评测全套产物**：`final_test_eval_step7000/`（含 64 张 ON 图、64 张 OFF 图、64 张 5 列对比面板 `panels/*_panel.png`、`visual_boards/board_test64_{top8_gains,worst8_regressions}.jpg`、`face_metrics.json`、`sdpose_metrics.json`、`summary_metrics.json`、`generation_manifest.json`）

---

## 3. 完整实验结果

### 3.1 训练完整性、零漂移审计与推理等价门禁

- **2-Update 梯度门禁（训练前）**：零初始化等价 `init_diff = 0.0`；Update 1 仅 `up.weight` 非零；Update 2 五组子模块（`up`/`resampler`/`down`/`kv`/`semantic_gate`）全部收到有效非零梯度。
- **10,000 步终态冻结审计（`train_summary.json`）**：全部 **976 个冻结张量** `frozen_weight_max_abs_delta = 0.0`、`drifted = []`、`grad_leaks = []`、`strict_readback = true`；可训练 `faceid_adapter` 权重 L2 变化量 `faceid_weight_l2_delta = 33.456147`。
- **`test_64` 推理零退化等价校验（`generation_manifest.json`）**：`step_07000.pt` 在 `faceid_strength=0.0` 与零初始化权重在 `faceid_strength=1.0` 单步速度场完全一致（`baseline_equivalence_max_latent_diff = 0.0`、`baseline_equivalence_max_pixel_diff = 0`）。

### 3.2 `val_16` 全程双识别器收敛曲线与选点（验证最优：`step_07000`）

`val_16` FaceID OFF 基线（`val16_off_summary.json`）：GlintR100 `0.2286` | 独立 `w600k_r50` `0.2232` | 人脸检出率 `1.0000` | 锐度 `63.32` | 背景 L1 vs GT `40.428`。

| Update | GlintR100 (`Δ vs OFF`) | 独立 `w600k_r50` (`Δ vs OFF`) | 检出率 | Face 锐度 | 背景 L1 vs GT |
|---:|---:|---:|---:|---:|---:|
| OFF 基线 | 0.2286 (0.0000) | 0.2232 (0.0000) | 1.0000 | 63.32 | 40.428 |
| 500 | 0.1999 (-0.0287) | 0.2290 (+0.0058) | 1.0000 | 62.76 | 40.328 |
| 1,000 | 0.2186 (-0.0100) | 0.2386 (+0.0154) | 1.0000 | 62.53 | 40.256 |
| 2,000 | 0.2174 (-0.0112) | 0.2406 (+0.0174) | 1.0000 | 60.74 | 40.301 |
| 3,000 | 0.2081 (-0.0205) | 0.2355 (+0.0123) | 1.0000 | 60.64 | 40.174 |
| 4,000 | 0.2293 (+0.0007) | 0.2473 (+0.0241) | 1.0000 | 59.47 | 40.145 |
| 5,000 | 0.2401 (+0.0115) | 0.2463 (+0.0231) | 1.0000 | 60.54 | 40.165 |
| 6,000 | 0.2274 (-0.0012) | 0.2352 (+0.0120) | 1.0000 | 60.22 | 40.057 |
| **7,000 ★** | **0.2500 (+0.0214)** | **0.2500 (+0.0268)** | **1.0000** | **59.71** | **40.166** |
| 8,000 | 0.2461 (+0.0175) | 0.2437 (+0.0205) | 1.0000 | 59.11 | 40.175 |
| 9,000 | 0.2265 (-0.0021) | 0.2357 (+0.0125) | 1.0000 | 58.56 | 40.244 |
| 10,000 | 0.2370 (+0.0084) | 0.2425 (+0.0193) | 1.0000 | 57.91 | 40.355 |

- **`val_16` 趋势与目视审计**：`4,000` 步起双识别器均转正，**`step_07000`** 同时取得 GlintR100（`+0.0214`）与 `w600k_r50`（`+0.0268`）双峰值；`8,000–10,000` 步出现轻度过拟合与脸部锐度缓降（`59.71 → 57.91`）。`val_monitor/board_step_07000.jpg` 与 `board_step_10000.jpg` 独立目视审计确认 `step_07000` 在 3/4 哨兵样本上比 OFF 更接近源脸、无表情锁死/ROI 接缝，锁定为最终 `test_64` 评测权重。

### 3.3 `test_64` 最终独立留出集全量评测（`step_07000.pt`, `N=64` 配对）

评测口径：主识别器 `antelopev2/glintr100.onnx` + 独立第二识别器 `buffalo_l/w600k_r50.onnx`；姿态统一使用 **SDPose-Wholebody + YOLO11x**（`pose_backend=sdpose`、`order=geometry`、`score_threshold=0.30`、`seed=42`）。

| 指标（`test_64`, `N=64` 严格配对） | FaceID OFF | FaceID ON (`step_07000`) | Δ (ON − OFF) | 逐样本中位数 Δ / 胜率 |
|---|---:|---:|---:|---|
| **Source ID Cosine (GlintR100)** | **0.2723** | 0.2508 | **-0.0215** | **`+0.0033`**（胜 **35/64 = 54.7%**） |
| **Source ID Cosine (独立 `w600k_r50`)** | **0.2682** | 0.2560 | **-0.0122** | `-0.0196`（胜 27/64 = 42.2%） |
| 人脸检出率 | 1.0000 | 1.0000 | 0.0000 | 64/64 全检出 |
| Face ROI 锐度（112² LapVar） | 75.4680 | **77.2033** | **+1.7353 (+2.3%)** | `-0.1677`（胜 31/64） |
| **Target GT 5 点人脸关键点 NME (diag)** | 0.0429 | **0.0182** | **-0.0247 (-57.6%)** | **`-0.0171`**（改善 **63/64 = 98.4%**） |
| 人物检出率（SDPose） | 1.0000 | 1.0000 | 0.0000 | 64/64 全检出 |
| Body17 PCK@0.10（SDPose） | **0.9640** | 0.9593 | -0.0047 | `0.0000`（53 平 / 4 胜 / 7 负） |
| 手部检出率（SDPose） | **0.9844** | 0.9766 | -0.0078 | 几乎持平 |
| **Hand42 PCK@0.20（SDPose）** | 0.5498 | **0.5736** | **+0.0238 (+4.3%)** | `0.0000`（26 胜 / 17 负 / 21 平） |
| 背景 L1 vs GT | **44.6865** | 44.9349 | +0.2484 | `+0.0934` |
| 背景 L1 vs Source（`n=63` 有效） | **35.4838** | 37.5225 | +2.0387 | `+0.9007`（受 1 例极端漂移 `+30.39` 拉高） |

与 192 对 × 120 步试点相比，扩规模至 5,527 对 × 7,000 步后，两项身份差距均缩小约 62%–67%（`Glint: -0.0570 → -0.0215`、`w600k: -0.0373 → -0.0122`），人脸锐度转正（`+1.74`）、手部 PCK 提升（`+0.0238`）、GT 人脸 5 点对齐误差暴降 **57.6%**，但 **`test_64` 均值仍未跑赢 FaceID OFF**。

### 3.4 逐样本分层、Note 分布与 Top-8 / Worst-8 目视诊断（核心机制发现）

1. **显著的基线分层效应（Pearson `r(OFF, Δ) = -0.403` Glint / `-0.405` w600k；双识别器 Δ 相关性 `r = +0.803`）**：
   - **`OFF Glint < 0.20`（`n=23` 难样本）**：`Δ Glint = +0.0235`（胜 **17/23 = 73.9%**），`Δ w600k = +0.0225`（胜 **14/23 = 60.9%**）——这与基线较低的 `val_16`（`OFF=0.2286`）表现高度一致。
   - **`OFF Glint 0.20–0.30`（`n=11`）**：`Δ Glint = -0.0286`（6/11），`Δ w600k = -0.0169`（4/11）。
   - **`OFF Glint 0.30–0.40`（`n=20`）**：`Δ Glint = -0.0209`（11/20），`Δ w600k = -0.0198`（8/20）。
   - **`OFF Glint >= 0.40`（`n=10` 高基线样本）**：**`Δ Glint = -0.1183`（仅 1/10 胜）**，**`Δ w600k = -0.0716`（仅 1/10 胜）**。
2. **单 Note 极端集中效应**：`test_64` 覆盖 20 个唯一 note，其中 **11/20 个 note 在 Glint 与 w600k 上均为正增益**；但仅 **`note 69e1f95c`（`n=6`，全为深帽檐+黑发遮颊低头姿态）** 均值暴跌 `Δ Glint = -0.1863 / Δ w600k = -0.1371`，**单个 note 就占了全集 Glint 降幅的 81.4% 与 w600k 降幅的 >100%**（剔除该 note 后其余 19 note / 58 对：`Δ Glint = -0.0044`、`Δ w600k = +0.0007`）。
3. **Top-8 增益与 Worst-8 退化 5 列对比板目视审计（`visual_boards/board_test64_{top8_gains,worst8_regressions}.jpg`）**：
   - **机制 A（核心发现：强姿态/位置对齐 vs 弱跨姿态身份锚定）**：由于 FaceID Adapter 通过目标 `face_roi_mask` 注入并在 `0.3*global_fm + 0.7*face_roi_fm` 下优化，63/64 样本的 5 点人脸对齐大幅收紧（`NME 0.0429 → 0.0182`）。当 OFF 未能跟上目标转头/低头/手托腮姿态而“偷懒”保留源图正面视角时（如 `pair_123_69cf2df4` `lmk 0.0655→0.0104`、`pair_1224_6a8c1c0f` `lmk 0.1645→0.0392` 且 `hand_pck 0.405→0.929`、`69e1f95c` ×3 低头入帽檐阴影），ON 忠实把头转进更难的 3/4 侧脸或遮挡姿态，反而暴露了 **FaceID 分支在跨角度/遮挡下维持个体辨识度的信号过弱**，五官略向“泛化均值脸”退化；相反在 OFF 姿态跑偏的样本（`pair_572`/`780`/`606`/`537`/`1017`）上 ON 姿态与相似感同步变好。
   - **机制 B（纯 FM 速度损失的身份梯度不足）**：在姿态与背景几乎不动的干净对齐样本上（如 `pair_1299_69f9bcc4` `nonface_L1=2.3`，`lmk 0.026→0.018`），双识别器仍同步跌 `-0.139`。根因在于 SFT 时 Qwen 原生 `source` 参考图始终 100% 完整可见，冻结主干可直接抄源图人脸，FaceID Adapter 缺乏必须从 GlintR100 token 解码个体细粒度特征的梯度压力，只学成了“目标 ROI 定位器 + 数据集平均脸先验”。
   - **机制 C（非局部背景漂移 / 空间外泄）**：所有样本均**无局部人脸 ROI 接缝**，但在权重 L2 增长至 ~25–33 后，早期 DiT 自注意力会将脸部残差扰动扩散到整图，偶发全局光影偏暗（`pair_606_69a1723f` `bg_src +5.99`）甚至整图背景林木重新排布（`pair_1084_692567f3` `bg_src 15.67 → 46.06`、`+30.39`，全图 `48.8%` 像素 L1>20，系拉高 `bg_l1_vs_src` 均值 `+2.04` 的首要离群点）。

---

## 4. 与其他实验的关系与下一步明确方向

- **上游试点**：`experiments/native-v911-single-faceid-xhs-90min/`（192 对 × 120 updates 快速冒烟）。
- **复用留出集**：`xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1` 的 `val_40` / `test_64`（只读复用，严格零泄漏）。
- **本实验结论对下游路线的决定性意义**：已排除“数据太小”与“步数不够”两个假设（扩到 5,527 对 × 10,000 步后，纯 FM 速度 SFT 的性能天花板清晰可见：它能成为极强的无接缝人脸姿态对齐器，却无法单独在 `test_64` 均值上超越 Qwen 原生 Source 注意力）。
- **下一步高杠杆改进方案（按优先级）**：
  1. **显式身份损失 / 在线 FaceID RL（基于 `step_07000.pt` 或新 SFT）**：在 FM 损失外加入可微一步/少步去噪解码后的 ArcFace/GlintR100 余弦损失，或直接以 `step_07000.pt` 为起点接入现有 Guarded-GDPO 在线 RL（用 GlintR100/独立人脸奖励 + `bg_l1_vs_src` 背景保持约束直接优化身份余弦，同时抑制 `pair_1084` 类背景外泄）。
  2. **训练期 Source 人脸条件 Dropout（Conditioning Dropout）**：在 SFT 中以一定概率（如 50%–70%）对 Qwen 输入 `source` 参考图的人脸区域做马赛克/遮罩，迫使模型无法偷懒依赖原生源图人脸注意力，必须从 `faceid_adapter` 的 GlintR100 tokens 解码出精确个体五官。
  3. **低成本立即可测诊断**：先在 `step_07000.pt` 上做 `faceid_strength ∈ {0.4, 0.6, 0.8, 1.0}` 推理强度扫描（以及仅中后期去噪步注入 `t <= 0.7` 抑制早期背景布局外泄），验证能否在不重训的前提下立刻消除 `pair_1084` 背景重排与 `OFF >= 0.40` 高基线过拉问题。
