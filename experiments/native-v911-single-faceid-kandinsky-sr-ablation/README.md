# Native V9.1.1 单人 FaceID：三图人脸特写与 Kandinsky-ImageSR-2.0 消融（`test_64`）

## 1. 实验目的

在 `native-v911-single-faceid-xhs-10k`（`step_07000.pt`）验证纯 FM SFT 单臂 `test_64` 均值仍略低于 FaceID OFF（`-0.0215 / -0.0122`）后，本实验不重新训练权重，直接在完整独立留出集 **`test_64`（64 对 / 52 张唯一源图 / 20 个唯一 note）** 上做 **10 臂严格配对消融**，系统验证两条输入路线并剥离“独立人脸特写三图”与“Kandinsky 生成式超分”的各自贡献：

- **路线 A（Track A，三图输入 `[Source A (<image1>), 256×256 人脸特写 (<image2>), Target Pose (<image3>)]`）**：
  - **Kandinsky SR 组（A2 / A3 / A4）**：`<image2>` 使用 Kandinsky-ImageSR-2.0（`x2_c0`）超分图；
  - **Bicubic 对照组（A2-Bicubic / A3-Bicubic）**：`<image2>` 仅使用原始人脸裁剪直接 Bicubic 放大到 256×256（**零额外超分模型**），与 SR 组仅差这一单一变量。
- **路线 B（Track B，两图输入 `[SR 羽化贴回原图 (<image1>), Target Pose (<image2>)]`）**：B2 / B3 / B4，保持原训练 2-ref 格式与原提示词。
- 与既有 `baseline_off` / `baseline_on` 共 **10 臂**（全部以原始未超分 Source RGB 计算 GlintR100 与独立 `w600k_r50`，避免自证偏差）。

---

## 2. 锁定资产、实现细节与产物位置

服务器落盘目录：`/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-kandinsky-sr-ablation-20261208/`

| 项 | 值 |
|---|---|
| 评测样本集 | `test_64`（`64` 对、`52` 唯一源图、`20` 唯一 note；与 `native-v911-single-faceid-xhs-10k` 100% 相同 `seed=42`、`steps=20`、目标骨架与噪声） |
| 生成模型与权重 | 冻结 Qwen-Image-2.1（SHA256 `ee172712...`）+ Native V9.1.1 `step_07000.pt`（SHA256 `ccc2557ae8cd8f0547546d3b89b81f734c3da2ae1a2ea1a19a87f277e71a2f0c`） |
| 人脸超分模型 | `/data/shangguanrz/models/Kandinsky-ImageSR-2.0`（env `kandinsky-sr`），`pad=0.25` 正方扩框、`upscale_factor=2, creativity=0`（`x2_c0`） |
| Stage 1/1b 超分质量 | `52/52` 全部超分并直接 SCRFD 检出（`fallback=0`）；`GlintR100 cos(SR, Orig) = 0.9379`（中位数 `0.9483`，最小 `0.7960`）；对齐 112² 锐度 `892.5 → 2434.96`（`2.73×`） |
| Track A 三图支持 | 在 `native_v5/conditioning.py`、`native_v6/{conditioning,pose_layout}.py`、`native_v62/integration.py` 新增 `single_3ref_face = ('source', 'source_face', 'target_pose')`；`PoseLayout` 自动将 PoseLink 路由至 `image_id=2`（`target_pose`），`primary_source` 保持 `image_id=0`（`source`） |
| Track A 提示词 | `Change the person's pose to match <image3>. Preserve the identity, clothing and background in <image1>, and preserve the exact facial identity and fine facial features of the person shown in the close-up face <image2>.` |
| 评测器口径 | 主识别器 `antelopev2/glintr100.onnx` + 独立 `buffalo_l/w600k_r50.onnx`；姿态统一使用 **SDPose-Wholebody + YOLO11x**（`pose_backend=sdpose`），复用 `scripts/eval/eval_v911_single_faceid_metrics.py` |

目录内脚本：
- `scripts/stage1_kandinsky_sr.py`：双卡对 52 张唯一源图执行 `x2_c0` 人脸超分，产出 `sr_face_ref256.png`（Track A）与余弦羽化贴回全图 `source_sr_pasteback.png`（Track B）。
- `scripts/stage1b_extract_sr_faceid.py`：在 `qwen21` 环境中提取超分人脸的 GlintR100 Global+Penultimate V2 缓存（`faceid_sr_frames/*.pt`）。
- `scripts/stage2_generate_ablation.py`：双卡生成 Track A SR（A2/A3/A4）与 Track B SR（B2/B3/B4）共 384 张图。
- `scripts/stage2b_bicubic_control.py`：双卡生成 Track A Bicubic-256 严格对照（`trackA_bicubic_off`、`trackA_bicubic_adapter_orig`）共 128 张图。
- `scripts/stage3_eval_and_boards.py`：串联 `eval_v911_single_faceid_metrics.py` 输出 10 臂总表（`all_arms_comparison.json`）与三张 8 哨兵 8 列对比板（`visual_boards/board_{trackA,trackB,bicubic_vs_sr}_8sentinels.jpg`）。

---

## 3. 核心实验结论（`test_64`, `N=64` 严格配对）

### 3.1 全 10 臂定量总表

| 实验臂 | GlintR100 (`Δ vs OFF`, 胜率) | 独立 `w600k_r50` (`Δ vs OFF`, 胜率) | Face 锐度 | GT 5-pt NME | Body17 PCK | Hand42 PCK | 背景 L1 (GT / Src) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_off`（原 2 图, OFF） | 0.2723 (+0.0000) | 0.2682 (+0.0000) | 75.47 | 0.0429 | **0.9640** | 0.5498 | 44.69 / 35.48 |
| `baseline_on`（原 2 图 + `step_07000`） | 0.2508 (-0.0215, 35/64) | 0.2560 (-0.0122, 27/64) | 77.20 | **0.0182** | 0.9593 | 0.5736 | 44.94 / 37.52 |
| **`trackA_bicubic_off`（A2-Bicubic: 3 图原脸256, OFF ★推荐视觉）** | **0.3177 (+0.0454, 47/64 ★)** | **0.3173 (+0.0491, 48/64 ★)** | 74.51 | 0.0467 | 0.9471 | 0.5195 | 44.69 / 35.96 |
| **`trackA_bicubic_adapter_orig`（A3-Bicubic: 3 图原脸256 + Adapter ★最高分）** | **0.3257 (+0.0534, 45/64 ★)** | **0.3237 (+0.0554, 46/64 ★)** | 77.54 | 0.0255 | 0.9470 | 0.5170 | 45.10 / 38.26 |
| `trackA_sr_off`（A2-SR: 3 图SR256, OFF） | 0.3097 (+0.0374, 44/64) | 0.3117 (+0.0435, 47/64) | 77.51 | 0.0461 | 0.9561 | 0.5240 | **44.67** / 35.92 |
| `trackA_sr_adapter_orig`（A3-SR: 3 图SR256 + 原脸 Adapter） | 0.3151 (+0.0428, 46/64) | 0.3105 (+0.0423, 43/64) | 81.07 | 0.0250 | 0.9537 | 0.5348 | 45.16 / 38.05 |
| `trackA_sr_adapter_sr`（A4-SR: 3 图SR256 + SR脸 Adapter） | 0.3112 (+0.0389, 45/64) | 0.3100 (+0.0418, 44/64) | 81.32 | 0.0251 | 0.9514 | 0.5274 | 45.15 / 38.41 |
| `trackB_sr_off`（B2: 2 图贴回, OFF） | 0.2644 (-0.0079, 22/64) | 0.2608 (-0.0074, 20/64) | 86.28 | 0.0438 | 0.9610 | 0.5546 | 44.68 / **35.46** |
| `trackB_sr_adapter_orig`（B3: 2 图贴回 + 原脸 Adapter） | 0.2504 (-0.0219, 29/64) | 0.2553 (-0.0129, 26/64) | 87.46 | 0.0187 | 0.9561 | 0.5676 | 44.95 / 37.46 |
| `trackB_sr_adapter_sr`（B4: 2 图贴回 + SR脸 Adapter） | 0.2497 (-0.0226, 30/64) | 0.2519 (-0.0164, 25/64) | **87.69** | 0.0184 | 0.9593 | **0.5755** | 44.94 / 37.51 |

### 3.2 关键分层对比（Bicubic 3 图 vs Kandinsky SR 3 图，相对 `baseline_off` 的 `Glint / w600k` 增量）

| 子集 | `baseline_off` | `A2-Bicubic` | `A2-SR` | `A3-Bicubic+ID` | `A3-SR+ID` |
|---|---:|---:|---:|---:|---:|
| 难例 `OFF < 0.20`（`n=23`） | 0.1276 / 0.1317 | +0.0831 / +0.0717 | +0.0703 / +0.0585 | **+0.1197 / +0.1181** | +0.1041 / +0.0946 |
| 中段 `0.20–0.40`（`n=31`） | 0.3086 / 0.3047 | +0.0268 / +0.0361 | +0.0247 / +0.0371 | **+0.0384** / +0.0316 | +0.0305 / +0.0269 |
| 高基线 `OFF >= 0.40`（`n=10`） | 0.4926 / 0.4690 | **+0.0163 / +0.0370** | +0.0009 / +0.0287 | -0.0526 / -0.0148 | -0.0602 / -0.0306 |
| 小脸 `< 150 px`（`n=20`） | 0.2402 / 0.2342 | +0.0464 / +0.0362 | +0.0350 / +0.0317 | **+0.0964 / +0.1011** | +0.0669 / +0.0708 |
| 剔除 `69e1f95c`（`n=58`, 19 notes） | 0.2678 / 0.2642 | +0.0526 / +0.0571 | +0.0453 / +0.0504 | **+0.0734 / +0.0755** | +0.0628 / +0.0608 |

### 3.3 决定性机制结论与三张对比板目视审计

1. **100%+ 的身份增益来自“三图独立 256×256 人脸特写（256 个专属 VAE token）”，而非 Kandinsky 生成式超分**：
   - 在完全相同的三图框架下，**纯 Bicubic 裁剪三图全面反超 Kandinsky SR**：`A2-Bicubic` 比 `A2-SR` 高 **`+0.0080` Glint / `+0.0056` w600k**（`47–48/64` 胜，全三个基线分层均为正！）；`A3-Bicubic+ID` 比 `A3-SR+ID` 高 **`+0.0106` Glint / `+0.0132` w600k**，达到全 10 臂最高 **`0.3257 (+0.0534) / 0.3237 (+0.0554)`**，甚至在小脸子集（`<150px`）上反超 SR **`+0.030`**（因小脸经生成式超分更易脑补出轻微偏离原人的眼睫/五官细节）。
   - `board_bicubic_vs_sr_8sentinels.jpg` 目视审计确认：全图生成尺度下 Bicubic 与 SR 肉眼非常接近；Bicubic 肤色光照融合更自然、无微弱 AI 精修感、且省去整个 Kandinsky 模型与显存/耗时；SR 仅在极糊小脸（`pair_1299`/`pair_325`）上略有轻微清晰度优势（锐度 `77.5–81.1` vs `74.5–77.5`）。
2. **Track B（贴回原图 2 图）彻底证伪**：把超分脸缩回 `512×384` 原框，人脸仍只占 ~20 个 VAE token，仅提升锐度（`86.3–87.7`）却因 Kandinsky 6% 身份漂移导致身份掉 `-0.0079 / -0.0074`，肉眼与基线几乎无差异。
3. **三图无“正面抄角度”作弊，但零样本三图带来轻微 Body/Hand 回落**：
   - 8 哨兵目视审计确认 `A2-Bicubic` 与 `A2-SR` 均忠实跟随目标转头/歪头/遮挡姿态，**0 重影拼贴、0 头大比例失真、0 肤色断层、0 背景漂移**；`A2-Bicubic` 综合肉眼观感最稳、最推荐直接作为零样本推理默认方案。
   - `A3-Bicubic+ID` 在双识别器上冲至全表最高（难例 `+0.1197 / +0.1181`），但在极小帽檐遮挡脸（`pair_325`/`pair_857`）仍部分继承 `step_07000` 权重本身的局部扭曲/变暗。
   - 因为模型从未在 `single_3ref_face` 上训练过，零样本三图使 Body17 PCK 轻微降至 `0.9471`（Bicubic）/ `0.9561`（SR）、Hand42 PCK 降至 `0.5195–0.5348`（目视 8 哨兵未见明显身体姿态崩坏）。

---

## 4. 与其他实验的关系与下一步路线

- **上游实验**：`experiments/native-v911-single-faceid-xhs-10k/`（提供 `step_07000.pt` 与 `test_64` 基线）；`experiments/10.local-sr-preprocessing/`（Kandinsky-ImageSR-2.0 调用范式）。
- **明确工程决策**：**放弃常规接入 Kandinsky 超分，直接采用「零成本三图 Bicubic 256×256 人脸裁剪（`single_3ref_face`）」路线**（Kandinsky 仅保留作为极低分糊脸的可选离线增强）。
- **下一步最高杠杆动作**：将 **`single_3ref_face`（源图 + 256×256 原始人脸裁剪 + 目标骨架）** 正式纳入 Native V9.1.1 训练（SFT 或 Guarded-GDPO 在线 RL）—— 既能立刻把零样本三图损失的 Body17（`-0.017`）与 Hand42（`-0.030`）满血拉回 `0.964+ / 0.57+`，又能让 FaceID Adapter 学会与 `<image2>` 人脸特写原生协同，冲击 **`0.35+`** 双识别器身份保持。
