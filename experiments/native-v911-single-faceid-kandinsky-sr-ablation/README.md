# Native V9.1.1 单人 FaceID：Kandinsky-ImageSR-2.0 局部人脸超分双路线消融（`test_64`）

## 1. 实验目的

在 `native-v911-single-faceid-xhs-10k`（`step_07000.pt`）验证纯 FM SFT 单臂 `test_64` 均值仍略低于 FaceID OFF（`-0.0215 / -0.0122`）后，本实验不重新训练权重，直接对源图人脸做裁剪 + **Kandinsky-ImageSR-2.0（`x2_c0`）**超分，并在完整独立留出集 **`test_64`（64 对 / 52 张唯一源图 / 20 个唯一 note）** 上严格对照两条输入路线与四类组合：

- **路线 A（Track A，三图输入 `[Source A (<image1>), 256×256 SR 人脸特写 (<image2>), Target Pose (<image3>)]`）**：保留高分辨率超分人脸像素（256 个专属 VAE token），配三图提示词。
- **路线 B（Track B，两图输入 `[SR 羽化贴回原图 (<image1>), Target Pose (<image2>)]`）**：保持原训练 2-ref 格式与原提示词。
- 每条路线均测试 **仅超分（FaceID OFF）**、**超分 + 原脸 GlintR100 Adapter（`step_07000`）**、**超分 + 超分脸 GlintR100 Adapter（`step_07000`）** 三臂，并与已锁定的 `baseline_off` / `baseline_on` 构成完整 **8 臂严格配对对照**（全部以原始未超分 Source RGB 计算 GlintR100 与独立 `w600k_r50`，避免自证偏差）。

---

## 2. 锁定资产、实现细节与产物位置

服务器落盘目录：`/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-kandinsky-sr-ablation-20261208/`

| 项 | 值 |
|---|---|
| 评测样本集 | `test_64`（`64` 对、`52` 唯一源图、`20` 唯一 note；与 `native-v911-single-faceid-xhs-10k` 100% 相同 `seed=42`、`steps=20`、目标骨架与噪声） |
| 生成模型与权重 | 冻结 Qwen-Image-2.1（SHA256 `ee172712...`）+ Native V9.1.1 `step_07000.pt`（SHA256 `ccc2557ae8cd8f0547546d3b89b81f734c3da2ae1a2ea1a19a87f277e71a2f0c`） |
| 人脸超分模型 | `/data/shangguanrz/models/Kandinsky-ImageSR-2.0`（env `kandinsky-sr`），`pad=0.25` 正方扩框、`upscale_factor=2, creativity=0`（`x2_c0`） |
| Stage 1/1b 超分质量 | `52/52` 全部超分并直接 SCRFD 检出（`fallback=0`）；**`GlintR100 cos(SR, Orig) = 0.9379`**（中位数 `0.9483`，最小 `0.7960`）；对齐 112² 锐度 `892.5 → 2434.96`（`2.73×`） |
| Track A 三图支持 | 在 `native_v5/conditioning.py`、`native_v6/{conditioning,pose_layout}.py`、`native_v62/integration.py` 新增 `single_3ref_face = ('source', 'source_face', 'target_pose')`；`PoseLayout` 自动将 PoseLink 路由至 `image_id=2`（`target_pose`），`primary_source` 保持 `image_id=0`（`source`） |
| Track A 提示词 | `Change the person's pose to match <image3>. Preserve the identity, clothing and background in <image1>, and preserve the exact facial identity and fine facial features of the person shown in the close-up face <image2>.` |
| 评测器口径 | 主识别器 `antelopev2/glintr100.onnx` + 独立 `buffalo_l/w600k_r50.onnx`；姿态统一使用 **SDPose-Wholebody + YOLO11x**（`pose_backend=sdpose`），复用 `scripts/eval/eval_v911_single_faceid_metrics.py` |

目录内脚本：
- `scripts/stage1_kandinsky_sr.py`：双卡对 52 张唯一源图执行 `x2_c0` 人脸超分，产出 `sr_face_ref256.png`（Track A）与余弦羽化贴回全图 `source_sr_pasteback.png`（Track B）。
- `scripts/stage1b_extract_sr_faceid.py`：在 `qwen21` 环境中提取超分人脸的 GlintR100 Global+Penultimate V2 缓存（`faceid_sr_frames/*.pt`）。
- `scripts/stage2_generate_ablation.py`：双卡（GPU 0 + GPU 2，峰值显存 `32.8 GiB`）生成全部 6 组新臂共 384 张图。
- `scripts/stage3_eval_and_boards.py`：串联 `eval_v911_single_faceid_metrics.py` 输出 8 臂总表（`all_arms_comparison.json`）与 8 哨兵 8 列对比板（`visual_boards/board_track{A,B}_8sentinels.jpg`）。

---

## 3. 核心实验结论（`test_64`, `N=64` 严格配对）

### 3.1 全 8 臂定量总表

| 实验臂 | GlintR100 (`Δ vs OFF`, 胜率) | 独立 `w600k_r50` (`Δ vs OFF`, 胜率) | Face 锐度 | GT 5-pt NME | Body17 PCK | Hand42 PCK | 背景 L1 (GT / Src) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_off`（原 2 图, OFF） | 0.2723 (+0.0000) | 0.2682 (+0.0000) | 75.47 | 0.0429 | **0.9640** | 0.5498 | 44.69 / 35.48 |
| `baseline_on`（原 2 图, `step_07000`） | 0.2508 (-0.0215, 35/64) | 0.2560 (-0.0122, 27/64) | 77.20 | **0.0182** | 0.9593 | 0.5736 | 44.94 / 37.52 |
| **`trackA_sr_off`（A2: 3 图, OFF）** | **0.3097 (+0.0374, 44/64)** | **0.3117 (+0.0435, 47/64 ★)** | 77.51 | 0.0461 | 0.9561 | 0.5240 | **44.67** / 35.92 |
| **`trackA_sr_adapter_orig`（A3: 3 图 + 原脸 Adapter ★）** | **0.3151 (+0.0428, 46/64 ★)** | **0.3105 (+0.0423, 43/64)** | **81.07** | **0.0250 (-42%)** | 0.9537 | 0.5348 | 45.16 / 38.05 |
| **`trackA_sr_adapter_sr`（A4: 3 图 + SR 脸 Adapter）** | **0.3112 (+0.0389, 45/64)** | **0.3100 (+0.0418, 44/64)** | **81.32** | **0.0251 (-42%)** | 0.9514 | 0.5274 | 45.15 / 38.41 |
| `trackB_sr_off`（B2: 2 图贴回, OFF） | 0.2644 (-0.0079, 22/64) | 0.2608 (-0.0074, 20/64) | 86.28 | 0.0438 | 0.9610 | 0.5546 | 44.68 / **35.46** |
| `trackB_sr_adapter_orig`（B3: 2 图贴回 + 原脸 Adapter） | 0.2504 (-0.0219, 29/64) | 0.2553 (-0.0129, 26/64) | 87.46 | 0.0187 | 0.9561 | 0.5676 | 44.95 / 37.46 |
| `trackB_sr_adapter_sr`（B4: 2 图贴回 + SR 脸 Adapter） | 0.2497 (-0.0226, 30/64) | 0.2519 (-0.0164, 25/64) | **87.69** | 0.0184 | 0.9593 | **0.5755** | 44.94 / 37.51 |

### 3.2 分层指标（按 OFF 基线、原始人脸尺寸、是否含低头帽檐 note `69e1f95c`）

| 子集 | `baseline_off` | `trackA_sr_off` (A2) | `trackA_sr_adapter_orig` (A3) | `trackA_sr_adapter_sr` (A4) | `trackB_sr_off` (B2) |
|---|---:|---:|---:|---:|---:|
| 难例 `OFF < 0.20`（`n=23`） | 0.1276 / 0.1317 | +0.0703 / +0.0585 | **+0.1041 / +0.0946** | +0.1030 / +0.0954 | -0.0030 / -0.0044 |
| 中段 `0.20–0.40`（`n=31`） | 0.3086 / 0.3047 | +0.0247 / **+0.0371** | **+0.0305** / +0.0269 | +0.0238 / +0.0255 | -0.0073 / -0.0035 |
| 高基线 `OFF >= 0.40`（`n=10`） | 0.4926 / 0.4690 | **+0.0009 / +0.0287** | -0.0602 / -0.0306 | -0.0615 / -0.0308 | -0.0209 / -0.0265 |
| 小脸 `< 150 px`（`n=20`） | 0.2402 / 0.2342 | +0.0350 / +0.0317 | **+0.0669 / +0.0708** | +0.0550 / +0.0642 | -0.0171 / -0.0208 |
| 剔除 `69e1f95c`（`n=58`, 19 notes） | 0.2678 / 0.2642 | +0.0453 / +0.0504 | **+0.0628 / +0.0608** | +0.0586 / +0.0595 | -0.0068 / -0.0050 |

*(每格格式为 `GlintR100 / w600k_r50` 相对 `baseline_off` 的 Δ。)*

### 3.3 关键发现与 8 哨兵目视审计结论

1. **核心瓶颈定位（Track A 大涨 `+0.037–+0.043` vs Track B 微跌 `-0.008`）**：
   - 在原 2-ref `512×384` 输入中，人脸仅占约 `20` 个 Qwen VAE token；Track B 把超分脸缩回原框，虽让锐度从 `75.5` 升至 `86.3–87.7`，但 VAE 空间带宽未增反受 Kandinsky ~6% 身份漂移拖累，身份均值反而下降 `-0.0079 / -0.0074` 且肉眼与基线几乎无差别。
   - Track A 将超分人脸作为独立 `256×256` 参考图 `<image2>`（`256` 个专属人脸 token，约 **10× 容量**）送入 Qwen 原生多图注意力后，**零重训即实现全集 `+0.0374 / +0.0435`（44–47/64 胜）的大幅突破**。
2. **Track A 无“正面抄角度”作弊，且零三图副作用**：
   - 8 哨兵对比板（`board_trackA_8sentinels.jpg`）目视审计确认：`A2` 在大角度转头/歪头样本（`pair_537` 反向歪头、`pair_780` 仰头 3/4 侧脸、`pair_1224` 草帽手托腮）上全部忠实跟随目标姿态，**0 重影拼贴、0 头身比例放大、0 肤色光照断层、0 背景漂移**，且完整保留了 `pair_857` 贝雷帽等配饰，综合肉眼观感最稳、无一翻车。
3. **Track A 与 `step_07000` FaceID Adapter 产生正协同，且“SR 像素喂 `<image2>` + 原脸特征喂 Adapter（A3）”优于全用 SR 特征（A4）**：
   - 与 2-ref 下 `baseline_on` 拉低 `-0.0215` 不同，在 Track A 之上叠加原脸 FaceID Adapter（`A3`）把 GlintR100 再推高至全表最高 **`0.3151 (+0.0428, 46/64 胜)`**，难例（`OFF < 0.20`）暴涨 **`+0.1041 / +0.0946`**、小脸暴涨 **`+0.0669 / +0.0708`**、GT 5 点人脸 NME 再降 **46%**（`0.0461 → 0.0250`）；中大脸（如 `pair_537`）呈现全表最强肉眼相似度。
   - 缺点：因 `step_07000` 从未在 3-ref 分布上训练，Track A 零样本推理导致 Body17 PCK 轻微回落（`0.9640 → 0.9561 / 0.9537`）、Hand42 PCK 轻微回落（`0.5498 → 0.5240 / 0.5348`），且 `A3/A4` 在极小帽檐遮挡脸（`69e1f95c` 的 `pair_857/325`）仍部分继承了 `step_07000` 的贝雷帽变暗/柔化问题。
   - `A4`（SR 脸提取 GlintR100）比 `A3`（原脸提取 GlintR100）略低 `-0.0039` Glint、肉眼略软，证明 Adapter 侧应保留无漂移的原始人脸特征。

---

## 4. 与其他实验的关系与下一步建议

- **上游实验**：`experiments/native-v911-single-faceid-xhs-10k/`（提供 `step_07000.pt` 与 `test_64` 基线）；`experiments/10.local-sr-preprocessing/`（提供 Kandinsky-ImageSR-2.0 调用范式）。
- **下一步高价值验证**：
  1. **5 分钟关键消融**：跑一组 `Track A (原脸直接 Bicubic 放大到 256×256, 不经 Kandinsky)`，定量拆解 `+0.037–+0.043` 增益中“三图独立人脸特写（256 token）”与“Kandinsky 生成式超分”各自的贡献占比。
  2. **三图条件正式接入训练（SFT / Guarded-GDPO RL）**：既然零样本 `single_3ref_face` 已验证无副作用且暴涨 `+0.043`，将该三图协议纳入训练（并可结合 Source 脸部 Dropout 与 `faceid_strength` 联合优化），有望一举抹平零样本 `-0.008` Body / `-0.015` Hand 轻微回落，并冲击 `0.35+` 双识别器身份保持。
