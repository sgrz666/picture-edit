# Native V9 解耦控制架构：权重审计、残差诊断与 E0–E5 第一阶段推理消融

## 1. 实验目的

在不重新训练的前提下，基于现有 Native V8 实训权重完成两项验证：
1. 读取磁盘实际 V8 checkpoint 中的已学习 `NativeStrengthController`、`PoseLink` 与 Contact Hand V3 `TypedDenoiseGate` 参数，并在服务器上实测分阶段、分区域（`global`/`face_roi`/`hand_roi`/`body_only_roi`）的相对残差幅度 $R_b(l,\sigma)$、同空间分支余弦相似度 $C_{ij}$ 及固定输入开关对照下的手部 Block 输出影响。
2. 在锁定同一 V8 checkpoint、Prompt、Seed、初始噪声与采样器的前提下，运行 E0–E5 六臂推理消融，以官方 SDPose-Wholebody + YOLO11x 与 AntelopeV2（SCRFD-10G + GlintR100）量化验证时序解耦、空间控制权分配与残差幅度约束对双人全身、手部与面部生成的影响。

## 2. 里面有什么

- `scripts/run_v9_ablation_sweep.py`：单次加载 Qwen-Image-2.1 与 `NativeFullRuntimeV9` 批量跑完指定 pair 与 E0–E5 消融臂，校验 checkpoint/基座/初始噪声 SHA256 一致性并记录 `DiagnosticsV9`（含 `probe_hand_block_impact`）。
- `scripts/eval_v9_ablation.py`：在 SDPose 评测环境中计算 Body17 PCK、Hands42 检出率/整图位置分/相对腕点局部手势分、Face68 关键点对齐、GlintR100 身份相似度（均值与最差人）、ROI 清晰度与 Source A 背景保持 L1，并生成视觉对照面板与残差诊断曲线。
- `report/eval_summary.json`：完整量化评测与 `DiagnosticsV9` 汇总结果（含 SDPose 权重与代码 SHA256 指纹）。
- `report/diagnostics_rms_and_cosine.png`：E0 基线在去噪进度 $1-\sigma$ 下的 `face_roi`/`hand_roi` 相对残差 $R_b$ 与同空间余弦相似度 $C_{ij}$ 曲线。
- `report/boards/board_<pair_id>.png`：6 组留出双人样本的 Source / Target GT / E0–E5 全图 + Face ROI 放大 + Hand ROI 放大对照板。
- 服务器完整生成图与逐样本 `diagnostics.json` 位于 `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v9-decoupled-control-ablation-20261206/output/`。

### 锁定资产与评测口径

- **锁定权重**：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-foundhand-20261205T175225Z/output/native-v8-foundhand-hand.pt`（SHA256 `c566d302a44697b838a60f24b2f1ba7fd7575700c4f0d94abd921e00a3999277`；继承 `bilibili20k-v7-dual192new.pt` 978 张量 + FoundHand 1,337 步 Contact Hand V3 239 张量，`strict_readback=true`）。
- **冻结基座**：`/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`（SHA256 `ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5`）。
- **留出样本**：`xiaohongshu-dual-sft-20261127-v1/production-parallel-v3/validation.jsonl` 中 6 个不同视频源双人样本（索引 `0, 3, 4, 10, 12, 13`：`pair_089_698ede2e`、`pair_013_69_69bfbe89`、`pair_026_6a_6adc927f`、`author1_video_sft_vpair_002_681b27b3`、`author3_video_sft_vpair_012_69b01a22`、`author3_video_sft_vpair_025_692d192b`），均具备 2 名有效人物、2 张可见人脸与 3–4 只有效手。
- **采样固定项**：`steps=20`、`seed=42`、`poselink_strength=1.0`、`contact_hand_strength=0.25`，每个样本 6 个臂均断言 `initial_noise_sha256` 与 `prompt_sha256` 完全一致。
- **骨架评分标准**：`pose_backend=sdpose`（SDPose-Wholebody + YOLO11x，134 槽位 `geometry` 序，关节阈值 `0.30`，漏检计作失分），面部身份使用 AntelopeV2（SCRFD-10G + GlintR100）。

## 3. 关键结论

### 3.1 实际 V8 权重参数审计（证实源码假设）

对 `native-v8-s0-verified.pt`（`b6c83bf3...`）与 `native-v8-foundhand-hand.pt`（`c566d302...`）实读确认：
- 两份权重均保持 `strength_preset='constant'`、`schedules=()`、`strength.prior=1.0`，未开启任何前期姿态/后期细节时序分工。
- `NativeStrengthController.log_group_gain` 几乎平坦：`body` $\exp(g) = [0.861, 0.944, 0.957, 0.922, 0.934, 0.994]$（最深层组 5 反而最大），且 `base.body.output_heads` 权重范数随深度递增（`11.14 → 18.23`）；`interaction_head.output_heads` 全为 `0.0`。
- `PoseLink.layer_log_gains` 跨 6 层（`5, 10, 15, 21, 26, 31`）均在 `0.9970–1.0007` 之间，无衰减。
- Contact Hand V3 的 `TypedDenoiseGate.phase_logits` 保持粗到细分工（`HAND` 早 `0.880` → 晚 `0.379`，`JOINT`/`CONTACT` 中 `0.880`，`SURFACE`/`APPEARANCE` 晚 `0.858`/`0.880`），FoundHand 训练后 `output.shared.weight` 范数由 S0 的 `1.716` 增至 `5.040`。

### 3.2 Phase-0 服务器逐步残差与开关探针诊断（E0 基线，6 样本均值）

- **后期 PoseLink 压倒面部与手部**：在 `face_roi` 内，$R_{\text{face}}$ 从早期 `0.0294` 跌至后期 `0.0153`，但 $R_{\text{poselink}}$ 从 `0.0363` 仅微降至 `0.0321`（后期仍为 `R_face` 的 **2.1 倍**、在 `hand_roi` 中达 `0.0328`）；$R_{\text{body}}$ 在 `face_roi`/`hand_roi` 后期仍维持 `0.0109`/`0.0120`。
- **固定输入开关对照探针（Post-Block 同空间测量）**：Contact Hand V3 在 Attention 归一化空间内 RMS 比为 `0.96–1.45`（单层峰值高达 `6.39`），经 Block 传出后在 `hand_roi` 的真实 Block 输出比 $R_{\text{hand}\to\text{block}}$ 为早 `0.0631` / 中 `0.0277` / 晚 `0.0392`（其中 L15 早期峰值达 `0.1688`）。
- **直接控制冲突证据**：在共享层 **L31** 的 `hand_roi` 内，同空间 $\cos(\Delta H_{\text{hand}\to\text{block}}, \Delta H_{\text{body}})$ 在早/中/晚三阶段持续为负（`-0.050` 至 `-0.060`），L15 后期也由正转负（`-0.010`）；同时 Attention 内的手部注入使后续 `body` 残差在 `hand_roi` 产生 `4.49%` 均值（L15 早期最高 `17.5%`）的二次扰动。

### 3.3 E0–E5 量化消融结果（6 留出双人样本均值）

| 臂 | 改动 | 2P 检出 | Body PCK@0.05 / @0.10 | Hand 检出 | Hand 位置 PCK | Hand 腕相对手势 PCK | Hand 置信度 | Face 检出 | Face ID 均值 / 最差人 | Face 关键点 PCK | Face 清晰度 | BG L1 (Source A) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0** | 原始 V8 基线 | 1.00 | 0.950 / 0.990 | 0.79 | 0.628 | 0.355 | 0.701 | 1.00 | 0.243 / 0.163 | 0.952 | 612.9 | 10.56 |
| **E1** | Body + PoseLink 后期衰减 | 1.00 | 0.950 / 0.990 | 0.79 | 0.638 | **0.370** | 0.699 | 1.00 | 0.265 / 0.189 | **0.961** | 655.2 | **10.48** |
| **E2** | E1 + Face 分支时序解耦与后期增强 | 1.00 | 0.950 / 0.990 | **1.00** | 0.686 | 0.364 | 0.749 | 1.00 | 0.266 / **0.207** | 0.945 | 649.7 | 10.63 |
| **E3** | E1 + Hand 外部时序调度 | 1.00 | 0.950 / 0.990 | 0.83 | 0.630 | 0.364 | 0.700 | 1.00 | 0.261 / 0.189 | 0.960 | 652.4 | **10.48** |
| **E4** | E2 + E3 + 软空间控制权分配 $\widetilde{M}_{\text{pose}}$ | 1.00 | 0.950 / 0.990 | **1.00** | 0.682 | 0.356 | **0.750** | 1.00 | **0.271 / 0.207** | 0.949 | 655.1 | 10.59 |
| **E5** | E4 + 实测校准残差上限（`body=0.025, pl=0.032, face=0.035, hand=2.0`） | 1.00 | **0.960 / 0.995** | **1.00** | **0.698** | 0.352 | **0.750** | 1.00 | 0.257 / 0.166 | 0.951 | **684.4** | **10.48** |

主要发现：
1. **E1 直接证实后期姿态过约束**：仅对 Body 与 PoseLink 做后期衰减，Body PCK 零回退（`0.950 / 0.990`），Face ID 均值 `+0.022`（`+9.1%`）、最差人 `+0.026`（`+16.0%`）、Face 清晰度 `+6.9%`、手部局部腕相对手势 PCK 达最高 `0.370`（`+4.2%`），背景 L1 降至 `10.48`。
2. **E4 综合表现最均衡**：结合时序解耦与目标可见 Face/Hand 软空间衰减后，后期 `face_roi` 内 $R_{\text{body}}$ 由 `0.0109` 降至 `0.0042`（`-61%`）、$R_{\text{poselink}}$ 由 `0.0321` 降至 `0.0092`（`-71%`），手部对 `body` 残差的二次扰动由 `4.49%` 降至 `4.08%`；获得最高 Face ID（均值 `0.271` `+11.5%`、最差人 `0.207` `+27.0%`）、`100%` 手部检出率（`0.79 → 1.00`）和 `0.750` 手部置信度。
3. **E5 验证峰值限幅收益与早期 PoseLink 阈值边界**：残差上限将 Body PCK（`0.960 / 0.995`）、Hand 位置 PCK（`0.698`）、Face 清晰度（`684.4`, `+11.7%`）与背景保持（`10.48`）全部推至全场最优，同时抑制了手部注意力峰值（`R_hand_attn` 早期 `1.45 → 1.17`）；但 `poselink=0.032` 在早期对 PoseLink 截断偏紧（`0.0373 → 0.0266`），在 `pair_026` 与 `author3_012` 上拉低了最差人 Face ID（`0.207 → 0.166`）。后续微调或进入 V9 训练时建议将 `poselink` 上限放宽至 `0.045` 并保留 `contact_hand=2.00` 的尖峰限幅。

### 3.4 补充消融：关闭面部（Face）与细节（Detail Bridge）分支（同 6 样本、同噪声）

为定位面部轻微模糊/形变是否由 Bilibili 20k 继承的 `face_controller` 与 `detail_bridge` 引起，在相同 6 样本与锁死噪声下追加 3 臂（结果与对照板位于 `report_face_ablation/`）：

| 臂 | 设置 | Body PCK@0.05 / @0.10 | Hand 检出 | Hand 位置 PCK | Hand 置信度 | Face ID 均值 / 最差人 | Face 关键点 PCK | Face 清晰度 | BG L1 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0** | 原始 V8（Face + Detail 全开） | 0.950 / 0.990 | 0.79 | 0.628 | 0.701 | 0.243 / 0.163 | 0.952 | 612.9 | 10.56 |
| **F0** | E0 + **关闭全部 Face 与 Detail**（`face_gain=0`） | 0.950 / 0.990 | **1.00** | **0.694** | **0.755** | 0.247 / 0.165 | 0.924 | 618.6 | 11.15 |
| **E1** | Body+PoseLink 后期衰减（Face + Detail 全开） | 0.950 / 0.990 | 0.79 | 0.638 | 0.699 | 0.265 / 0.189 | **0.961** | 655.2 | **10.48** |
| **F2** | E1 + **仅关闭 Detail Bridge**（保留 Face ID/Geo/Tex） | 0.950 / 0.990 | **1.00** | 0.668 | 0.716 | 0.262 / 0.197 | 0.938 | 655.4 | 10.54 |
| **F1** | E1 + **关闭全部 Face 与 Detail**（`face_gain=0`） | 0.950 / 0.990 | **1.00** | 0.659 | 0.746 | 0.263 / 0.196 | 0.935 | **657.7** | 11.03 |
| **E4** | V9 时序 + 空间解耦（早期压低 Detail，后期释放） | 0.950 / 0.990 | **1.00** | 0.682 | 0.750 | **0.271 / 0.207** | 0.949 | 655.1 | 10.59 |

诊断结论：
1. **面部破坏的第一主因是后期 Pose 过约束，而非单独的 Face 分支**：即使完全关闭 Face+Detail（`R_face=0`），`F0` 的人脸清晰度（`618.6`）和身份（`0.247`）仍明显低于开启 E1 后期姿态衰减后的 `F1`（`657.7` / `0.263`）。
2. **`Detail Bridge` 在去噪早期全开确实造成副损伤**：`Detail Bridge` 单独占到 `face_roi` 残差的 60%–70%；仅关闭它（`F2` vs `E1`）就使手部检出率从 `0.79 → 1.00`，且在转头/大表情样本 `pair_026` 上最差人 Face ID 从 `0.037 → 0.160`。
3. **完全关闭 Face+Detail 不如 E4 时序+空间解耦**：`F0`/`F1` 关掉后 `Face 关键点 PCK` 明显回退（`0.952 → 0.924`、`0.961 → 0.935`），背景 L1 恶化（`10.48 → 11.03`）；而 **E4** 在早期压低 Detail/Texture（`0.20–0.30`）、后期配合空间衰减释放面部细节，既避免了早期 Detail 损伤，又在 6 样本均值上拿到最高身份保持（`0.271 / 0.207`）。

## 4. 复现命令与与其他实验的关系

```bash
# 1. 运行 E0–E5 推理消融（sg GPU 2）
CUDA_VISIBLE_DEVICES=2 \
PYTHONPATH=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-s0-0FNKtMPu/deps-hub-1.33.0 \
/home/shangguanrz/nihaochen/envs/qwen21/bin/python -u \
  experiments/4.two-man/native-v9-decoupled-control-ablation-20261206/scripts/run_v9_ablation_sweep.py \
  --checkpoint /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-foundhand-20261205T175225Z/output/native-v8-foundhand-hand.pt \
  --checkpoint-sha c566d302a44697b838a60f24b2f1ba7fd7575700c4f0d94abd921e00a3999277 \
  --model /data/shangguanrz/pic-edit-models/Qwen-Image-2.1 \
  --manifest /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/xiaohongshu-dual-sft-20261127-v1/production-parallel-v3/validation.jsonl \
  --output /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v9-decoupled-control-ablation-20261206/output \
  --pair-indices 0,3,4,10,12,13 --arms e0,e1,e2,e3,e4,e5 --probe-arms e0,e4,e5 --probe-pair-count 3 --steps 20 --seed 42

# 2. 运行 SDPose-Wholebody + GlintR100 量化评测与面板生成
CUDA_VISIBLE_DEVICES=2 \
PYTHONPATH=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-s0-0FNKtMPu/deps-hub-1.33.0 \
/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python -u \
  experiments/4.two-man/native-v9-decoupled-control-ablation-20261206/scripts/eval_v9_ablation.py \
  --sweep-dir /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v9-decoupled-control-ablation-20261206/output \
  --report-dir /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v9-decoupled-control-ablation-20261206/report \
  --arms e0,e1,e2,e3,e4,e5 --device cuda:0
```

- 上游：基于 [`src/pose_control/qwen21_full/native_v8`](../../../src/pose_control/qwen21_full/native_v8/README.md) 与 FoundHand SFT 权重 `native-v8-foundhand-hand.pt`。
- 实现落点：[`src/pose_control/qwen21_full/native_v9`](../../../src/pose_control/qwen21_full/native_v9/README.md) 及 [`scripts/run/run_qwen21_native_full_v9.py`](../../../scripts/run/run_qwen21_native_full_v9.py)。
- 下游：E1/E4 的推理增益为 Native V9 下一阶段训练（可选将 `DenoiseControlCoordinator` 曲线接入联合微调或直接以 E4 配置作为在线 RL rollout / 评测默认配置）提供了直接量化依据。
