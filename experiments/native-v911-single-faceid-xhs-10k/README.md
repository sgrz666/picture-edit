# Native V9.1.1 单人 FaceID 扩规模 10,000 步正式 SFT（小红书全量严格 SFT）

## 1. 实验目的

承接前次 192 对 × 120 updates 快速试点（证实架构零副作用隔离成立，但 120 步欠训练导致 72.6M FaceID Adapter 尚未学出个体身份增益），本实验将小红书单人严格 SFT 数据规模扩大 **28.8 倍**、训练预算扩大 **83.3 倍**（有效 batch 扩大至 **4**，共 40,000 样本步 ≈ 7.2 epoch），在最新 **Native V9.1.1（`NativeFullRuntimeV91` + Identity-Only FaceID Adapter）** 上进行 10,000 步正式单臂 `faceid-only` SFT，并每 1,000 步在独立留出集 `val_16` 上自动双识别器（GlintR100 + `w600k_r50`）追踪收敛拐点。

---

## 2. 数据规模、锁定权重与训练配置

服务器落盘目录：`/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/`

### 2.1 全量小红书单人严格 SFT 数据（零 val/test 泄漏）

来源：`/data/shangguanrz/datasets/xiaohongshu(single-rl)/`（共 10,882 单人配对，已具备全量 `sdpose_opt` SMPL-X 与 SDPose 134 关键点几何）。

按 `AGENTS.md` 第 7 节严格 SFT 门限（`bg_sim >= 0.83`、`l1_bg <= 26`、`person_col_sim >= 0.52`、`face_sim >= 0.38`）并完全剔除 `xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1` 的全部 **36 个 val/test 留出 note** 后：
- **训练集（`data/train_full.jsonl`）**：**`5,527` 对**严格 SFT 样本，覆盖 **`921` 个唯一小红书 note**（`4,309` 唯一帧；剔除 17 例 GlintR100 身份不符与 3 例无效目标脸 ROI；GlintR100 源-目标对余弦均值 **`0.6916`**，目标脸平均 **`23.1` tokens**）。
  - 来源分布：`picv5_rl` 2,515 / `author2` 1,386 / `picv4_rl` 631 / `sft_single` 542 / `picv3` 432 / `author1` 21。
  - 采用 **Note 均衡采样（`NoteBalancedSampler`）**：按 921 个唯一 note 均匀轮转采样，避免单一高频博主（如 `author2`）主导梯度预算。
- **验证留出集（`data/val_40.jsonl` / `data/val_16.jsonl`）**：完全复用 `expanded-v1` 的 40 对验证集及其中均匀抽样的 16 对，用于每 1,000 步（含第 500 步）自动监控。
- **测试留出集（`data/test_64.jsonl`）**：完全复用 `expanded-v1` 的 64 对测试集，**训练与选点期间全程不触碰**，仅用于 10,000 步完成后最终评测。
- **零泄漏校验**：`holdout_note_overlap = 0`。

### 2.2 锁定权重与运行参数

| 项 | 值 |
|---|---|
| 架构 | Native V9.1.1（`native_full_v91`，旧 Face Geometry / DINO Texture / Detail Bridge 永久关闭） |
| 初始化权重 | `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-faceid-init-20261206/native-v911-faceid-init.pt`（SHA256 `0dcd568952e10ca56388d576574190e77f41573bf34c9955210948d72ceed7c6`） |
| 冻结基座 | `/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`（SHA256 `ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5`） |
| 可训练范围 | `profile='faceid-only'`（仅 `faceid_adapter.*`，`72,644,675 / 323,593,507` 参数，FP32；其余 976 个张量全部冻结） |
| 硬件与并行 | 双卡 RTX 6000D（`CUDA_VISIBLE_DEVICES=1,2`，`torchrun --nproc_per_node=2 --dist-backend gloo` 打包梯度平均，单卡峰值显存 `17.9 GB`） |
| 训练步数与批大小 | `max_updates=10,000`，`micro_batch=1/GPU`，`grad_accum=2` → **有效 batch size = 4**（累计 40,000 样本步 ≈ 7.24 epoch） |
| 优化器与学习率 | `AdamW(lr=1e-4, wd=0.01)`，`warmup=200` + **Cosine 衰减 `1e-4 → 1e-5`**，`max_grad_norm=1.0`，`seed=42` |
| 损失与控制配置 | `0.3 * global_fm + 0.7 * face_roi_fm`（无羽化合法目标脸 ROI Loss Mask vs `kernel=3` 内缩羽化 FaceID 注入 Mask）；`ControlConfigV91.v91_default()`；`faceid_strength=1.0`, `poselink_strength=1.0`, `contact_hand_strength=0.25` |
| 存盘与自动验证 | 每 **500 updates** 原子保存 `checkpoints/step_XXXXX.pt` + 断点续训状态 `latest_state.pt`；第 **500** 及每 **1,000 updates** 双卡并行生成 `val_16`（8 图/卡 ≈ 1.6 min）并计算 GlintR100 + 独立 `buffalo_l/w600k_r50.onnx` + 锐度 + 背景 L1，写入 `val_history.jsonl` 与 `val_monitor/board_step_XXXXX.jpg` |

### 2.3 仓内脚本与监控命令

- 全量数据准备：`scripts/data/prepare_v911_single_xhs_10k.py`
- 双卡 10,000 步训练：`scripts/train/train_qwen21_native_full_v911_faceid_10k.py`
- 后台启动脚本（服务器）：`/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/launch_train_10k.sh`
- 实时查看进度：
  ```bash
  tail -f /data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/logs/train_10k.log
  cat /data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/val_history.jsonl
  ```

---

## 3. 门禁校验与运行状态

### 3.1 双卡真实 2-Update 梯度门禁（已通过）

- **Check 1（零初始化等价性）**：`init_diff = 0.0`
- **Check 2（Update 1 零初始化数学验证）**：仅 `up.weight` 有非零梯度，其余 4 组为 `0.0`
- **Check 3（Update 2 全子模块非零梯度，双卡打包平均后）**：`up = 3.93e-3`、`resampler = 1.56e-6`、`down = 5.53e-7`、`kv = 4.97e-7`、`semantic_gate = 1.04e-8`
- **Check 4（冻结权重校验）**：976 个冻结张量 `drifted = []`、`grad_leaks = []`
- **硬件指标**：双卡峰值显存 `17.9 GB / 卡`，冷缓存单 update `6.73s`（预计热缓存 ~4.5s/update，总计约 12–13 小时完成全部 10,000 updates）

### 3.2 `val_16` 基线与实时训练曲线

（待训练首轮启动核验后更新 `val_16` OFF 基线；训练完成后补齐全部 1,000–10,000 步 `val_history.jsonl` 曲线与 `test_64` 最终双识别器 + SDPose-Wholebody 评测结论。）

---

## 4. 与其他实验的关系

- **上游试点**：`experiments/native-v911-single-faceid-xhs-90min/`（192 对 × 120 updates 快速冒烟，确认零副作用隔离与 120 步欠训练瓶颈）。
- **复用留出集**：`xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1` 的 `val_40` / `test_64` 划分与缓存（只读复用，严格零泄漏）。
- **下游目标**：验证大规模数据（5,527 对 / 921 note）+ 长程训练（10,000 updates）能否使 Native V9.1.1 Identity-Only FaceID Adapter 在双独立识别器上稳定超越 FaceID OFF 基线，同时保持零 Body/Hand/背景负向影响。
