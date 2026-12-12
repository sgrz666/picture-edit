# Native V9.1.1 双人强化学习生产级重构交付报告

- **任务目标**: 完成 Native V9.1.1 双人强化学习生产级链路适配、真机实验验证（E0 / E1 / E2）与文档交付（不启动大规模正式训练 E4）。
- **基线 Commit**: `77a1ebb7e7bdf91dd7bcc2c2c6a868575a619c3b`
- **工作区**: `/home/shangguanrz/project/pic-edit`
- **实验产物根目录**: `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-dual-rl-smoke-20261207`

---

## 1. 适配代码清单与核心改动

### 1.1 新增模块（`native_rl/`、`native_v91/training/`、`scripts/train/`、`configs/`）

| 类别 | 文件路径 | 核心职责 |
|---|---|---|
| Backend 协议 | `src/pose_control/qwen21_full/native_rl/backend_protocol.py` | 定义 `PreparedCondition` 不可变任务条件载体与 `NativeRLBackendProtocol`（8 个标准接口） |
| 策略 Profile 与优化组 | `src/pose_control/qwen21_full/native_rl/policy_profiles.py` | 实现 6 个 `POLICY_PROFILES`、分模块默认 LR 表、`ParameterCatalog` 参数分组、冻结参数审计、分分支梯度与更新 delta 遥测 |
| V9.1/V9.1.1 训练封装 | `src/pose_control/qwen21_full/native_v91/training/__init__.py` | 导出 V9.1.1 训练配置、目录、条件、数据、Checkpoint 与 Backend |
| 训练配置 | `src/pose_control/qwen21_full/native_v91/training/config.py` | `TrainingConfigV91` Schema（`native_v91_training_v1`）、`control_config_v91`、`faceid_config`、`policy_profile` 解析与 `signature()` 计算 |
| 参数目录 | `src/pose_control/qwen21_full/native_v91/training/catalog.py` | `ParameterCatalogV91` 将全部 Native V9.1/V9.1.1 参数按结构名精确划分到 21 个分组，禁止模糊字符串匹配解冻 |
| 条件构建 | `src/pose_control/qwen21_full/native_v91/training/conditioning.py` | 适配 `single_2ref` / `dual_4ref` / `dual_source_5ref`，保留 `native_scene_kind` 并剔除 `target_rgb`，显式区分 `native_faceid_v1` vs `native_faceid_v1_1` |
| 数据与分层 | `src/pose_control/qwen21_full/native_v91/training/data.py` | `DataPlanV91` 样本调度与 `sample_stratification_tags()`（区分 `contact_or_hand_close` / `occluded` / `standard`） |
| Checkpoint 与继承 | `src/pose_control/qwen21_full/native_v91/training/checkpointing.py` | `load_v91_sft_checkpoint()` 严格加载 V9.1/V9.1.1 权重、校验证书 SHA256 与血缘阶段，拒绝 `strict=False` 与 RL 负载误作 SFT |
| 统一 Backend 实现 | `src/pose_control/qwen21_full/native_v91/training/backend.py` | `NativeBackendV91`：共享 `generate_native()`/`native_velocity()` 路径、ODE/SDE 执行、Replay 速度预测、Reference 构建与严格断点恢复 |
| 通用 CLI 入口 | `scripts/train/train_qwen21_native_rl.py` | 支持 V6.2 / V7 / V9.1 / V9.1.1 的 `check-data`、`preflight`、`train`、`resume` 统一入口 |
| 自动化编排脚本 | `scripts/train/run_native_dual_rl_pipeline.py` | 编排环境核验（含 NVML 失败时的 `torch.cuda.mem_get_info` 回退）、`prepare → check-data → preflight → train → resume → eval-test` |
| 生产模板配置 | `configs/native_v911_dual_rl.json` | Native V9.1.1 XHS 双人 RL 标准生产配置（SHA256 `0e321111538778433ab981c4f5b8ebeddd30d2fe7ffa01c4a529479d0e3e4a08`） |

### 1.2 修改的现有模块

| 文件路径 | 核心修改说明 |
|---|---|
| `src/pose_control/qwen21_full/native_rl/runner.py` | 新增 `SDE_PRESETS`（`early=(1,2,3)`、`distributed=(1,4,7)`、`detail=(5,6,7)`）；扩展 `Replay` 与 `NativeRollout` 记录控制配置、人物绑定、FaceID/Hand 身份、条件指纹；`update_policy` 增加冻结权重审计、分分支 grad norm/delta 与 `branch_advantages` 遥测 |
| `src/pose_control/qwen21_full/native_rl/spatial_reward.py` | 新增 `FACE_ID_HAND_MODE = 'face-id-hand'`，仅保留面部 ID SC（关闭 Face PQ）与 Hand 解剖畸形 PQ（关闭 `structure_audit` / `interaction_crop` 进奖励） |
| `src/pose_control/qwen21_full/native_rl/spatial_worker.py` | 适配 `face-id-hand` worker 模式与重试调度 |
| `src/pose_control/qwen21_full/native_rl/rewards.py` | 新增 `V911_DUAL_RATIOS`（`pose 20 / hands 15 / identity 20 / binding 10 / layout 5 / background 5`）及 `identity_similarity_matrix` 输出 |
| `src/pose_control/qwen21_full/native_rl/validation.py` | 统一走 Backend `generate()` 进行固定验证集 ODE 评测，记录最差人分、swap/collapse/count 错误与门禁状态 |
| `src/pose_control/qwen21_full/native_rl/cli.py` | 接入 Backend 协议分发、route 安全回退、V9.1.1 权重血缘检查、`v911_dual` 与 `face-id-hand` 装配及日志记录 |
| `src/pose_control/qwen21_full/native_rl/README.md` | 补充 Native V9.1.1 双人 RL 使用与架构说明（既有 V6.2/V7 说明完整保留） |

### 1.3 新增测试套件（共 9 个新文件，24 个新测试用例）

- `tests/test_native_v91_rl_backend.py` (3)
- `tests/test_native_v91_rl_checkpoint.py` (3)
- `tests/test_native_v91_rl_conditioning.py` (4)
- `tests/test_native_v91_rl_gradients.py` (2)
- `tests/test_native_v91_rl_pipeline.py` (3)
- `tests/test_native_v91_rl_reference.py` (1)
- `tests/test_native_v91_rl_replay.py` (2)
- `tests/test_native_v91_rl_resume.py` (2)
- `tests/test_native_v91_rl_rewards.py` (4)

---

## 2. V7 vs V9.1 vs V9.1.1 架构与接口对比表

| 维度 | Native V7 | Native V9.1 | Native V9.1.1（本次适配） |
|---|---|---|---|
| 架构代号 | `native_full_v7` | `native_full_v91` | `native_full_v91`（主干扩展） |
| FaceID Schema | 无 / 退役旧脸模块 | `native_faceid_v1` | `native_faceid_v1_1`（严格区分，禁止 `strict=False`） |
| 核心控制模块 | Body + PoseLink + Interaction | + ContactHand V3 + FaceID Adapter (Identity-Only) + CoordinatorV91 + Unified Attention Capture | + Semantic Gate LowRank (`q_down`/`q_up` 取代 `q_proj`) + Per-Person Cap / Occlusion Support-Constrained Feather |
| Retired Legacy Modules | Face Geometry / Face Texture / Detail Bridge 已停用/不启用 | 禁止重启用 | 禁止重启用（`legacy_face_active = false`） |
| RL Backend 接口 | 直接耦合 `native_v62`/`v7` 控制绑定 | 无独立 RL Backend 封装 | 统一 `NativeRLBackendProtocol` (`NativeBackendV91`，兼容 `v91` 与 `v911`) |
| 统一速度场路径 | `generate_native` / `native_velocity` | 仅独立推理入口完整启用新版控制 | Rollout / Replay / Reference / ODE Eval 共用 `NativeBackendV91` + `generate_native`/`native_velocity` |
| 条件模式 | `single_2ref` / `dual_4ref` / `dual_source_5ref` | 同左（推理） | RL 端完整保留 3 模式，剔除 `target_rgb` 防泄漏 |
| 参数优化策略 | 主要支持 `native_body`/`poselink`/`interaction` | SFT 目录分组 | `ParameterCatalogV91` (21 组) + 6 种 `POLICY_PROFILES` + 分支梯度与更新 Delta 审计 |
| SpatialReward 默认模式 | `face-hand` (Face SC+PQ & Hand PQ) | 未接入 RL | `face-id-hand`：仅 Face ID SC + Hand 解剖畸形 PQ |

---

## 3. 分模块参数清单表（`NativeFullRuntimeV91` + `ParameterCatalogV91`）

实测来自 `smoke_seg2/run.json`（`native-v911-faceid-init.pt`，共 **323,593,555** 参数；`joint-heads` Profile 下激活 **69** 个可训练 Tensor / **58,966,016** 参数，占比 **18.22%**）：

| # | Catalog Group | 总参数量 | Tensor 数 | RL Head Candidate Params | `joint-heads` 可训练量 | 默认状态 | 建议初始 LR |
|---|---|---:|---:|---:|---:|---|---|
| 1 | `body` | 16,541,184 | 23 | 12,582,912 | 12,582,912 | 训练 Heads（Encoder 冻结） | `5e-6` |
| 2 | `poselink` | 32,620,054 | 81 | 25,214,976 | 25,214,976 | 训练 Heads（Encoder 冻结） | `5e-6` |
| 3 | `interaction` | 14,426,112 | 21 | 12,582,912 | 12,582,912 | 按数据资格训练 Heads | `5e-6` |
| 4 | `hand` | 91,732,521 | 228 | 4,390,912 | 4,390,912 | 训练 Heads（Encoder 冻结） | `1e-5` |
| 5 | `faceid` | 4,194,304 | 16 | 4,194,304 | 4,194,304 | 训练 Output Heads | `1e-5` |
| 6 | `semantic_gate` | 742,211 | 13 | 742,211 | 0 | `joint-heads` 冻结 / `joint-heads-gated` 训练 | `1e-6`（gated 时） |
| 7 | `hand_gate` | 2,969,109 | 11 | 2,969,109 | 0 | `joint-heads` 冻结 / `joint-heads-gated` 训练 | `1e-6`（gated 时） |
| 8 | `faceid_resampler` | 59,319,296 | 67 | 0 | 0 | 冻结 | `0` |
| 9 | `faceid_kv` | 8,388,864 | 4 | 0 | 0 | 默认冻结 | `0` |
| 10 | `geometry_dual` | 41,767,928 | 125 | 0 | 0 | 冻结 | `0` |
| 11 | `geometry_shared` | 34,198,868 | 205 | 0 | 0 | 冻结 | `0` |
| 12 | `relation_tokens` | 4,157,952 | 37 | 0 | 0 | 冻结 | `0` |
| 13 | `identity_binding` | 3,915,616 | 38 | 0 | 0 | 冻结 | `0` |
| 14 | `body21` | 3,100,672 | 41 | 0 | 0 | 冻结 | `0` |
| 15 | `relation_raster` | 1,354,704 | 46 | 0 | 0 | 冻结 | `0` |
| 16 | `detail_cnn` | 1,225,280 | 44 | 0 | 0 | 冻结 | `0` |
| 17 | `champ_attention` | 1,184,256 | 19 | 0 | 0 | 冻结 | `0` |
| 18 | `champ_cnn` | 938,816 | 16 | 0 | 0 | 冻结 | `0` |
| 19 | `inactive` | 415,404 | 14 | 0 | 0 | 冻结（未启用模块） | `0` |
| 20 | `depth_fusion` | 400,320 | 16 | 0 | 0 | 冻结 | `0` |
| 21 | `strength` | 36 | 6 | 0 | 0 | 固定标量调度 | `0` |

> 注：Qwen3-VL、Qwen DiT 基座与 VAE 在外部冻结且不进入 Optimizer；GlintR100 与 Denoise Coordinator 固定不训。支持 Profiles：`geometry-only`、`hand-only`、`faceid-only`、`local-only`、`joint-heads`、`joint-heads-gated`。

---

## 4. 权重继承链与 Checkpoint 核查结果

通过严格字典校验与血缘审计，服务器上现有链路产物实测如下（均不依赖 `strict=False`）：

| 阶段 | Checkpoint 路径 | SHA256 | Architecture / Schema | 参数 / 状态说明 | 是否可用作双人正式 RL 起点 |
|---|---|---|---|---|---|
| V8 Hand SFT | `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-foundhand-4ep-20261206/output/native-v8-foundhand-hand.pt` | `43345fcf3f27d651bea73485b2a3e480651654f27b024864a8c80508adcd61fc` | `native_full_v8` | 314,119,904 参数，继承 Bilibili20k + V7 dual 192 + FoundHand | 否（无 V9.1/V9.1.1 FaceID） |
| V9.1 FaceID Init | `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v91-faceid-init-20261206/native-v91-faceid-init.pt` | `af65c2c20bcd3942845692c6591f8d1bc88f7b33e191e3907071012c20b54633` | `native_full_v91` / `native_faceid_v1` | 从 V8 继承 972 个 Tensor (250,948,880 参数) 并接入 FaceID Adapter | 否（V9.1 初始化态） |
| V9.1.1 FaceID Init | `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-faceid-init-20261206/native-v911-faceid-init.pt` | `0dcd568952e10ca56388d576574190e77f41573bf34c9955210948d72ceed7c6` | `native_full_v91` / `native_faceid_v1_1` | `stage="V9.1.1-init"`, `completed_updates=0`, `is_faceid_sft_trained=false`, `v91_to_v911` 继承 1,068 Tensor (323,314,707) + 新增 4 个 `semantic_gate.q_down/.q_up` (278,848)，退役 2 个 `q_proj` (33,024)；共 323,593,555 参数 | **仅允许用于本次 E2 链路 Smoke**（正式 E4 前须完成双人 FaceID SFT） |
| V9.1.1 单人 FaceID SFT | `/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-90min/checkpoints/final.pt` | `cd5fbb5bb8d11b860ec897f4b491e4aaefb7f987a47d90a446a5b4e80acee06d` | `native_full_v91` / `native_faceid_v1_1` | `profile="faceid-only"`, `completed_updates=120`（单人 XHS 训练产物） | **可用于 E0 推理等价性验证**；磁盘尚无双人 FaceID SFT 成品 |

> **关键结论**: 当前磁盘不存在已验收的**双人** Native V9.1.1 FaceID SFT checkpoint。在 E0 使用已训单人 `final.pt` 验证推理/控制激活数值等价性；在 E2 Smoke 使用 `native-v911-faceid-init.pt`（含完整 V8 Hand + Body + PoseLink 参数且为 `native_faceid_v1_1` 结构）验证双人 RL 全链路跑通。**正式启动 E4 大规模训练前，必须先基于双人数据集产出并验收完成 `FaceID SFT` 的父 checkpoint。**

---

## 5. V9.1.1 双人奖励体系与离线校准结果（E1）

### 5.1 `v911_dual` 配比与 SpatialReward `face-id-hand` 定制规则

- **用户专项口径覆盖**：SpatialReward-8B（`mode='face-id-hand'`）**只负责面部 ID 打分（`FACE_SC_PROMPT`，关闭 Face PQ）和畸形手/手部解剖打分（`HAND_PQ_PROMPT`），不将 `structure_audit` 或 `interaction_crop` 纳入 GDPO 奖励**。
- **配置权重（合计 100%）**：

| 奖励项 | 配置权重 | 底层评估器与机制 |
|---|---:|---|
| `pose` | `0.20` | SDPose-Wholebody + YOLO11x COCO17 OKS（`0.7×均值 + 0.3×最差人`） |
| `hands` | `0.15` | SDPose 左右手 42 点（定位 + 腕点对齐相对手势 PCK） |
| `identity` | `0.20` | SCRFD + GlintR100（1v1 槽位匹配，输出 `identity_similarity_matrix`；环境说明见第 12 节） |
| `binding` | `0.10` | 正确配对 vs 交叉余弦绑定边界 |
| `spatial_hand` | `0.15` | SpatialReward-8B `HAND_PQ_PROMPT`（`min_hand_px=36`） |
| `spatial_face` | `0.10` | SpatialReward-8B `FACE_SC_PROMPT` 仅 ID 一致性（`min_face_px=48`） |
| `layout` | `0.05` | 双人槽位框布局一致性 |
| `background` | `0.05` | 基于 Source A 前景与双人排除掩码的 `exp(-Masked L1 / 0.05)` |
| Cost 约束 | 独立惩罚项 | `person_count` / `identity_swap` / `identity_collapse`（不在 Group Normalization 中被抹平） |

### 5.2 真实 GPU 离线奖励校准实测（E1，`task-1002`）

产物位置：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-dual-rl-smoke-20261207/e1_calibration/e1_calibration_report.json`

- 样本构成：共 **37** 张图像（`real_rollout=14`、`real_ode=7`、`pert_blur6=8`、`pert_hflip_swap=8`），覆盖 4 个独特 pair，`skipped_targets=0`。
- 重复稳定性（两次独立打分，34 对区域样本）：
  - `spatial_face`: **MAE = `0.0`**, **Max Diff = `0.0`**
  - `spatial_hand`: **MAE = `0.0`**, **Max Diff = `0.0`**
  - `parse_retries_total`: **`0`**（零 JSON 解析失败）

| 样本组 | 数量 | `pose` | `hands` | `identity` | `binding` | `spatial_face` | `spatial_hand` | `layout` | `background` | `id_swap_rate` | `person_count_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_ode` | 7 | 0.9600 | 0.4570 | 0.7347 | 0.8088 | 0.4400 | 0.0000 | 0.9192 | 0.5436 | 0.000 | 0.000 |
| `real_rollout` | 14 | 0.9306 | 0.6430 | 0.7335 | 0.9386 | 0.4808 | 0.0314 | 0.9947 | 0.0994 | 0.000 | 0.000 |
| `pert_blur6` (高斯模糊 r=6) | 8 | 0.8818 | 0.3434 | 0.1887 | 0.0598 | **0.0000** | **0.0000** | 0.9664 | 0.1580 | 0.000 | **0.250** |
| `pert_hflip_swap` (水平镜像换位) | 8 | **0.1761** | **0.0894** | **0.3746** | **0.0287** | **0.1758** | **0.0000** | **0.1937** | **0.0506** | **0.375** | 0.000 |

- 关键相关性（Pearson）：`identity` ↔ `spatial_face` = **`0.7103`**，`binding` ↔ `spatial_face` = **`0.7245`**，`pose` ↔ `layout` = **`0.9794`**，`hands` ↔ `spatial_hand` = **`0.2464`**。
- 校准洞察：`native-v911-faceid-init.pt` 生成图的多数组局部手 ROI 因未过双人 SFT 尚有模糊，在 `real_ode` 下 PQ 判为不可评估 (`0.0`)，但在 `real_rollout` 中可见非零激活（单样本 `0.44`，组均值 `0.0314`）；反事实扰动精确触发 `identity_swap` (`0.375`) 与模糊降分（`spatial_face` 降至 `0.0`、`identity` 从 `0.734` 骤降至 `0.189`）。

---

## 6. XHS 双人 RL 数据集与资格覆盖率审计

数据源根目录：`/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/xiaohongshu-dual-rl-20261130-v1/data/`

### 6.1 规模与拆分隔离审计

- **样本总数**：`train = 1,074`、`validation = 101`、`test = 25`（已全部核验文件存在与缓存索引对齐）。
- **跨集防泄漏（全量历史 `check-data.json` + 目录记录）**：
  - Video 重叠（train/val/test 两两之间）：`0 / 0 / 0`
  - Source/Driver RGB 重叠：`0 / 0 / 0` (`cross_split_audit.rgb_overlap_count = 0`)
  - **高风险身份重叠提示**：全量 166 张 val 人脸与 1,884 张 train 人脸比对，`max_val_to_train_face_cosine = 0.9654`，且 `val_faces_above_070 = 104`（同一博主不同视频跨越了 train/val 划分）。正式评测报告需同时分列固定 `test` 集指标并标注该风险。

### 6.2 资格覆盖率与分层统计（全量 `train = 1,074`）

| 指标 / 维度 | 全量数据集实测结果 | Smoke 切片实测（`train=8 / val=2`） | 说明 |
|---|---|---:|---|
| `pose` 资格率 | `1074 / 1074 (100.00%)` | `100.0% / 100.0%` | 全量双人关键点完整 |
| `hands` 资格率 | `1072 / 1074 (99.81%)` | `100.0% / 100.0%` | 几乎全样本覆盖 42 手部点 |
| `identity` 资格率 | `1025 / 1074 (95.44%)` | `100.0% / 50.0%` | 859 条含 2 人脸、166 条 1 人脸、49 条 0 人脸 |
| `background` 对齐率 | `794 / 1074 (73.93%)` | `62.5% / 100.0%` | 余下 280 条因 `content_aspect_mismatch` 跳过背景损失但不影响其他奖励 |
| `binding` 资格率 | `859 / 1074 (79.98%)` | `75.0% / 50.0%` | 需同图 2 人脸均有有效绑定 |
| `contact` 资格率 | `0 / 1074 (0.00%)` | `0.0% / 0.0%` | 均标注为 `no_positive_contact_labels`（Guarded-GDPO 自动忽略不适用项） |
| Train 分层分布 | `contact_or_hand_close=780`, `standard=269`, `occluded=25` | `contact_or_hand_close=6`, `standard=2` | 支持 `--sampling-mode stratified` |

---

## 7. 梯度流、参数 Delta 与冻结权重审计

实测来自真实 GPU Smoke 训练（`smoke_seg1` Update 1–2 + `smoke_seg2` Resume Update 3，`policy_profile="joint-heads"`）：

### 7.1 分分支梯度与参数更新遥测

| Update | `sde_step` | `grad_norm/body` | `grad_norm/poselink` | `grad_norm/interaction` | `grad_norm/hand` | `grad_norm/faceid` | 总 `grad_norm` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | `1.698e-3` (100% 非零) | `1.465e-3` (50% 非零) | `3.516e-4` (100% 非零) | `2.447e-5` (100% 非零) | `3.261e-6` (50% 非零) | `2.270e-3` |
| 2 | 4 | `4.915e-3` (100% 非零) | `4.360e-3` (50% 非零) | `1.052e-3` (100% 非零) | `4.301e-5` (100% 非零) | `1.277e-5` (100% 非零) | `6.654e-3` |
| 3 | 7 | `8.381e-3` (100% 非零) | `5.587e-3` (50% 非零) | `2.826e-3` (100% 非零) | `1.566e-4` (100% 非零) | `4.760e-5` (100% 非零) | `1.046e-2` |

- **参数 Delta (`delta_l2` / `relative_delta`)**：
  - Update 1：`body` `0.01465 (3.88e-4)`、`poselink` `0.01363 (2.02e-3)`、`interaction` `0.01032 (1.0)`、`hand` `0.00786 (6.37e-4)`、`faceid` `0.00193 (8.55e-5)`
  - Update 2：`body` `0.01187 (3.15e-4)`、`poselink` `0.01120 (1.66e-3)`、`interaction` `0.00939 (0.568)`、`hand` `0.00715 (5.79e-4)`、`faceid` `0.00310 (1.37e-4)`
  - Update 3：`body` `0.01037 (2.75e-4)`、`poselink` `0.00959 (1.42e-3)`、`interaction` `0.00914 (0.428)`、`hand` `0.00823 (6.67e-4)`、`faceid` `0.00450 (1.99e-4)`
- 观察规律：`faceid` 模块从 Update 1 首步（`50%` 非零梯度，符合零初始化输出头首步部分通道为 0 的数学预期）在 Update 2/3 快速变为 **100% 非零梯度**，梯度范数从 `3.261e-6` 增至 `4.760e-5`（约 **14.6x**），证明 Contact Hand V3 与 FaceID Output Heads 真实处于联合优化链中。

### 7.2 冻结权重审计（`frozen_audit`）

- Update 1：`{"checked_tensors": 700, "drifted": [], "grad_leaks": [], "ok": true}`
- Update 2：`{"checked_tensors": 700, "drifted": [], "grad_leaks": [], "ok": true}`
- Update 3：`{"checked_tensors": 700, "drifted": [], "grad_leaks": [], "ok": true}`
- Qwen DiT、VAE、Encoder、FaceID Resampler/K/V 及 Gate 全部无梯度泄漏与漂移。

---

## 8. Rollout/Replay 数值一致性、KL 与 Memory 生命周期审计

### 8.1 E0：Inference vs `NativeBackendV91` 数值等价与路由验证

- 评测配置：`validation[0]` = `pair_089_698ede2e` (`dual_4ref`, `576×768`, `seed=42`, Checkpoint = 单人已训 `final.pt`)。
- 20-step ODE Parity (`backend` vs `direct`)：`max_abs_pixel_diff = 62`, `mean_abs_pixel_diff = 0.3769`（`0.148%` uint8 量级），`hand_condition_present = true`, `faceid_condition_present = true`。
- 10-step 重复性定位实验：
  - 同潜变量单步 velocity 差异：`velocity_max_abs_diff = 0.0625`, `velocity_mean_abs_diff = 0.004344`（源自 `bfloat16` CUDA SDPA 非确定性归约）；
  - 同 Backend 连续生成两次（`backend` vs `backend`）：`mean = 0.3742`, `max = 40`；`backend` vs `direct`：`mean = 0.4559`, `max = 46`，表明 `NativeBackendV91` 与原版 V9.1.1 推理路径处于同一 BF16 数值等价类。
- Unified Attention & FaceID 诊断（10 步 × 8 层 = 80 条记录）：
  - `attention_space_mean_rms_ratio = 0.3931`, `semantic_gate_mean = 0.9468`, `per_person_cap_trigger_rate = 0.0`
  - 双人 ROI：`person 0` (`quality=0.8138, roi_tokens=57, ownership=0.7903`)，`person 1` (`quality=0.7852, roi_tokens=75, ownership=0.7806`)
  - **10/10 去噪步全部 0 路由越界**（`ab_overlap_tokens_gt_005=0`, `ab_max_product=0.0`, `reference_tokens_touched=0`, `background_tokens_touched=0`）。

### 8.2 Memory 生命周期与 Replay/KL 一致性

- **Memory 生命周期审计**：GlintR100 特征、Qwen 条件编码、静态 Geometry 及不依赖可训练参数的 Hand/Binding/Spatial ROI 绑定在不可变 `PreparedCondition` 内；依赖当前可训练权重的状态（如 Hand/FaceID attention/control 临时残差）在 Rollout / Replay / Reference 前向间实时重算并在作用域内隔离，禁止跨策略复用 K/V。
- **Replay 与 KL 实测（验收阈值：首次更新前 $|r_t - 1| \le 10^{-4}$）**：
  - `preflight` (更新前)：`max_ratio_error = 0.0`（通过）
  - Update 1 (`sde_step=1`)：`max_ratio_error = 9.537e-07`，`kl = 3.425e-07`，`clip_fraction = 0.0`
  - Update 2 (`sde_step=4`)：`max_ratio_error = 1.431e-06`，`kl = 5.575e-06`，`clip_fraction = 0.0`
  - Update 3 (`sde_step=7`)：`max_ratio_error = 2.561e-05`，`kl = 5.006e-05`，`clip_fraction = 0.0`

---

## 9. 显存占用与吞吐基准表（RTX 6000D, 83.05 GiB）

| 任务 / 阶段 | GPU 分配与负载 | 实测显存 | 实测耗时 / 吞吐 |
|---|---|---:|---|
| E0 (`backend` 20-step ODE) | Policy GPU（VAE & TextEncoder CPU offload） | **17.902 GiB**（峰值 CUDA） | 20 步单对生成约 15–20s/图 |
| E1 (`run_e1_calibration.py`) | Reward GPU 独占进程（SDPose + SpatialReward-8B + AntelopeV2） | 共享卡含基线占总计 `53.493 GiB`（发射前该卡已占用 `28.56 GiB`，增量 ≈ **24.93 GiB**） | 37 张图 × 2 遍打分总计 **8m 1s** |
| E2 Update 1 (`4` 候选 `sde=1`) | Policy 卡（Qwen DiT + Native V9.1.1 + Reference） | **20.158 GiB**（峰值 CUDA） | Rollout `114.92s` + Reward `28.22s` + Replay `72.05s` = **215.2s** |
| E2 Update 2 (`4` 候选 + ODE Val) | Policy 卡 | **20.602 GiB**（峰值 CUDA） | Rollout `121.4s` + Reward `27.5s` + Replay `59.14s` + Val/Save `199.67s` = **407.7s** |
| E2 Update 3 (`4` 候选 + ODE Val) | Policy 卡（断点恢复后） | **20.566 GiB**（峰值 CUDA） | Rollout `133.9s` + Reward `30.6s` + Replay `72.57s` + Val/Save `139.74s` = **376.8s** |

---

## 10. 真机链路验证总结（E2 Smoke 与断点续训）

所有真实 GPU 验证均在 `/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-dual-rl-smoke-20261207/` 落盘：

1. **`check-data`**：8 train / 2 val / 2 test 全部零跳过，验证权重严格精确为 `[0.20, 0.15, 0.20, 0.10, 0.05, 0.05, 0.10, 0.15]`。
2. **`preflight`**：`max_ratio_error = 0.0`，验证基线 `two_person_detection_rate=1.0`、`pose=0.9356`、`identity=0.7340`、`binding=0.8174`。
3. **`smoke_seg1`（Updates 1–2，验证 `--stop-after-updates 2` 暂停）**：正常保存全量可恢复断点 `update-000002-batch-000002.pt`（SHA256 `6985a6de7c27bd4eb34e26f89ad504fc9567e0118177f191e00f64a4b1548992`）。
4. **`smoke_seg2`（从 Update 2 严格恢复至 Update 3）**：严格还原 Optimizer moments、RNG 与状态后完成 Update 3 并通过 ODE 门禁，晋升 `best_rl` -> `update-000003-batch-000003.pt`（SHA256 `66522f1508060a797e8fa8b14127a767736bd9e2bdf1cde2bd582c97cbe9f256`）。

| 验证节点 | `pose` | `hands` | `identity` | `binding` | `background` | `pck_002` | `two_person_rate` | `id_swap_rate` | `spatial_face` | `spatial_hand` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ode-sft` (Init 基线) | 0.9639 | 0.4912 | 0.7332 | 0.8090 | 0.5289 | 0.925 | 1.000 | 0.000 | 0.4400 | 0.0000 |
| `ode-000002` (Update 2) | 0.9643 | 0.4915 | 0.7337 | 0.8033 | 0.5288 | 0.925 | 1.000 | 0.000 | 0.4400 | 0.0000 |
| `ode-000003` (Update 3) | **0.9640** | **0.4945** | **0.7379** | 0.8057 | **0.5301** | 0.925 | 1.000 | 0.000 | 0.4400 | 0.0000 |

---

## 11. 自动化测试报告

测试运行命令（`task-1064`，全部代码、测试与文档改毕之后执行，零跳过零删减）：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 NATIVE_RL_TEST_DEVICE=cuda \
  /home/shangguanrz/nihaochen/envs/qwen21/bin/python -m pytest -q \
  tests/test_native_v91_rl_*.py tests/test_native_v62_rl.py tests/test_native_rl_resume.py \
  tests/test_native_rl_spatial.py tests/test_native_rl_hardening.py \
  tests/test_native_rl_pipeline_automation.py tests/test_native_v8.py \
  tests/test_native_v9.py tests/test_native_v91.py tests/test_native_v911.py
```

- **实测汇总结果**：**`130 passed, 3 warnings in 317.35s`**（0 failed，0 skipped）

| 测试文件 | 用例数 | 状态 |
|---|---:|---|
| `tests/test_native_v91_rl_backend.py` | 3 | Passed |
| `tests/test_native_v91_rl_checkpoint.py` | 3 | Passed |
| `tests/test_native_v91_rl_conditioning.py` | 4 | Passed |
| `tests/test_native_v91_rl_gradients.py` | 2 | Passed |
| `tests/test_native_v91_rl_pipeline.py` | 3 | Passed |
| `tests/test_native_v91_rl_reference.py` | 1 | Passed |
| `tests/test_native_v91_rl_replay.py` | 2 | Passed |
| `tests/test_native_v91_rl_resume.py` | 2 | Passed |
| `tests/test_native_v91_rl_rewards.py` | 4 | Passed |
| `tests/test_native_v62_rl.py` | 24 | Passed |
| `tests/test_native_rl_resume.py` | 5 | Passed |
| `tests/test_native_rl_spatial.py` | 12 | Passed |
| `tests/test_native_rl_hardening.py` | 13 | Passed |
| `tests/test_native_rl_pipeline_automation.py` | 4 | Passed |
| `tests/test_native_v8.py` | 10 | Passed |
| `tests/test_native_v9.py` | 9 | Passed |
| `tests/test_native_v91.py` | 13 | Passed |
| `tests/test_native_v911.py` | 16 | Passed |
| **合计** | **130** | **130 / 130 Passed** |

---

## 12. 生产配置、启动前检查单与推荐启动命令

### 12.1 生产配置档案

- **配置路径**: `/home/shangguanrz/project/pic-edit/configs/native_v911_dual_rl.json`
- **文件 SHA256**: `0e321111538778433ab981c4f5b8ebeddd30d2fe7ffa01c4a529479d0e3e4a08`
- **`TrainingConfigV91.signature()`**: `d81f64fd8670b983f82d9fdd7866eb4a9b82ca13a89d6d7bb7043e48d8212265`

### 12.2 大规模正式启动前核对清单（Pre-launch Checklist）

1. **[必须阻塞门禁] 准备双人 FaceID SFT 父权重**：将 `configs/native_v911_dual_rl.json` 中的 `initialization.path` 与 `initialization.sha256`（当前暂绑 `native-v911-faceid-init.pt`）替换为**已完成双人 FaceID SFT 验收**的 V9.1.1 Checkpoint 及对应 SHA256（确保 `is_faceid_sft_trained=true`、`completed_updates > 0`）。
2. **确认 Reward ID 后端环境**：当前 `qwen21` 与 `SDPose` 环境均缺 `omegaconf`，无法直接加载本地 AdaFace-KPRPE；如正式训练需开启 AdaFace-KPRPE，须指定包含 `omegaconf` 与 `rpe_index_cpp` 的隔离评估解释器，否则继续使用已实测对齐的 `glintr100` (`AntelopeV2`)。
3. **验证双卡空闲显存**：Policy 卡需 ≥ `24 GiB`（实测峰值 `20.6 GiB`），Reward 卡（SDPose + SpatialReward-8B）需 ≥ `30 GiB`。
4. **先做 `--updates 5` 的 SFT 小规模验证**：确认新双人 SFT 起点下的 `spatial_hand` 检出率与有效梯度再放量至 100+ updates。

### 12.3 正式自动化流水线参考启动命令（完成上述第 1 项双人 SFT 后执行）

```bash
nohup env PYTHONNOUSERSITE=1 /home/shangguanrz/nihaochen/envs/qwen21/bin/python -u \
  scripts/train/run_native_dual_rl_pipeline.py run \
  --exp-root /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-dual-rl-prod-v1 \
  --sft-config /home/shangguanrz/project/pic-edit/configs/native_v911_dual_rl.json \
  --sft-checkpoint /ABS/PATH/TO/dual_faceid_sft_verified.pt \
  --sft-sha256 <VERIFIED_SFT_SHA256> \
  --policy-profile joint-heads \
  --reward-profile v911_dual \
  --spatial-mode face-id-hand \
  --spatial-model /data/shangguanrz/models/rl/SpatialReward-8B \
  --spatial-weight 0.25 \
  --spatial-min-hand-px 36 \
  --spatial-min-face-px 48 \
  --policy-gpu 2 --reward-gpu 0 \
  --updates 100 --groups-per-update 2 --group-size 8 \
  --steps 10 --eval-steps 20 --sde-preset distributed \
  --validate-every 10 --save-every 10 \
  --sampling-mode stratified \
  > /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-dual-rl-prod-v1/logs/launcher.log 2>&1 < /dev/null &
```
