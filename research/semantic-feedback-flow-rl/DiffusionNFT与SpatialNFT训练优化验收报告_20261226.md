# DiffusionNFT 与 Spatial NFT 训练优化验收报告（2026-12-26）

本报告记录针对《DiffusionNFT 与 Spatial NFT 训练优化计划清单》的工程完善、第一关至第六关实机验收证据及第十关扩展性评估。**全程未启动正式六组训练、未调用付费外部 VLM Judge API、未产出或发布新生产权重**，严格遵守执行边界与独立验收门禁。

---

## 1. 算法完善清单核对（对应计划第二、三、四、五、六节）

### 1.1 DiffusionNFT 与 Spatial NFT 代码落点

| 模块 | 新增 / 完善能力 |
|---|---|
| [`edit_nft.py`](../../src/pose_control/qwen21_semantic_rl/edit_nft.py) | 支持 `global` / `spatial` / `joint` 三种目标、多 Prompt 联合训练、任意 `candidates >= 2`（8/16/24/48）、纯 40 步 ODE 校验、多时间位置反向传播与奖励复用、全批标准差归一化、独立 `beta`/`clip`、`old_interval`（1 或 2）、`old_schedule`（`linear`/`verl` 延迟 EMA）、整批梯度累积一次性 Adam 更新、策略偏移检查与回滚、**`stage_weighting`（分阶段区域权重，Exp F）**、**`anomaly_guard`（严重错误截断正优势，Exp E）**、**`audit_gradients`（零侵入 LoRA 真实梯度审计）**、**`save_checkpoint`/`load_checkpoint` 完整断点恢复**与 `reward_stats` 统计 |
| [`nft_schedule.py`](../../src/pose_control/qwen21_semantic_rl/nft_schedule.py) | 确定性 `uniform` / `stratified` 时间位置采样、`old_decay`（线性与 `verl-omni` 延迟 EMA）、`noise_stage`（高 `t≥0.65` / 中 `0.30≤t<0.65` / 低 `t<0.30`）及沿 39 个内部 sigma 均值归一化为 `1.0` 的 `stage_slot_multipliers` / `stage_global_multiplier` |
| [`spatial_nft.py`](../../src/pose_control/qwen21_semantic_rl/spatial_nft.py) | 空间 token 级 DiffusionNFT 损失、软边界与 16×16 有效覆盖面积归一化、非目标区域 `outside = valid * (1 - masks.amax(1))` 参考保护、新增可选 `slot_multipliers` 支持时间阶段信用分配 |
| [`nft_regions.py`](../../src/pose_control/qwen21_semantic_rl/nft_regions.py) | 逐人逐脸逐手独立 Advantage 绑定、正负重叠消歧与同号分摊、`reserved` 阻断整图奖励覆盖局部负向信号与保护区、新增 `truncate_severe_advantages`（归一化后截断不重中心化）、新增无效/低方差/区域覆盖率/冲突 token 占比/保护 token 占比统计 |
| [`gradient_audit.py`](../../src/pose_control/qwen21_semantic_rl/gradient_audit.py) | 在原有逐项 `norms`/`cosines` 基础上新增真实向量梯度抵消率 `cancellation`（`1 - \|\|Σg_i\|\| / Σ\|\|g_i\|\|`），拆分 `local_slots` 与 `policy_terms` |
| [`nft_policy.py`](../../src/pose_control/qwen21_semantic_rl/nft_policy.py) 与 [`checkpoint.py`](../../src/pose_control/qwen21_semantic_rl/checkpoint.py) | `PolicyState` 校验参数名序、支持 `decay=None` 延迟刷新 Old；`checkpoint.py` 仅对带签名 `edit_nft_signature` 的 EditNFT 启用 `optimizer_kind="Adam"` 并严格保留历史 `AdamW` 校验口径 |
| [`nft_ablation.py`](../../src/pose_control/qwen21_semantic_rl/nft_ablation.py) | 固化第一阶段推荐配置（`8×8×40步×4分层时间×10更新 = 640候选/组`，六组 `3,840` 候选，原生分辨率，LoRA Rank 32）及 A–F 六组单变量消融校验器 `validate_ablation_matrix` |

### 1.2 奖励机制现状与离线校准门禁（计划第四节）

- **已具备并接入现有体系的奖励**：人脸身份（`SCRFD + glintr100`，另已完成 `AdaFace-KPRPE` 在小脸 `Task_001` 上 `+21.3 pp` 盲评一致率实测）、人脸结构与细节、手指拓扑/手腕/形状/纹理/手势、SDPose-Wholebody + YOLO11x（唯一骨架标准）、双人交互接触、Source A 背景保持、人体残肢/多余人物/重复人脸拦截（`anatomy_gate.py`）。
- **严重错误正优势截断离线回归**（`scripts/audit/audit_nft_reward_calibration.py`）：对 `author5_pair_469_653cfa4c` 类“多脸但局部手势高分”场景，验证 `anomaly_guard=True` 将候选 0 的全局优势 `1.8727 → 0.0`、局部正槽位 2 处全量截断（抑制质量 `1.30`），且不改变其余正常候选优势（无重中心化畸变）。
- **新增奖励准入门禁（严格执行计划 4.12）**：
  - `HADM-L + MagicAssessor`（局部复核）与 `DiffDoctor`（整图异常定位）在 V3 80 图离线对照中已验证 8 选 1 干净 Top-1 从 `6/8 → 7/8` 且 VLM 复核量减少 `98.0%`，但独立 Stage 3 留出池严格去重后仅剩 **6 组 48 图**（`fused_fingers=1`、`face_defects=6`、`pose_det_not_two=0`），**未达 30/30/30/100 生产准入门槛，当前状态锁定为 `OFFLINE_REVIEW_ONLY_BLOCKED_FOR_ONLINE_RL`**。
  - `EditScore`（腾讯 UniRL）与 EVR 多参考复核当前本地磁盘无锁定权重与离线基准，**暂不接入在线训练**，待独立离线基准通过后再准入。

---

## 2. 第一关至第六关实测验收汇总

### 第一关：官方及社区算法源码对齐审查 — **PASS**

- **Qwen-Image-2.1 §5.2**：原生像素 32 倍补齐（不缩放）、40 步去噪、多 Prompt 整批累积、单次 Adam (`1e-5`) 更新、参考 token 不加噪不入损，已逐项核对一致。
- **NVlabs/DiffusionNFT (`cbb14f84`)**：`v_± = v_old ± β(v_θ - v_old)`、自适应 L1 分母 `clamp_min(1e-5)`（`stopgrad` + float64 有效掩码加权）、`r = 0.5(1 + clip(A/C, -1, 1))`、`C/β` 缩放、全批总体标准差 `std(correction=0) + 1e-4`、参考速度惩罚 `1e-4` 与 `min(0.5, 0.001 × step)` 线性 Old 衰减已完全对齐。
- **verl-omni (`444bcabb`, PR #901)**：多时间位置反传、梯度累积、Old 刷新间隔 1/2 及延迟 EMA `max(0, min(0.999, (step - 75) × 0.0075))` 已对齐。
- **Flow-Factory**：条件预编码 CPU 缓存（单条件 21–28 MB，编码后卸载 `text_encoder` + `vae` 释放 **18.22 GB** 显存）、分层时间采样、每候选单次 LoRA 快照切换已落盘；因 Qwen-2.1 DiT 采用联合注意力且 LoRA 挂载在注意力投影层，训练态不做跨步静态 KV 复用，推理态静态参考 KV 缓存留作下一阶段提速项。
- **审查中发现并修复的 3 处初稿缺陷**：(1) `_candidate_loss` 在 `joint` 模式下对 `terms["slots"]` 由 `.sum()` 修正为批安全的 `.sum(-1).mean()`，并修复向全局子项透传 `stage_weighting`/`anomaly_guard` 触发校验报错的 bug；(2) `EditNFT` 补齐 `save_checkpoint`/`load_checkpoint` 并在恢复后以冻结 `reference` 快照回验 `parent` 摘要，防止断点续训破坏 `edit_nft_signature`；(3) 为 `global` 目标禁止静默无操作地开启 `anomaly_guard` / `stage_weighting`。

### 第二关：损失公式与梯度数值一致性 — **PASS**

执行 `python scripts/audit/audit_qwen21_edit_nft.py`（CPU 严格对比分批累积与整批稠密参考）：

| 模式 | 规模（Prompt × 候选 × 时间） | 样本-时间对总数 | 最大损失绝对误差 | 最大梯度绝对误差 |
|---|---|---:|---:|---:|
| Global DiffusionNFT | `80 × 48 × 39` × 10 批 | 1,497,600 | `1.33 × 10⁻¹⁵` | `1.12 × 10⁻⁸` |
| Spatial NFT | `8 × 8 × 4`（分层） | 256 | `5.79 × 10⁻⁸` | `7.45 × 10⁻⁹` |
| Global + Spatial Joint NFT | `8 × 8 × 4`（分层） | 256 | `7.77 × 10⁻¹⁶` | `2.98 × 10⁻⁸` |
| Joint + Staged (`phase_credit`) | `8 × 8 × 4`（分层） | 256 | `2.22 × 10⁻¹⁶` | `9.31 × 10⁻⁹` |

另在单元测试中通过自动微分验证：**强正向整图优势 (`+5.0`) 对人脸 token、保护区 token 及 padding token 产生的梯度变化严格为 `0.0`**，确保整图奖励不会覆盖局部负向信号。

### 第三关：历史 Rollout Bank 离线梯度消融 — **PASS**

在 `sg` 上对历史 `phase1-run-20261221T0825Z/Rollout数据池/index.jsonl` 中全部 **31 组有效且通过 `bank.commit.json` SHA256 校验的真实历史 Rollout Bank**（每组 8 候选 × 39 内部时间位置 = 9,672 次真实潜变量梯度计算，64 次重复采样，严格只读不写回训练）完成时间采样与噪声阶段权重消融：

| 阶段权重 | 采样方式 | 时间位置 `k` | 相对误差（越低越好） | 与 39 位置 Oracle 余弦（越高越好） | 梯度方差迹 | 每组反传次数 |
|---|---|---:|---:|---:|---:|---:|
| `uniform` | `uniform_interior` / `stratified` | 1 | 3.3398 | 0.3774 | `8.99 × 10⁻⁵` | 8 |
| `uniform` | `uniform_interior` | 4 | 1.5942 | 0.5878 | `1.97 × 10⁻⁵` | 32 |
| **`uniform`** | **`stratified`** | **4** | **0.7295 (-54.2%)** | **0.8137 (+0.2259)** | **`4.17 × 10⁻⁶` (4.73×↓)** | **32** |
| `uniform` | `uniform_interior` | 10 | 0.9204 | 0.7515 | `6.89 × 10⁻⁶` | 80 |
| `uniform` | `stratified` | 10 | 0.3364 | 0.9383 | `9.29 × 10⁻⁷` | 80 |
| **`phase_credit`** | **`stratified`** | **4** | **0.7420** | **0.8066** | **`3.19 × 10⁻⁶` (-23.4%)** | **32** |
| `phase_credit` | `stratified` | 10 | 0.3217 | 0.9440 | `6.17 × 10⁻⁷` | 80 |
| `mid_low_local` | `stratified` | 4 | 0.7816 | 0.7851 | `2.86 × 10⁻⁶` | 32 |

- **关键发现 1（强支撑第一阶段 `k=4 + 分层随机`）**：分层随机 `k=4`（余弦 `0.8137`，相对误差 `0.7295`）全面击败均匀随机 `k=10`（余弦 `0.7515`，相对误差 `0.9204`），以 **2.5× 更低反传开销**获得更高梯度保真度；而旧版 `k=1` 余弦仅 `0.3774`，噪声极大。
- **关键发现 2（噪声阶段梯度分布与 Exp F 动机）**：在 31 组真实历史 bank（26 组含双部位）中，`uniform` 权重下高噪声段梯度范数（`3.18e-2`）是低噪声段（`1.06e-2`）的 **3.0 倍**，且中噪声段脸手余弦最低（`0.108`）、抵消率最高（`16.79%`）；启用 `phase_credit` 后三段范数均衡为 `2.19 : 2.20 : 1.41`，中低噪细节信用显著抬升，同时 `k=4` 方差迹再降 `23.4%`。
- **关键发现 3（多 Prompt 与 Joint NFT 动机）**：31 组真实历史 bank 上，平均局部优势标量抵消率 `28.35%`、单组无效槽位率 `56.26%`、低方差区域率 `51.80%`、局部激活覆盖仅占有效画布 `6.11%`（非目标区占 `93.89%`），直接量化证明单 Prompt 局部训练方差高且大量画布缺乏信用，需要 `8×8` 多 Prompt + `Global + Spatial` 联合优化。

### 第四关：单元测试、CUDA 测试与恢复测试 — **PASS**

- **本地 CPU 全量单测**：`156 passed, 3 skipped (CUDA)`（覆盖 `test_semantic_rl_edit_nft.py`、`test_semantic_rl_nft_regions.py`、`test_semantic_rl_nft_schedule.py`、`test_semantic_rl_checkpoint.py`、`test_face_hand_phase1.py`、`test_face_hand_orchestrator.py`、`test_semantic_rl_spatial_loss.py`、`test_semantic_rl_anatomy_gate.py`、`test_semantic_rl_review_fixes.py`），包括 `audit_gradients=True/False` 逐 bit 等价性、断点续训后第 3 步与不中断运行逐 bit 等价性、`old_interval=2` 与 `verl` EMA、六组单变量矩阵校验。
- **`sg` RTX 6000D CUDA 集成测试**：**`4/4 passed`（13.46s）**，覆盖真实 Diffusers `QwenImage21Transformer2DModel` + PEFT LoRA 的 `test_real_qwen_edit_nft_cuda`、`test_real_qwen_joint_staged_checkpoint_cuda`（含 Joint + `phase_credit` + `anomaly_guard` + `GradientAudit` + CUDA 断点恢复逐 bit 等价）、`test_real_diffusers_pack_latents_row_major` 及 `test_training_resume_restores_all_cuda_rng_streams`。

### 第五关：完整 7B 模型单组真实训练验证 — **PASS**

在 `sg`（NVIDIA RTX 6000D 89.17 GB）加载真实 7B `Qwen-Image-2.1`（基座清单 SHA256 `12075ae6...`，父 LoRA `semantic_rl_step16` rank=32，加载后摘要 `5fb12afc...`，开启 gradient checkpointing），使用真实 `train` 样本 `author4_pair_664_653e6ed7`（原生 `1440×1080 → 1440×1088`，6,120 目标 token），离线确定性评分（零外部 API）：

| 子项 | 配置 | 耗时 | 峰值分配 / 预留显存 | 关键结果 |
|---|---|---:|---:|---|
| 5a Global NFT | `1×2×4`（分层） | 420.9s | `25.24 / 26.51 GB` | `accepted=True`，`delta_l2=0.07563`，`max_vel_mse=8.96e-5` |
| 5b Joint+Staged+Guard+GradAudit | `1×2×4`（`phase_credit`+`anomaly_guard`） | 754.3s | `26.05 / 27.18 GB` | `accepted=True`，`delta_l2=0.06880`；严重候选全局 `0.9993→0.0`、局部截断 3 槽（质量 `1.70`）；真实 LoRA 局部梯度抵消率 `28.56%`、策略总抵消率 `35.32%` |
| 5c 40 位置速度偏移画像 | pos `0..39` | — | — | `min=2.84e-5` (pos 13)，`median=3.99e-5` (pos 7)，`p95=2.23e-4` (pos 1)，`max=7.38e-4` (pos 0，为中位数 18.5×，证实须逐位置校准上限) |
| 5d 7B 断点保存与恢复 | `Adam` + `Old` + `Ref` + RNG | — | — | 扰动权重后恢复逐 bit 一致（`56d94001fc840fd3...`），父参考摘要恢复 `5fb12afc7a63b3b8...` |
| 5e 策略偏移回滚保护 | 严格上限 `1e-12` | — | — | `accepted=False`（实测 `4.23e-5` 触发拦截），权重、Adam 与 Old 100% 回滚 |

### 第六关：多 Prompt 显存、吞吐量与评分成本验收 — **PASS**

在 `sg` RTX 6000D 上使用 8 条真实不同双人原生分辨率样本（7 条 `1440×1088` + 1 条 `1088×1088`）执行完整 8-Prompt 联合训练步（`8×2×4 = 16` 候选、64 次反传、Joint + `phase_credit` + `anomaly_guard`）：

- **显存与条件缓存**：
  - 8 条原生条件预编码总耗时 **`9.99s`**，CPU 缓存总计 **`217.76 MB`**（`21.6–28.4 MB/条`）。
  - 卸载 `text_encoder` + `vae` 后 DiT+LoRA 常驻显存由 `32.63 GB` 降至 **`14.41 GB`**。
  - 8-Prompt 全程峰值显存仅 **`26.29 GB` 分配 / `31.70 GB` 预留（余量 `57.5 GB` / `89.17 GB`）**，单卡零 OOM 风险。
- **吞吐分解与第一阶段算力账本**：
  - 端到端耗时 **`3,495.67s`（`218.48s / 候选`）**：其中 **40 步 ODE 采样占 `62.4%`（`136.28s / 候选`）**、4 位置反传占 `35.9%`（`78.49s / 候选`，`19.62s / 次反传`）、速度审计占 `1.5%`（`3.23s / 候选`）。
  - 当前 `bs=1` 串行口径折算第一阶段推荐配置（`8×8×4`）：单次有效更新约 **`3.88 小时`**，单组 10 更新（640 候选）约 **`38.84 小时`**（1.62 GPU-天），六组 3,840 候选约 **`233.0 小时`**（若 6 组共享 U01 的 64 候选则为 `213.6 小时`）。
  - **显存换速度优化空间（直接可读结论）**：因峰值显存仅占用 `31.7 / 89.2 GB`（闲置 57.5 GB），且同 Prompt 8 候选共享完全相同的 `Condition`，在正式开跑前将 ODE 采样改为组内微批（`bs=2..4`）可显著压缩占比 `62.4%` 的采样耗时（预计单组可由 `38.8h` 降至 `14–20h`）。
- **评分成本账本（基于历史 `budget_ledger.json` 实测均值）**：
  - 历史 40 组（320 候选）实耗 `5,129,720 tokens`（均 **`128,243 tokens / 8候选组`**，`16,030 tokens / 候选`，失败重试率 `15%`）。
  - 第一阶段单组（80 组 / 640 候选）预计 **`~10.26M tokens`**（含 15% 重试冗余约 `11.8M`）；六组（480 组 / 3,840 候选，共享 U01 为 440 组）预计 **`~56.4M–61.6M tokens`**（含重试冗余 `~65M–71M tokens`）。

---

## 3. 第十关：多卡迁移、全参数训练与专家蒸馏工程评估

| 维度 | 当前状态与硬件边界 | 推荐演进路线（对应计划 P2） |
|---|---|---|
| **多卡迁移（FSDP2 / DP）** | 单张 RTX 6000D（89 GB）跑 7B LoRA Rank 32 仅占 `26.3–31.7 GB`，显存远非瓶颈，**瓶颈在 40 步 ODE 采样串行墙钟时间** | 第一阶段优先做 **数据并行（Prompt/候选级 DP，零权重分片通信）** 或单卡同条件 `bs=2..4` 批采样即可线性加速 2–8×；仅当未来切向全参数训练或 >20B 基座时再引入 `verl-omni` FSDP2 + 推理/训练权重同步 |
| **全参数训练 vs LoRA** | 7B bf16 全参数 + Adam 状态约需 `7B × (2 + 4 + 4 + 4) ≈ 98 GB`（不含激活与 Old/Ref 双快照，加上双快照与激活需 `>160 GB`，单卡不可行）；LoRA Rank 32/64 仅 ~0.1–0.2B 可训参数，单卡余量充裕且抗灾难性遗忘 | 第一、二阶段坚定使用 **LoRA Rank 32（后续消融 Rank 64）**；全参数微调仅在多卡（≥4×80GB）+ FSDP2 + 大规模（>10k 提示）清洗数据到位后评估 |
| **多专家 RL 与 On-Policy Distillation** | Qwen-2.1 论文用 4 专家各 38,400 候选 + 90×160×1 步在线蒸馏合并能力；当前已完成单/双人基础能力，但六组第一阶段消融尚未定型 | 严格按序推进：先完成第一阶段 6 组消融（第 7–8 关）确认最优单方案 → 扩大规模验证收益可重复（第 9 关）→ 若出现“手部专家与身份/背景专家显著权衡”再拆分专精 LoRA 并在自有 40 步 ODE 轨迹上做 On-Policy 速度蒸馏 |

---

## 4. 下一步执行边界（等待审批进入第七关）

- **已完成**：第一关至第六关全部通过，第十关评估完成，所有核心代码、单测、离线审计与六组单变量配置均已就绪。
- **待您确认后启动（第七、八、九关）**：
  1. 是否批准开启第一阶段六组正式消融（或先跑 D vs B / D vs C 最小子集验证），以及外部 VLM Judge 预算上限（按实测约 `10.3M–11.8M tokens / 组`）。
  2. 是否在正式开跑前先合入“同 Prompt `bs=2..4` 批采样”提速改造，以将单组 640 候选的 GPU 耗时由 `38.8h` 压缩至 `~15–20h`。
