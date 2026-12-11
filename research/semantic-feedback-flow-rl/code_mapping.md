# 代码模块对照与迁移规划（Code Mapping）

> 所有路径与符号均对照本地仓库 `d:\codeplus\pictureedit` 与克隆快照核实（2026-12-11）。

## 1. 现有仓库 ↔ Flow-Factory 核心模块对照表

| 功能维度 | 本仓库现有实现（`native_rl` / `native_v62` / `qwen21-hand-prior-lora`） | Flow-Factory (`9714dbc9...`) | 新模块 `qwen21_semantic_rl` 的迁移与取舍 |
|---|---|---|---|
| **可训练参数与注入** | `native_rl` 仅训 Native V6.2/V7 Adapter 头（`ParameterCatalog`），冻结 Qwen；`qwen21-hand-prior-lora` 用官方 DreamBooth 脚本注入 rank=16 注意力 LoRA（`to_q,to_k,to_v,to_out.0`）；`frozen_bfs_lora.py` 列出 Qwen2.1 投影层名并含 `_freeze_report` / `_tensor_digest` | `BaseAdapter.apply_lora()`（PEFT LoRA 注入 DiT）+ `load_lora_parameter_values()` + `use_ref_parameters()`（`disable_adapter()` 切换参考策略） | **`lora.py`**：自省 `transformer.named_modules()` 确认实际线性层，默认注入 Attention Q/K/V/O + Image Stream FFN（r=32, alpha=32）；复用 `frozen_bfs_lora.py` 的指纹与冻结审计工具 |
| **多图条件与画布** | `native_v5/conditioning.py::encode_pair` & `reference_inputs`（按 Canvas 固定分辨率编码，禁止 area 自动缩放）；`qwen_runtime.py::Qwen21IPERCache`；`qwen21_multiimg.py::image_slot_spans` | `QwenImage21Adapter`（`models/qwen_image_21/qwen_image_21.py`）封装 `MultiImageBatch`，含自动 `calculate_dimensions` 缩放与前缀 KV 缓存 | **`conditioning.py`**：复用 `native_v5` 的无缩放 Canvas 编码与 `image_slot_spans` slot 校验，解除 Native `ROLES` 硬绑定，支持 `[source, pose, (interaction), (failed_Y0)]` 任意有序参考列表 |
| **采样与轨迹回放** | `native_v62/generation.py::generate_native`（`calculate_shift`、`retrieve_timesteps`、`step_override`、`pipe._pack_latents`）；`native_rl/runner.py::NativeRollout`（每条保存 1 步 `Replay`，含 `audit_replay` 校验 `|ratio-1|<=1e-4`） | `FlowMatchEulerDiscreteSDEScheduler.step` + `CoupledReplayRuntimeMixin`（多步 SDE、`seeded_sde_transitions`、可选损失外前缀 KV 缓存） | **`sampler.py`**：沿用 `generate_native` 调度器与 `step_override` 架构（不依赖 Native features），支持可配置单步轮换或指定多步 SDE，保存完整轨迹、噪声/状态及 token 级 `Replay` |
| **Flow-SDE 与 LogProb** | `native_rl/objective.py::transition()`（L13-29）：已用 Flow-Factory v0.5.0 公式，但 L29 用 `density.flatten(1).mean(1)` **提前聚合空间维度** | `FlowMatchEulerDiscreteSDEScheduler.step` 用 `stable_mean_except_batch` 在 FP64 对非 batch 维求均值 | **`flow_sde.py`**：与 `objective.transition` 数学完全一致，但仅对 64 个通道求均值，保留 `[B, T]` packed target token 级对数概率 `log_density_tokens` |
| **优势计算与多奖励** | `native_rl/objective.py::advantages()`（FP64 `gdpo` / `gdpo-guarded` / `sum`、方差门槛 `std_floor`、冲突统计）；`apply_absolute_costs()` | `AdvantageProcessor.compute_gdpo()`（FP64 + `global_std`） | **`advantage.py`**：区域级优势在每个语义区域内独立算组内标准化（防近零方差放大、防有效样本不足误算，**不叠加 GDPO**）；全局辅助约束直接调用 `objective.advantages(mode='gdpo-guarded')` |
| **策略损失与 KL** | `native_rl/objective.py::clipped_loss()`（PPO clip + exact Gaussian KL $\frac{\|\mu-\mu_{\text{ref}}\|^2}{2s_t^2}$）；`runner.py::FrozenReference` | `GRPOTrainer.optimize()` + `GRPOGuardTrainer._guard_ratio()`；`CoupledReplayRuntimeMixin._reference_kl_divergence()`（未除以 $2s_t^2$） | **`spatial_loss.py`**：按各区域 token 掩码计算局部代理对数比并独立 clip，加全局项与精确高斯 KL；参考均值通过 `FrozenReference.use()` 或 `disable_adapter()` 在无梯度边界下获取 |
| **联合梯度与正则** | `native_rl/runner.py::update_policy()`（L213-262）：分别 backward RL 与 `RegionFM`、暂存梯度、计算梯度范数与余弦、按 `max_grad_ratio` 限幅 | 不支持与外部 SFT/蒸馏微批的混合梯度冲突监测 | **`joint.py`**：直接借鉴 `update_policy()` 的分项 backward + 梯度范数/余弦监控与交替调度机制，统一组合 Spatial RL、Velocity Distillation、SFT 与 KL |
| **多模态裁判与打分** | `native_rl/spatial_worker.py::SpatialWorker`（持久子进程 JSONL + 顺序校验 + 确定性重试）；`spatial_reward.py::hand_rois / interaction_roi / roi_box`；`sdpose.py`；`joint_pilot_metrics.py::IdentityMetric`；`background.py` | 异步 Reward Server 协议 + `PickScore`/`UnifiedReward` 客户端 | **`judge/` + `regions.py` + `rewards.py`**：新增 `DeepSeekBackend` / `OpenAICompatibleBackend` / `LocalQwenVLBackend` / `MockJudge`，复用 `spatial_reward.py` 的裁剪框与 `sdpose.py`/`IdentityMetric`/`background.py` |
| **断点续训与校验** | `native_rl/checkpointing.py`（`commit.json` SHA 绑定 + AdamW + RNG）；`qwen21_multiimg.py::save_training_state / resume_training_state` | `accelerate.save_state` | **`checkpoint.py`**：保存 LoRA `safetensors`、AdamW 状态、CPU/CUDA RNG、计数器、run signature 与 `policy_version`，生成 `.commit.json` |

## 2. 其他外部参考仓库的核心借鉴清单

| 来源仓库 | 借鉴文件与符号 | 移植目标模块 | 说明 |
|---|---|---|---|
| **Edit-R1 (`4217f251...`)** | `reward_server/prompt_template.py`、`reward_server.py::LogitsSpy`、`stat_tracking.py::PerPromptStatTracker` | `judge/prompts.py`、`judge/logprob_score.py`、`advantage.py` | 借鉴 task requirement 注入、`0..4` 离散 token 概率加权及低方差/高饱和过滤；修复硬编码 token ID 问题 |
| **Edit-RRM (`2604.27505`)** | 论文 Appendix A.1–A.2 | `judge/rubric.py`、`judge/critique.py` | 迁移 `Follow / Keep / Quality` 三类动态 Rubric 机制，在采样前按条件生成并组内锁定 |
| **ReflectionFlow (`5aaddacd...`)** | `train_flux/train/data.py`、`tts/tts_reflectionflow.py` | `correction.py`、`correction_data.py` | 迁移错误图+反思文本组织、质量门筛出高质量 `(Y0, critique, error_mask, Y1)` 四元组闭环 |
| **SpatialFlow-GRPO (`2606.26872`)** | 论文 Eq. (2)–(13)、App. A.3 | `regions.py`、`advantage.py`、`spatial_loss.py` | 迁移分区域 $\bar{\delta}_{i,t,r}$、面积幂次加权 $\tilde{w}_{i,r}$、重叠均值归属与全局-区域渐进融合选项 |
| **PE-OPSD (`2609.36638`)** | 论文 Eq. (3)–(4)、App. A | `distill.py` | 迁移 Student（无反馈条件）与 Teacher（带 `Y0` 与纠错语义）在同一 `x_t` 上的 stop-grad 速度场蒸馏 |
