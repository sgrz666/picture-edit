# 论文与开源代码调研报告（Paper & Repository Review）

> 调研日期：2026-12-11。所有 Commit SHA、License、文件路径与符号均在本地克隆与 arXiv 原文核验后记录；未核实或仓库中不存在的路径均如实标注。

## 0. 外部仓库版本与许可证总表

| 仓库 | URL | Commit SHA（2026-12-11 实测） | License | 备注 |
|---|---|---|---|---|
| **Flow-Factory** | `https://github.com/X-GenGroup/Flow-Factory` | `9714dbc9b8a341ea3cdd08a1bbfc0d8d0e23757d` | Apache-2.0 | 含 `QwenImage21Adapter` 与 `grpo`/`nft`/`gdpo` |
| **flow_grpo** | `https://github.com/yifan123/flow_grpo` | `879042cf5707f8b90daa98d147d7deac2317c5da` | MIT | 原版 Flow-GRPO（Qwen-Image 1.x / Edit） |
| **verl-omni** | `https://github.com/verl-project/verl-omni` | `0b4c8061b79a7803101bc49c38194db4e8ddc3fc` | Apache-2.0 | 含 FlowGRPO/GRPOGuard/DiffusionNFT 算子 |
| **Edit-R1** | `https://github.com/PKU-YuanGroup/Edit-R1` | `4217f251a5abd3ca9ef2f9b4eee851a14f744f84` | Apache-2.0 | UniWorld-V2 官方实现，含 `reward_server/` |
| **ReflectionFlow** | `https://github.com/Diffusion-CoT/ReflectionFlow` | `5aaddacd0e7e799f617846bdffd0dc7828eabd72` | **未声明**（根目录无 `LICENSE` 文件） | 含 `train_flux/`、`tts/`、`reward_modeling/` |
| **Reflect-DiT** | `https://github.com/jacklishufan/Reflect-DiT` | `e2d5ccfb8504024af737bfa0de0378e9aef184a4` | **未声明**（根目录无 `LICENSE` 文件） | 基于 SANA 的反思历史 DiT |
| **GDPO** | `https://github.com/NVlabs/GDPO` | `4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115` | Apache-2.0 | `trl-GDPO` 与 `verl-GDPO` |
| **DiffusionNFT** | `https://github.com/NVlabs/DiffusionNFT` | `cbb14f84b8312b620390dfcbe2fab69c1383b104` | Apache-2.0 | 正负策略前向过程 RL |
| **DiffusionOPSD** | `https://github.com/worldbench/DiffusionOPSD` | `b25bd090e4ffb14a962a2dd233e0d155b524404d` | Apache-2.0 | 可微奖励梯度的 On-policy 自蒸馏 |
| **Qwen-Image** | `https://github.com/QwenLM/Qwen-Image` | `6b5e1f5cec987d404be5ac6657db3b9aacb56a89` | Apache-2.0 | 官方推理与提示词增强脚本 |
| **diffusers** | `https://github.com/huggingface/diffusers` | `c09288269fc9aa6902686dc29c38ef6af77c8d65` | Apache-2.0 | 上游 `qwenimage` 与 `qwenimage21` 源码参考（稀疏检出） |

### 提示路径核验修正清单
- **Flow-Factory**：任务书中列出的 `guidance/rewards.md`、`guidance/workflow.md` 在当前 HEAD 中**未找到**（仓库根目录无 `guidance/` 目录）；`src/flow_factory/trainer` 实际目录名为 `src/flow_factory/trainers/`；`examples/grpo/lora/qwen_image_2_1/` 存在（含 `default.yaml`、`geneval.yaml`）。不存在 `sde_step_with_logprob` 函数（由 `FlowMatchEulerDiscreteSDEScheduler.step` 实现）。
- **verl-omni**：仓库中无 `examples/flowgrpo_trainer/qwen_image_edit/`（实际为 `examples/flowgrpo_trainer/qwen_image_edit/` 存在于 `examples/flowgrpo_trainer/qwen_image_edit/run_qwen_image_edit_lora*.sh`，而核心代码在 `verl_omni/pipelines/qwen_image_edit_flow_grpo/`）；无 `qwen21` 与 `gdpo` 实现。
- **Edit-R1**：`reward_server/`、`scripts/train_nft_qwen_image_edit.py`、`config/qwen_image_edit_nft.py`、`reproduction/` 均存在；`reward_server/test_reward_server.py` 引用的 `assets/ref_image.png` 未包含在仓库中。
- **ReflectionFlow**：`train_flux/`、`tts/tts_reflectionflow.py`、`reward_modeling/` 存在；提示中的 `tts/tts_t2i_noise_prompt_scaling.py`、`tts/verifier_filter.py`、`reward_modeling/test_reward.py` **未找到**（实际测试脚本和验证器位于 `tts/verifiers/{openai_verifier.py,nvila_verifier.py}` 与 `reward_modeling/{train_reward.py,trainer.py}`）。

---

## 1. P0：强化学习训练底座

### 1.1 Flow-Factory (`9714dbc9...`)
1. **元信息**：X-GenGroup 开源框架（未对应单一论文），Apache-2.0，支持 `Qwen-Image-2.1` 多图条件与前缀 KV 缓存。
2. **依赖**：特定捆绑 `diffusers` 子模块（与本仓库锁定的 `0.41.0.dev0` 不兼容，**禁止直接安装**）、`peft`、`accelerate`、`torch`。
3. **数学公式与源码对应**：
   - Flow-SDE 转移均值/方差/对数概率：`src/flow_factory/scheduler/flow_match_euler_discrete.py` 中 `FlowMatchEulerDiscreteSDEScheduler.step`，采用 `stable_mean_except_batch`（`src/flow_factory/scheduler/abc.py:26-35`）在 FP64 对非 batch 维度求均值。
   - 多奖励 GDPO：`src/flow_factory/advantage/advantage_processor.py` 中 `AdvantageProcessor.compute_gdpo`（L873-990）。
   - Qwen2.1 前缀 KV 缓存与多图适配：`src/flow_factory/models/qwen_image_21/qwen_image_21.py` 中 `QwenImage21Adapter`（`_prepare_condition_images`、`_prefill_kv_cache_one`、`_predict_velocity_one`）。
   - PPO 裁剪与 GRPO-Guard：`src/flow_factory/trainers/rl/grpo.py` 中 `GRPOTrainer.optimize`、`GRPOGuardTrainer._guard_ratio`。
   - Reference KL（非高斯方差加权，直接算 MSE）：`src/flow_factory/trainers/coupled/replay_runtime.py` 中 `CoupledReplayRuntimeMixin._reference_kl_divergence`（L231-244）。
4. **可复用/需自研**：本仓库 `native_rl/` 已迁移 Flow-Factory v0.5.0 的 `transition()`、`advantages()`（并扩展 `gdpo-guarded`）与 `clipped_loss()`；`QwenImage21Adapter` 自动缩放条件图破坏 Canvas 契约，**不可直接替换**，但可借鉴其 `BaseAdapter.apply_lora` / `disable_adapter()` 切换策略的写法。
5. **兼容性与最小验证**：禁止替换本仓库 `diffusers`。最小验证：用 `qwen_image_2_1/default.yaml` 思路对照我们的 `conditioning.py` 与 `flow_sde.py` 的单步回放精度 `|ratio-1| <= 1e-4`。
6. **算力**：单机 85GB RTX 6000D 在 512×512 分辨率开启 BF16 + gradient checkpointing 可运行 LoRA G=4~8；多图序列长时须保持 micro-batch=1。

### 1.2 Flow-GRPO (`879042cf...`)
1. **论文**：*Flow-GRPO: Training Flow Matching Models via Online RL*（Jie Liu et al., 2025），仓库 `https://github.com/yifan123/flow_grpo`，MIT License。
2. **源码对应**：`flow_grpo/diffusers_patch/sd3_sde_with_logprob.py::sde_step_with_logprob`（L49-89）实现 Flow-SDE 并用 `.mean(dim=tuple(range(1, log_prob.ndim)))` **提前聚合了所有空间和通道维度**；`flow_grpo/diffusers_patch/qwenimage_edit_pipeline_with_logprob.py` 与 `scripts/train_qwenimage_edit.py`（L857-873）面向 Qwen-Image 1.x（含 `transformer_ref` 独立拷贝与精确高斯 KL $\frac{\|\mu_\theta-\mu_{\text{ref}}\|^2}{2s_t^2}$）。
3. **复用与自研**：本仓库 `native_rl/objective.py` 已经采用相同 SDE 与高斯 KL 公式，但同样在 `density.flatten(1).mean(1)` 提前聚合并丢失 token 维。新模块 `flow_sde.py` 需仅对 64 个通道求均值，保留 `[B, T]` 空间 token 维度。

### 1.3 verl-omni (`0b4c8061...`)
1. **源码**：Apache-2.0；`verl_omni/pipelines/schedulers/flow_match_sde.py::FlowMatchSDEDiscreteScheduler.sample_previous_step`、`verl_omni/trainer/diffusion/diffusion_algos.py::{FlowGRPOLoss, GRPOGuardLoss, DiffusionNFTLoss, KLLoss}`、`verl_omni/pipelines/qwen_image_edit_flow_grpo/{diffusers_training_adapter.py, vllm_omni_rollout_adapter.py}`。
2. **结论**：不支持 Qwen-Image-2.1 与 GDPO，架构偏分布式 Ray/vLLM-Omni；不进行整体迁移，仅参考其 `GRPOGuardLoss` 与 `DiffusionNFTLoss` 算子结构。

### 1.4 GDPO (`2601.05242`, `4ad86b4f...`)
1. **论文**：*GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization*，Shih-Yang Liu et al.（2026-01），`https://github.com/NVlabs/GDPO`，Apache-2.0。
2. **公式与源码**：每项奖励独立组内标准化 $A_k = (r_k - \mu_{g,k})/(\sigma_{g,k}+\epsilon)$，加权求和后再执行 batch-wise 白化（`trl-GDPO/trl-0.18.0-gdpo/trl/trainer/grpo_trainer.py:1222-1249`）。
3. **在本发明中的定位**：本仓库 `native_rl/objective.py::advantages(mode='gdpo-guarded')` 已实现并增加了 `std_floor` 门槛。**关键界限**：GDPO 是多指标全局归一化，**不是**空间像素/区域信用分配；区域优势只在区域内按有效候选归一化，**不叠加 GDPO 批归一化**。

---

## 2. P0：多模态 Judge 与结构化评分

### 2.1 UniWorld-V2 / Edit-R1 (`2510.16888v3`, `4217f251...`)
1. **论文与代码**：*UniWorld-V2: Reinforce Image Editing with Diffusion Negative-aware Finetuning and MLLM Implicit Feedback*，Zongjian Li et al.（2025-10-19 v1, 2025-11-04 v3），`https://github.com/PKU-YuanGroup/Edit-R1`，Apache-2.0。
2. **源码对应**：
   - `reward_server/prompt_template.py::SCORE_LOGIT`（多图输入 + 任务 `requirement`）。
   - `reward_server/reward_server.py::{ModelWorker, LogitsSpy}` 与 `reward_server_transformers.py`：提取 `"0".."5"` 首 token logits 做 softmax 期望分（注意源码硬编码了 Qwen2.5-VL 的 token ID `[15..20]`，不可跨模型复用）。
   - `scripts/train_nft_qwen_image_edit.py`（L693-695, 963-968）与 `flow_grpo/stat_tracking.py::PerPromptStatTracker`：高均值低方差过滤 `mean > 0.9 & std < 0.05`。
3. **向 DeepSeek API 的适配**：实测 `deepseek-flash` 支持 `logprobs=True, top_logprobs<=5` 与 `json_schema` 严格输出。因模型先产出 `reasoning_tokens` 再输出 JSON，**不可直接取第 1 个输出 token**，而应按 token 文本偏移定位每个 region 的 `"score": <d>` 位置并读取该位置的 `top_logprobs`；若目标数值 token 覆盖概率 `<0.9`，严格回退离散分（绝不伪造连续概率）。

### 2.2 Edit-R1 / Edit-RRM (`2604.27505v2`)
1. **论文**：*Leveraging Verifier-Based Reinforcement Learning in Image Editing*，Hanzhong Guo et al.（2026-04-30 v1, 2026-05-20 v2）。**官方代码未发布**，仅能依据论文 Sec. 3 与 Appendix A.1–A.2 复现。
2. **核心机制**：
   - **Principle Decomposition（动态 Rubric）**：在观察任何候选图前，仅根据 `(x_ref, instruction)` 生成包含 `Follow`（指令遵循）、`Keep`（特征保持）、`Quality`（图像质量）三类的逐项检查规则，确保组内 8 张候选共用同一 `rubric_sha`。
   - **GCPO**：通过配对胜负指标对齐 pointwise CoT 裁判模型 RRM。**暂不用于训练 Qwen DiT**，亦暂不冷启动微调本地裁判。
3. **成本估算（DeepSeek API 实测口径）**：`deepseek-flash` 空闲时段（非工作日 9-12/14-18 时）缓存未命中输入 1 元/M tokens、缓存命中 0.02 元/M、输出 4 元/M；高峰时段翻倍（2 元 / 0.04 元 / 8 元）。单次图评（3 张 512 图+裁剪图，约 1500–2500 prompt tokens + 400–600 completion tokens）约 ¥0.004–¥0.01/次。Stage 1 150 图 × 3 次重复 ≈ 450 次调用 ≈ ¥2–¥5；20 轮 RL（G=8, 2 组/步）≈ 320 次调用 ≈ ¥1.5–¥3.5，完全在 ¥150 预算内。

---

## 3. P0：语义反馈驱动的图像纠错与 Qwen2.1 多图通路

### 3.1 ReflectionFlow (`2504.16080`, `5aaddacd...`)
1. **论文**：*ReflectionFlow: Enabling Inference-Time Reflection in Diffusion Models*，Le Zhuo et al.（2025-04，ICCV 2025），Paper CC BY 4.0，Repo 无 LICENSE 文件。
2. **机制与源码**：`tts/tts_reflectionflow.py`、`train_flux/flux/condition.py`、`train_flux/train/data.py`（L174 `f"{prompt} [Reflexion] {reflection}"`）、`train_flux/train/model.py`（Flow Matching loss $L = \|v_\theta(x_t,t,y,x_l) - (x_1 - x_0)\|^2$）。通过验证器筛选修正图 `Y1` 与错误图 `Y0` 配对。
3. **迁移方案**：不采用 FLUX RoPE 偏移实现，仅复用其**错误图 `Y0` + `[Reflexion]` 语义提示拼接 + 质量筛选器构造 `(source, pose, prompt, Y0, critique, error_mask, Y1)` 数据集**的设计。

### 3.2 Reflect-DiT (`2503.12271`, `e2d5ccfb...`)
1. **论文**：*Reflect-DiT: Inference-Time Scaling for Text-to-Image Diffusion Transformers via In-Context Reflection*，Shufan Li et al.（2025-03，ICCV 2025），Paper CC BY 4.0，Repo 无 LICENSE 文件。
2. **机制与源码**：`train_scripts/modeling/sana.py`、`encoder.py` 将最多 3 张历史坏图用 SigLIP 池化编码、用 Gemma-2-2B 编码反馈文本，经额外 2 层 `SanaTransformerBlockReflectionContext` 送入交叉注意力；Flow Matching 损失 `noisy = (1-sigma)*x_w + sigma*noise`, `target = noise - x_w`。
3. **设计决策**：按任务要求**不新增**独立的 Reflection Context Transformer/Adapter，而是直接复用 Qwen-Image-2.1 原生多图 VLM slot 与块因果条件通路。

### 3.3 Qwen-Image-2.1 原生多图条件通路（`diffusers` `c0928826...` & 本地仓库）
1. **核验源码**：`diffusers/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py`、`models/transformers/transformer_qwenimage21.py`、`examples/dreambooth/train_dreambooth_lora_qwenimage21_img2img.py`（L1891-1954），以及本地 `src/pose_control/qwen21_full/qwen_runtime.py`、`native_v5/conditioning.py`、`execution.py`。
2. **确认事实**：
   - VAE 下采样倍数为 **16×**，通道数 **64**（无 2×2 patchify）。
   - 条件图像同时进入两路：(1) `encode_prompt(prompt, image=[...])` 生成 Qwen3-VL 视觉 token 注入 `encoder_hidden_states`（在 `img_mask` 中占 `h*w//4` 个连续 slot）；(2) VAE `latent_dist.mode()` 经 `_pack_latents` 打包后**拼接在 noisy target 之前**（`[packed_cond_0, packed_cond_1, ..., packed_target]`），在单流 Transformer 内采用块因果注意力，只截取预测末尾 `[:, -th*tw:]` 计算目标速度场。
   - **Flow Matching 符号约定**：`noisy = (1 - sigma) * target + sigma * noise`，速度场目标 `v_target = noise - target`，干净图一步估算 `x0_hat = noisy - sigma * v_pred`。

---

## 4. P1/P2/P3：空间 RL、蒸馏、DiffusionNFT 与时间信用

| 论文 / 方法 | 元信息与许可证 | 核心公式 / 结论 | 是否采纳与边界 |
|---|---|---|---|
| **SpatialFlow-GRPO** (`2606.26872v2`) | Yankai Yang et al., 2026-06-26; **代码未发布**; arXiv license | 分区域算均值对数比 $\bar{\delta}_{i,t,r} = \frac{1}{\|M_{i,r}\|}\sum_{k\in M_{i,r}}\delta_{i,t,k}$，独立 ratio $s_{i,t,r}=\exp(\bar{\delta}_{i,t,r})$ 与面积幂次加权 $\tilde{w}_{i,r}\propto(\|M_{i,r}\|+\tau)^\beta$ ($\beta=0.7$)，叠加全局余弦渐进混合优势 $\hat{A}_{i,r}^{\text{mix}}$ | **采纳核心空间信用机制**：同时实现与原论文一致的 `spatialflow_paper` 选项及任务规定的独立 `region_id` 归一化 |
| **PE-OPSD** (`2609.36638`) | Mingfeng Lin et al., 2026-09; CC BY 4.0; `github.com/sleepy1231/PE-OPSD`（未克隆） | 同架构共享初值，Student 仅用原 prompt 采 Euler 轨迹，Teacher 用特权增强 prompt 在**同一 Student 状态** $x_{t_k}$ 下执行 stop-grad 蒸馏：$\mathbb{E}[\omega(t_k)\|v^S - \text{sg}[v^T]\|^2]$ | **采纳核心理论**：将 Teacher 的特权条件扩展为 `[source, pose, Y0] + correction_prompt`，覆盖离线与 on-policy 两种采样路径 |
| **DiffusionOPSD** (`2608.24646v2`, `b25bd090...`) | Wei Zhou et al., 2026-08/11; Apache-2.0 | 利用可微奖励 $\nabla_y R(D(y))$ 在低噪点 $y_0$ 构造正负靶点 $\bar{y}_\pm$ 做自蒸馏 | **区分三条路线**：原版强依赖可微奖励，无法直接对接黑盒 DeepSeek API；本任务采用路线 A（语义条件 Teacher 蒸馏）与路线 B（筛选后 Y1 SFT），路线 C 留作未来可微代理扩展 |
| **DiffusionNFT** (`2509.16117`, `cbb14f84...`) | Kaiwen Zheng et al., 2025-09; Apache-2.0 | 仅需终态 $x_0$ 与前向加噪，正负速度分支 $v_\theta^\pm = (1\mp\beta)v^{\text{old}} \pm \beta v_\theta$；省去 SDE 轨迹与 replay 校验 | **仅作调研对比与备选评估**：第一阶段主线采用 Spatial Flow-GRPO，待验证空间优势映射后再对比 DiffusionNFT 的显存与区域适配成本 |
| **Stepwise-Flow-GRPO** (`2603.28718v1`) | Yash Savani et al., 2026-03-30; CC BY 4.0; `stepwiseflowgrpo.com`（未找到源码） | 中间干净预测 $\hat{x}_0(t)$（1步 Tweedie 或 5 步 ODE）结合保方差 DDIM-SDE 算步间增量 $g_t = r_{t-1}-r_t$ | **P3 暂不默认开启**（`enable_temporal_credit: false`）：在线调用 DeepSeek 成本过高（$T\times$ 倍增），仅在空间 RL 稳定后针对稀疏步用本地轻量评价器研究 |
