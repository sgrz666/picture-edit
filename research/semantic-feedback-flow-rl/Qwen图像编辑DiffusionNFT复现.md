# Qwen-Image-2.1 编辑专家的 DiffusionNFT 怎么复现

2026-12-26。先核对官方训练配方，再用 NVlabs 公开实现补齐损失函数。本文区分论文披露、社区适配和本项目的实验选择。

**最值得先补的是整图对照和可靠的编辑奖励。** 旧实验每次更新只看一个动作条件。按各自计划做 10 次更新，Qwen 一个专家见到的候选有 38,400 张，旧实验单臂计划只见到 80 张。两者相差 480 倍，不能由这轮短训判断算法上限。

## 1. 哪些已经开源

| 来源 | 能确认的事实 | 复现时的边界 |
|---|---|---|
| [Qwen 技术报告 §4.2、§5.2](https://arxiv.org/html/2612.18943v1#S4.SS2) | 共享 RGB 基座用 DiffusionNFT 分别训练通用文生图、人像、文字和编辑四个专家。Edit-General 优化指令遵循与视觉一致性 | 未披露完整奖励模型、奖励合成公式、训练提示集、NFT 超参以及是否使用脸手掩码。没有证据表明官方使用了本项目的 Spatial NFT |
| [QwenLM 官方仓库](https://github.com/QwenLM/Qwen-Image-2.1) 和 [公开模型](https://huggingface.co/Qwen/Qwen-Image-2.1) | 提供成品模型、推理和提示词改写相关资源 | 检索时未找到可复现 Edit-General 原训练的完整代码和独立 RGB 专家权重 |
| [NVlabs 原算法](https://github.com/NVlabs/DiffusionNFT/blob/cbb14f84b8312b620390dfcbe2fab69c1383b104/scripts/train_nft_sd3.py#L858-L977) | 旧策略采样、终态重新加噪、双分支重建、分支自适应分母及参考速度约束 | 该文件针对 SD3。本文只对齐数学目标和若干公开默认值 |
| [verl-omni 已合并的 PR #901](https://github.com/verl-project/verl-omni/pull/901) 和 [可运行的 Qwen 2.1 示例](https://github.com/verl-project/verl-omni/tree/444bcabbf84b5f963e6b58bc0d39a843908fce77/examples/diffusionnft_trainer/qwen_image_21) | 支持 DiT LoRA、1–4 张有序参考图，含图像编辑脚本。公开编辑实验用 8×8、PickScore、200 次更新，训练采样 10 步，验证 40 步 | 社区实验与 Qwen 的原始编辑专家配方不同。参考其目标 token 截取和多图顺序。本项目保持原像素、40 步及现有环境，不直接安装示例环境 |

Qwen 还训练了一条 RGBA 分支。最终学生从这条分支初始化，在自己的 ODE 轨迹上拟合专家速度。论文给出的蒸馏预算为 90 次更新、每次 160 条提示、每条一张、40 步。编辑、通用、文字、人像、透明锚点的采样比为 11∶3∶3∶2∶1。公开成品已合并专家能力，在其上增训双人 LoRA 只能近似研究编辑 RL。本轮没有重做 RGB 预训练、透明分支或专家蒸馏。

## 2. 如何从八张候选的空间奖励过渡到整图训练

| 变量 | Qwen 报告中的单个专家 | 历史五组的 NFT 臂 | 新增整图参考实现 |
|---|---|---|---|
| 优化器、学习率 | Adam，1e-5 | AdamW，1e-5，权重衰减 0 | Adam，1e-5 |
| 每次更新 | 80 条提示 × 48 张 | 1 对 × 8 张 | 默认 80×48，允许明确缩小对照 |
| 更新数 | 10 | B/C/D/E 实际 8/5/6/6 | 默认上限 10 |
| 采样 | 40 步，RL 求解器未详述 | 40 步，含一处 SDE | 40 步 Euler ODE，保留候选终态 |
| 优势 | 未公布 | 同人同部位分属性归一化，裁剪到 ±1 | 每个编辑条件减均值，全批标准差加 1e-4，裁剪到 ±5 |
| 每张图反传位置 | 未公布 | 随机 1 个内部位置 | 默认从 40 个位置无放回抽 39 个，含首位置的可能性，允许指定 1–40 个 |
| 约束 | 未公布 | B/C/D 约束激活区域以外，E 关闭 | 在整个有效目标画布比较当前预测与初始化 LoRA 的速度，系数 1e-4 |

39 来自 [NVlabs 基础配置](https://github.com/NVlabs/DiffusionNFT/blob/cbb14f84b8312b620390dfcbe2fab69c1383b104/config/base.py) 的 `int(0.99 × 40)`。归一化参照 [PerPromptStatTracker](https://github.com/NVlabs/DiffusionNFT/blob/cbb14f84b8312b620390dfcbe2fab69c1383b104/flow_grpo/stat_tracking.py)。β=1、参考系数和旧策略更新参考 [NVlabs 的 SD3 配置](https://github.com/NVlabs/DiffusionNFT/blob/cbb14f84b8312b620390dfcbe2fab69c1383b104/config/nft.py)。这些都是可检验的复现假设。

**每条提示词要连同参考图一起分组。** 两对双人素材即使用同一句动作模板，身份和场景也不同。这里按完整条件摘要区分两组。整批收齐后，令第 i 组第 j 张图的分数为 R，组内减均值，全批用总体标准差归一化。零优势样本仍保留正负分支各半的约束。整批没有任何组内差异时停止。

对生成终态 x₀，按调度器的 t 重新采样噪声 ε，计算下式。权重和参考速度均停止梯度。只有当前速度参与优化。

```text
Aᵢⱼ = (Rᵢⱼ − meanⱼ Rᵢⱼ) / (stdᵢⱼ Rᵢⱼ + 1e−4)
r   = (1 + clip(Aᵢⱼ / C, −1, 1)) / 2
xₜ  = (1 − t) x₀ + t ε
v±  = v_old ± β (v_current − v_old)
e±  = xₜ − t v± − x₀
L±  = mean_valid(e±²) / stopgrad(max(mean_valid(|e±|), 1e−5))
L   = mean[ (C/β) (r L+ + (1−r) L−) + λ mean_valid((v_current − v_ref)²) ]
```

源图和骨架仅作条件。参考图 token 不加噪、不进入损失。有效面积按 16 像素 VAE 网格计算，边缘 token 按原图覆盖率计入分子和分母。外层对提示、候选、时间位置等权平均。一次更新通过后，旧策略的旧值系数为 `min(0.5, 0.001 × 已通过更新序号)`，参考策略固定。

## 3. 怎么验证和调用

在仓库根目录运行以下命令。默认只用 CPU，不加载 Qwen 权重，不请求线上评分。

```powershell
python scripts/audit/audit_qwen21_edit_nft.py
python -m pytest -q tests/test_semantic_rl_edit_nft.py tests/test_face_hand_phase1.py tests/test_face_hand_orchestrator.py
```

数值检查用 10 批合成数据，每批 80×48 个终态，每个终态 39 个时间位置、4 个标量 token。共 1,497,600 个样本与时间位置组合。固定 seed 20261225，整批与逐提示累积的最大损失绝对差为 1.33×10⁻¹⁵，最大梯度绝对差为 1.12×10⁻⁸。该检查没有运行真实去噪。另有小模型测试通过仓库的条件拼接、采样、反向传播与 Adam 回滚路径。

在 sg 的 qwen21 环境中，以下三项 CUDA 测试全部通过。首项用随机初始化的单层 QwenImage21Transformer2DModel、PEFT Rank 2 和真实 Euler 调度器。给定两张参考图对应的合成条件，采样 3 个终态，每个去噪 40 步，再分别选 2 个时间位置反传，共执行 1 次 Adam 更新，LoRA 摘要发生变化。其余两项检查真实 Diffusers 的 token 排列和 CUDA 随机数恢复。环境提示 NVML 初始化失败，PyTorch CUDA 可以执行这三项测试。尚未验证完整 7B 权重、真实图片、奖励质量和大批量吞吐。

```bash
SEMANTIC_RL_TEST_DEVICE=cuda PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python -m pytest -q \
  tests/test_semantic_rl_edit_nft.py::test_real_qwen_edit_nft_cuda \
  tests/test_semantic_rl_token_layout.py::test_real_diffusers_pack_latents_row_major \
  tests/test_semantic_rl_checkpoint.py::test_training_resume_restores_all_cuda_rng_streams
```

[训练接口](../../src/pose_control/qwen21_semantic_rl/edit_nft.py) 独立于旧五组，按调用者提供的条件和评分器执行。以下是集成示例，需先准备已校验的模型、评分器和阈值。

```python
from src.pose_control.qwen21_semantic_rl.edit_nft import EditNFT, EditRecipe

# 试验预算，每次 8 条不同编辑条件，各 8 张，每张抽 4 个加噪位置。
recipe = EditRecipe(prompts=8, candidates=8, times=4)
trainer = EditNFT(pipe, recipe, base_sha256=verified_base_sha,
                  reward_protocol=locked_reward_signature,
                  velocity_limits=calibrated_limits_by_index)
receipt = trainer.step(condition_canvas_pairs, score_by_seed, seed=20261225)
```

- `pipe` 来自项目的 `runtime.load_pipeline`，冻结基座，仅 DiT LoRA 可训练。先核验父权重及基座清单，保持 `transformer.eval()`，反向传播仍启用。一次运行始终复用同一个 trainer。
- `condition_canvas_pairs` 逐个提供已绑定的 `(Condition, CanvasSpec)`。按原图补至 32 的倍数。传入生成器可避免同时保留多组 GPU 条件。训练批需要不同条件，不能在组内拼入旧候选。
- `score_by_seed(condition, canvas, rows)` 接收同条件下生成的所有候选。按需用 `sampler.decode_latent` 解码，再用 `canvas.unpad` 取有效画面。返回每个候选 seed 到有限实数的映射，越高越好。缺失或评分异常整批停止。项目内脸手奖励仍须遵守[评分协议](../../docs/PAIR_DATA_AND_RL_SPEC.md)。原始标量奖励模型与融合公式未公开，因此接口不内置代用品。
- `calibrated_limits_by_index` 按 0 至 39 给出 40 个速度偏移 MSE 上限。用新协议的训练侧样本独立校准。历史 NFT 表只覆盖 1 至 39，不能直接套用。每张图用预选的首个随机时间位置比较更新前后预测，任一超限即回滚参数、Adam 状态和旧策略。保存回执中的签名、策略摘要、候选分数和检查记录。此接口只负责内存更新，持久化、预算账本、留出门禁和发布仍由实验入口负责。

## 4. 下一轮优先做什么

**先验证奖励能否分辨整图失败。** 旧实验餐桌样本 `author5_pair_469_653cfa4c` 的 A 组 U05 多出一张脸，手势却从 0.4933 升到 0.5825。20 对平均手势变化为 +0.0011，仅作敏感性检查去掉该例后变为 −0.0035。保留全量主结果。用这个已知失败例回归检查，另选未见过的样本评估误判。将整图严重错误、正常遮挡、双人身份串换和手指粘连分开盲标。先离线验证高分错误样本的比例，再决定是否让整图判断干预训练。

12 月 25 日的[六组畸形检测对照](../../experiments/双人手脸畸形检测与身份保持离线对照-20261225/README.md)给出了可以优先复核的方案。HADM-L 初筛局部后，MagicAssessor 复核同一部位，8 选 1 回放中首选干净的任务从 6/8 增至 7/8。这个差异只有一组。[独立留出审计](../../experiments/双人手脸畸形检测与身份保持离线对照-20261225/output/stage3_holdout_evaluation.json)只找到 6 组未见任务，实测 4 组 32 张，样本量未达要求。先把这套组合用于离线复核，另用 DiffDoctor 提示整图可疑位置。两者都不直接计入在线奖励。

**再用同一奖励拆开算法和区域分配的影响。** 首轮可用 8 条条件 × 8 张 × 10 次更新，每臂最多 640 张有效候选，另记失败重试。每张仍去噪 40 步。先固定父权重、条件顺序、seed、算力与评分版本。下表是拟做的对照。需要为现有空间训练入口另加多条件累积和可选 ODE 采样，保留历史配置。

| 对照 | 保持什么相同 | 回答什么问题 |
|---|---|---|
| 整图 NFT 与空间 NFT | ODE 采样、加噪位置、参考约束、优化器和原始评分 | 对同一批分项，改用区域分配能否减少坏手和身份漂移 |
| 空间 NFT 与空间 GRPO | 共享首轮，后续各自采样。两臂都用相同 SDE 位置和局部奖励，NFT 只用终态 | 更换策略更新方法后，改善能否在多条件下重复 |
| 1、4、39 个反传位置 | 同一冻结候选，先离线比较梯度方向、显存与耗时 | 增加时间位置是否值得。固定候选只作梯度分析，不写回在线训练 |

历史 A–E 在首轮后采用不同采样种子，B 还跳过了三组。新实验中应把按条件配对的比较和真实累计开销同时列出。若先比较每步 1×8 与 8×8，候选总数也会改变。要分清条件多样性和总预算，可另做等候选数的 4×16 与 8×8 对照。

**最后看独立结果。** 固定 20 对近景验证、4 对历史回归和 40 步 ODE。以身份、手势、姿态、背景和双人完整性检查退化。另看逐手盲评、最差人物身份以及整图严重异常率。每项列出适用数和缺失数，按来源分组估计不确定性。独立 20 对 test 只在选定方案后评一次。没有可重复的收益前，先不扩到 80×48，也不进入多专家蒸馏。
