# SSCD V2 上游源码核对

2026-12-15 按 Git HEAD 固定五个上游。逐个读取 README、许可证（如存在）、依赖文件与下列实现，以 Git blob ID 核对下载内容。只做实现对照，没有复制上游源码或模型，也没有在 qwen21 环境安装这些依赖。下文的本仓路径均相对于 [qwen21_semantic_rl](../../src/pose_control/qwen21_semantic_rl/)。

## ReflectionFlow

[5aaddacd0e7e799f617846bdffd0dc7828eabd72](https://github.com/Diffusion-CoT/ReflectionFlow/tree/5aaddacd0e7e799f617846bdffd0dc7828eabd72) 的文件树未发现独立 LICENSE。未据此推定代码、数据或 LoRA 有再分发授权。`requirements.txt` 依赖 Diffusers 和 Transformers，README 的不同阶段涉及不同 Transformers 版本。

- [ImageConditionWebDataset.__iter__](https://github.com/Diffusion-CoT/ReflectionFlow/blob/5aaddacd0e7e799f617846bdffd0dc7828eabd72/train_flux/train/data.py#L132-L198) 将正确图作为 image、失败图作为 condition，同时返回原始 prompt 和 description。[训练入口](https://github.com/Diffusion-CoT/ReflectionFlow/blob/5aaddacd0e7e799f617846bdffd0dc7828eabd72/train_flux/train/train.py#L45) 调用的 [step](https://github.com/Diffusion-CoT/ReflectionFlow/blob/5aaddacd0e7e799f617846bdffd0dc7828eabd72/train_flux/train/model.py#L164-L240) 监督 `MSE(pred, x1 - x0)`。
- [sample](https://github.com/Diffusion-CoT/ReflectionFlow/blob/5aaddacd0e7e799f617846bdffd0dc7828eabd72/tts/tts_reflectionflow.py#L94-L462) 组织反思及条件候选。本仓 `corrector.hand_pair`、`sft.prepare_sft_example` 与 `correction_group.CorrectionGroup` 复用该数据组织思路，Qwen 用有序 Source、Pose、Y0 和诊断文本，只做一轮。训练用已提交且通过门禁的 Y1。

## DiffusionOPD

[0c85bf0193a6da24bb1f72152b612d353a154999](https://github.com/ali-vilab/DiffusionOPD/tree/0c85bf0193a6da24bb1f72152b612d353a154999) 使用 [Apache-2.0](https://github.com/ali-vilab/DiffusionOPD/blob/0c85bf0193a6da24bb1f72152b612d353a154999/LICENSE)。setup.py 固定 Torch 2.6.0、Transformers 4.40.0、Diffusers 0.33.1。

- [compute_student_step / compute_teacher_step_mean](https://github.com/ali-vilab/DiffusionOPD/blob/0c85bf0193a6da24bb1f72152b612d353a154999/scripts/train_sd3_opd.py#L194-L302) 在同一条轨迹上计算均值。[main](https://github.com/ali-vilab/DiffusionOPD/blob/0c85bf0193a6da24bb1f72152b612d353a154999/scripts/train_sd3_opd.py#L1167-L1188) 用 `Δμ² / (2 std_dev_t²)`，确定性分支用 `0.5 Δμ²`。
- [sde_step_with_logprob](https://github.com/ali-vilab/DiffusionOPD/blob/0c85bf0193a6da24bb1f72152b612d353a154999/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py#L49-L65) 的实际噪声还乘 `sqrt(-dt)`。本仓沿用既有 Flow-SDE，在 `flow_sde.transition_moments` 共享采样与训练参数，用实际转移方差 `σ/(1-σ) × noise_level² × (-dt)`。在 `residual_distill.transition_tokens_loss` 先得到逐 token 距离，确定性 Euler 用下一状态 MSE，未照抄上游缩放。

## DiffusionOPSD

[b25bd090e4ffb14a962a2dd233e0d155b524404d](https://github.com/worldbench/DiffusionOPSD/tree/b25bd090e4ffb14a962a2dd233e0d155b524404d) 使用 [Apache-2.0](https://github.com/worldbench/DiffusionOPSD/blob/b25bd090e4ffb14a962a2dd233e0d155b524404d/LICENSE)。pyproject.toml 要求 Transformers 4.51 系列、Diffusers ≥ 0.36。

[train_opsd_zimage.main](https://github.com/worldbench/DiffusionOPSD/blob/b25bd090e4ffb14a962a2dd233e0d155b524404d/scripts/train_opsd_zimage.py#L932-L976) 组合 `v_pos=βvθ+(1-β)v_old` 和 `y_pos=zq-σq v_pos`，按正负分支加权。本仓 `trajectory_feedback` 绑定原始轨迹，`distill_v2.TeacherQuery` 使用独立冻结 Corrector 及初始 Student。遮罩内的文本差分目标是本仓实验假设，未引入上游正负分支。

## HandRefiner

[f07e196298bafe871064b2952587548e28ccd467](https://github.com/wenquanlu/HandRefiner/tree/f07e196298bafe871064b2952587548e28ccd467) 使用 [MIT](https://github.com/wenquanlu/HandRefiner/blob/f07e196298bafe871064b2952587548e28ccd467/LICENSE)。requirements.txt 固定 Torch 2.0.0、Transformers 4.27.4。

[handrefiner.py](https://github.com/wenquanlu/HandRefiner/blob/f07e196298bafe871064b2952587548e28ccd467/handrefiner.py#L165-L211) 调用 `get_depth` 得到深度和蒙版，按 0.5 二值化后用 `source × (1-M)` 构造可见输入。[training/train.py](https://github.com/wenquanlu/HandRefiner/blob/f07e196298bafe871064b2952587548e28ccd467/training/train.py) 是独立 ControlNet 训练路径。本仓只参考局部几何原则，`corrector.deform_hand` 用 SDPose 关节做有限范围形变，`SpatialWeights` 使用软掩码。没有加载 MeshGraphormer、深度网络或 SD 权重。

## DiffusionNFT

[cbb14f84b8312b620390dfcbe2fab69c1383b104](https://github.com/NVlabs/DiffusionNFT/tree/cbb14f84b8312b620390dfcbe2fab69c1383b104) 使用 [Apache-2.0](https://github.com/NVlabs/DiffusionNFT/blob/cbb14f84b8312b620390dfcbe2fab69c1383b104/LICENSE)。setup.py 固定 Torch 2.6.0、Transformers 4.40.0、Diffusers 0.33.1。

[train_nft_sd3.main](https://github.com/NVlabs/DiffusionNFT/blob/cbb14f84b8312b620390dfcbe2fab69c1383b104/scripts/train_nft_sd3.py#L928-L960) 的两支预测为 `v_old ± β(vθ-v_old)`，用 `[rL+ + (1-r)L-]/β` 加权再缩放。本仓 `correction_buffer.historical_records` 仅保留失败、退化和成功记录供离线分析，不做 NFT 优化，历史样本不会加入 on-policy 更新。
