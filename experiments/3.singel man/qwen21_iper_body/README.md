# qwen21_iper_body/ —— Qwen-Image-2.1 身体控制主实验族（里程碑：超越 DeepGen）

实验目的
- 将姿态控制迁移到更强大的单流 DiT 基座 Qwen-Image-2.1（7B），在 iPER 上训练身体适配器，并用 50 样本四臂（Four-Arm）评测与 DeepGen 做全面定量对比。

里面有什么
- `pilot_3k/`、`pilot_3k_acc4/`、`pilot_3k_acc4_resumed/`、`pilot_dev_eval_8/`：早期 3k 步探索与开发评测。
- `full_20k/`：20k 步全量微调，**核心权重 `checkpoint_best.pt` 与 `checkpoint_last.pt`**。
- `controlled_smoke/`、`native_smoke/`、`smoke/`、`smoke_parity/`：各类冒烟与一致性校验。
- `deepgen_eval_50`（含 `_s40`）、`eval_50`（含 `_s30`）、`four_arm_eval_50`（含 `_s30`/`_s40`）：四臂评测结果；`four_arm_eval_50_s40/summary.json` 为 50 样本最终对照主文件。

关键结论（来自 `four_arm_eval_50_s40/summary.json`，50 样本均值）
- qwen21_on（Qwen 受控）：PSNR **25.86 dB**、SSIM 0.897、MAE 4.93、PCK@0.02 **0.980**、PCK@0.05 0.992、human_mae 17.57、峰值显存 32.76 GiB。
- deepgen_on（DeepGen 受控）：PSNR 24.53 dB、PCK@0.02 0.955、human_mae 20.03、峰值显存 14.53 GiB。
- 姿态控制力碾压：qwen21_on 比 deepgen_on PSNR 高 +1.33 dB、PCK@0.02 高 +2.5 个百分点。
- 核心矛盾（当前主攻方向）：qwen21_off 的 Face ID 余弦高达 0.819，开启 Body Adapter 后骤降至 **0.351**（仍高于 deepgen_on 的 0.292），证实全身姿态形变的几何变换在潜空间对抗了面部特征的无损保留。

与其他实验的关系
- Qwen-Image-2.1 单流 DiT 身体控制族（[../README.md](../README.md) 第 5.1 节），是项目里程碑。其 `full_20k/checkpoint_best.pt` 被 `qwen21_hi4d_dual` 继承为双人交互训练的初始化权重。见 [../../README.md](../../README.md)。
