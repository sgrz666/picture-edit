# iper_v64_detail_overfit_024_6/ —— V6.4 细节适配器在 iPER 样本 024_6 的过拟合

实验目的
- 用 iPER 样本 024_6 对 V6.4 细节（detail）分支适配器做 1500 步过拟合，检验细节分支能否提升面部/手部纹理保真，同时不破坏区域外背景。

里面有什么
- `checkpoints/`、`condition_cache/`：1500 步过拟合权重与条件缓存。
- `overfit_summary.json`（119 KB）：门禁与逐种子评估主文件（total_training_time 1478.7s，peak_vram 15.94 GiB）。
- `eval_metrics.csv`：4 个种子（42/2026/3407/10007）在 step 0/250/500/1000/1500 的 face/hands PSNR/SSIM/PCK 明细。
- `previews/`：各步诊断预览图。

关键结论
- `all_criteria_passed = false`。通过项：Detail residual RMS 有限（0.4979）；Face SSIM Δ+0.2830 / Face PSNR Δ+2.97 dB；Hands 平均 SSIM Δ+0.0721；Outside 区域 PSNR 仅 -0.54 dB（背景保持好）；峰值显存 <24 GiB。未通过项：最终 50 步总损失中位数仅降至初始的 57.94%（需 ≤30%）；Face flow MSE 仅降 55.92%、左/右手 flow MSE 降 50.71%/51.62%（需 ≥60%）；Hands PCK@0.1 仅 0.143（需 ≥0.70）。
- 含义：V6.4 细节分支显著改善面部与手部局部纹理，但整体收敛不足、手部关键点精度未达标，区域外背景保持完好。

与其他实验的关系
- DeepGen 技术线面部/细节适配器过拟合族（[../README.md](../README.md) 第 4.2 节）。与 `iper_v65_face_overfit_024_6`、`iper_v65_face_overfit_smoke` 形成 V6.4 detail 与 V6.5 face 的对照。见 [../../README.md](../../README.md)。
