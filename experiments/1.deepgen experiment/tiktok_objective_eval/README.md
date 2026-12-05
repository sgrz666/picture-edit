# tiktok_objective_eval/ —— TikTok 00001 单步单样本时间步扫描与客观基线

实验目的
- 在 TikTok 样本 00001（源 0014 / 目标 0074）上做单步、单样本的时间步长扫描（t=0~1000），建立源→目标的客观保真基线，并观察 V6.5 面部 schedule 随去噪时间步的衰减行为。

里面有什么
- `objective_eval.json`：客观基线，记录 source_vs_target ROI PSNR 11.42 dB、全图 PSNR 12.48 dB；identity_sanity 中 source_vs_target 余弦 0.731，序列均值余弦 0.7826（p05 0.634、p95 0.943）。注意：该文件 `experiment` 字段误写为 `tiktok_v65_face_overfit_00001`，但其量化基线对应本 run。
- `timestep_sweep.json`：单步扫描（training_timestep=150），t=80~640 各点的 face_schedule_multiplier 从 0.96 衰减到 0.0006。
- `objective_roi_sheet.png`：ROI 指标可视化表。

关键结论
- 源→目标客观基线：ROI PSNR 11.42 dB、全图 PSNR 12.48 dB、序列余弦相似度 0.7826。时间步扫描显示 V6.5 face_schedule_multiplier 在高时间步（t≈640）趋于 0，印证「单层面部注入在去噪晚期退出、无法在全轨迹中持续约束背景/服装全局流」——与 `tiktok_overfit_sanity_full` 的 FAIL 根因一致。

与其他实验的关系
- 属于 DeepGen 技术线面部适配器门禁族的客观评测支撑（[../README.md](../README.md) 第 4.4 节）。见 [../../README.md](../../README.md)。
