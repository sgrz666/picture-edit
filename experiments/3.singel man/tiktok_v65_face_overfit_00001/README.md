# tiktok_v65_face_overfit_00001/ —— V6.5 面部适配器在 TikTok 00001 的过拟合训练

实验目的
- 在 TikTok 样本 00001（源 0014 / 目标 0074，512 分辨率）上训练 V6.5 面部适配器，验证固定条件（t=150）下面部特征能否被过拟合记忆，并观察 28 步自由生成时的身份保持。

里面有什么
- `checkpoints/`：过拟合权重（metrics 引用 `checkpoint_step_000200.pt`）。
- `condition_cache/`：该样本的离线 SMPL-X 条件缓存。
- `metrics.json`（62 KB）：step 0→200 的复现/外推指标快照，含 `identity_sanity`、`references` 与 `generative` 三段。
- `previews/`：各步可视化。

关键结论
- 固定条件复现阶段：repro face similarity 由 0.976（step0）升至 0.994（step200），ext ROI PSNR 由 36.04 升至 38.79，说明条件内面部可记忆。但 `generative` 段（28 步纯噪声采样，非重建关系）显示生成图 face similarity 仅 ≈0.43、ext ROI PSNR≈12.3，确认自由生成阶段不能保身份——与门禁 FAIL 结论吻合。resolution 512，source/target box 已记录。

与其他实验的关系
- DeepGen 技术线面部适配器过拟合族（[../README.md](../README.md) 第 4.5 节）。与 `tiktok_overfit_sanity_full` 互为印证，并为 `tiktok_v65_pure_inference`、`tiktok_v65_test_2steps` 提供训练产物。见 [../../README.md](../../README.md)。
