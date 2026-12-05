# iper_v65_face_overfit_024_6/ —— V6.5 面部适配器在 iPER 样本 024_6 的过拟合

实验目的
- 用 iPER 样本 024_6 对 V6.5 面部适配器做 1500 步过拟合，观察面部分支在 iPER 上的训练动态与收敛形态。

里面有什么
- `checkpoints/`：过拟合权重，留存 step 250~1500 共 6 个阶段检查点。
- `condition_cache/`：该样本的离线 SMPL-X 条件缓存。
- `metrics.json`（320 KB）：逐训练步的 total/flow/face_id/face_perceptual/outside 指标。
- `train.log`：训练日志，末步（step 1500）total=0.3495、flow=0.3478、outside=0.0840。
- `previews/`：各步预览。

关键结论
- 训练末步（step 1500）total≈0.3495、flow≈0.3478、outside≈0.0840；face_id 与 face_perceptual 在后期归零（同人重定向目标即源身份，面部损失自然消失）。与 [../README.md](../README.md) 第 4.2 节记录一致（step1 total 0.4569 → step1500 0.3495）。收敛曲线平滑，但面部分支本身未提供额外正向信号，进一步说明单层面部注入收益有限。

与其他实验的关系
- DeepGen 技术线面部适配器过拟合族（[../README.md](../README.md) 第 4.2 节），与 `iper_v64_detail_overfit_024_6`（V6.4 detail）及 `iper_v65_face_overfit_smoke` 并列。见 [../../README.md](../../README.md)。
