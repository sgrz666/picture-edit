# iper_v65_face_overfit_smoke/ —— V6.5 面部适配器在 iPER 024_6 的过拟合冒烟

实验目的
- 对 V6.5 面部适配器在 iPER 样本 024_6 上做 200 步冒烟过拟合，确认前向/反向与条件链路在 iPER 数据上可正常运行，为 `iper_v65_face_overfit_024_6` 长训练探路。

里面有什么
- `checkpoints/`、`condition_cache/`：冒烟步数下的权重与条件缓存。
- `metrics.json`（19 KB）：逐训练步 total/flow/face_id/face_perceptual/outside 指标。
- `previews/`：各步预览。

关键结论
- 末步（step 200）total≈0.4599、flow≈0.4594、face_id=0、outside≈0.028，与同簇 024_6 长训练初期形态一致，前向/反向链路在 iPER 上正常。本 run 为冒烟探针，无门禁裁决与最终定量结论。

与其他实验的关系
- DeepGen 技术线面部适配器过拟合族的冒烟版（[../README.md](../README.md) 第 4.5 节），是 `iper_v65_face_overfit_024_6` 的前置短步验证。见 [../../README.md](../../README.md)。
