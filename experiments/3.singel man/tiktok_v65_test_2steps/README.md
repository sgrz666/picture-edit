# tiktok_v65_test_2steps/ —— V6.5 面部适配器的 2 步推理/短步测试

实验目的
- 对 V6.5 面部适配器做极小步数（2 步级）推理测试，快速观察短步条件下面部注入与全局流的行为，作为长训练前的廉价探针。

里面有什么
- `checkpoints/`、`condition_cache/`：测试所用权重与条件缓存。
- `metrics.json`（19 KB）：记录 total/flow/face_id/outside 等指标，末步（step 200）total≈0.460、flow≈0.459、face_id=0、outside≈0.028。
- `previews/`：2 步/短步生成图。

关键结论
- 短步指标：末步 total≈0.460、flow≈0.459，face_id 已归零（同人重定向目标即源身份），outside 区域 ≈0.028。说明 2 步级测试前向链路正常，但面部注入尚未在全轨迹中收敛——与门禁族「单层注入破坏晚期全局流」的总体结论一致。无独立 PSNR 结论。

与其他实验的关系
- DeepGen 技术线面部适配器门禁族的短步探针（[../README.md](../README.md) 第 4.5 节），与 `tiktok_v65_face_overfit_00001`、`tiktok_v65_pure_inference` 同簇。见 [../../README.md](../../README.md)。
