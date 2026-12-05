# qwen21_tiktok_v3_smoke/ —— Qwen-Image-2.1 在 TikTok v3 的 Body/Face 双适配器冒烟

实验目的
- 在 TikTok v3 数据集上对 Qwen-Image-2.1 做 Body 与 Face 双适配器的并行冒烟训练，并预缓存离线条件/特征，验证双分支在 TikTok 上的可训练性与缓存链路。

里面有什么
- `body/`：身体适配器冒烟权重 `checkpoint_best.pt` 与 `checkpoint_last.pt`（各约 772 MB）、`run_manifest.json`、`train_metrics.jsonl`。
- `face/`：面部分支权重 `checkpoint_best_loss.pt`、`checkpoint_last.pt`、`checkpoint_step_000002.pt`（各约 216 MB）、`manifest.json`、`train_metrics.jsonl`。
- `face_features/`：10 个离线面部特征缓存（00001/00002/00006/00008/00009/00030/00031/00032/00126/00127 .pt）与 `precompute_stats.json`。
- `qwen21_cache/`：5 个 source 与 4 个 target 的离线潜变量条件缓存（.pt）。

关键结论
- Body 与 Face 双适配器在 TikTok v3 上均产出检查点，离线 face_features 与 qwen21_cache 条件链路正常。本 run 为冒烟，无最终四臂定量结论；24 个条件缓存为后续 TikTok 评测提供预计算资产。

与其他实验的关系
- Qwen-Image-2.1 迁移线身体+面部分支的早期冒烟（[../README.md](../README.md) 第 5.2 节），与 `qwen21_iper_body`（iPER 主实验）并行，为 TikTok 上双适配器训练探路。见 [../../README.md](../../README.md)。
