# qwen21_dual_v8/ —— dual v8 双人适配器设计验证

实验目的
- 验证 dual v8 设计方案（对应 `research/qwen21_dual_upgrade_20261011` 设计文档）：在 Hi4D pair14 上对比 native 与 dual_v8 双人体检测、姿态精度、身份保持与接触控制，打磨门禁。

里面有什么
- `pilot_pair14_v8_300_v1/`：**dual v8 权重 `checkpoint_best.pt`（约 568 MB）**、`real_model_gates.json`、`training_complete.json`、`train.log`、`train_metrics.jsonl`、`implementation_snapshot_v1/v2`（json+zip）。
- `eval_pair14_v8_300_v1/`：大规模对照产出——dual_v8_* 与 native_* 的 short/detailed 两提示词、seed 42/43/44 共 6 组生成图与 json、`comparison_board.png`、`controls_board.png`、control_actor0/1 几何与接触图、`eval.log`、`run.json`、`probes.json` 及多种 probe 图。
- `eval_pair14_v8_300_rescore_v2/` + `.log`：重打分版评测。
- `gates_pair14_v1..v4/`：四版门禁验证（含 `run_manifest.json`、`native_cache/`）。
- `mesh_worker_smoke_v1/`、`cache_precision_probe_v1.json`：网格 worker 与缓存精度探针。

关键结论
- `eval_pair14_v8_300_rescore_v2/eval.log`：native_short/detailed 的 two_person_detection_rate 均为 1.0、appearance swap_rate 0.0；dual_v8 在部分 seed（43/44）仅重构出 1 人（assigned [-1,0]），face_identity swap_rate 达 0.333。即 dual v8 的双人检测与面部防互换仍不稳定，门禁待打磨。body PCK@0.02（native）约 0.22，contact_distance_over_height 均值 0.0127。

与其他实验的关系
- Qwen-Image-2.1 双人交互族的设计验证环节（[../README.md](../README.md) 第 6.1 节延伸），承接 `qwen21_hi4d_dual` 的训练权重，为下一版 dual 适配器迭代提供门禁证据。见 [../../README.md](../../README.md)。
