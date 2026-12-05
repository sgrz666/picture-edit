# runs/ —— 双人线运行产物目录

`workflow-multiple/runs/` 存放双人姿态编辑流水线（`bash ../batch_dual.sh` / `finalize_dual.sh`）每次运行的产物，与单人线 [`../../workflow/runs/`](../../workflow/runs/README.md) 同构：每个子目录是一次运行，内部按 `inputs/`、`geometry/`（`skeleton_1/2.png`、`dual_keypoints.npz`、`dual_geometry.json`）、`prompt/`、`generation/`、`evaluation/`（`eval_dual.json`）分阶段，根 `run.json` 记状态、逐阶段证据与实测校验结论。目录结构与输出字段的完整说明以 [`../README.md`](../README.md) 的「输出」一节为准，本文件不复制。

## 里面有什么（命名约定）

当前为一次全量批处理的运行集合，目录名编码了四个变量：

```
<交互类型>_<pair>_<cN|rN>[_<变体>].<framing 或模式>
```

- **交互类型 + pair**：`hug_pair00_084_c4_r000`、`taichi_pair00_048_c4_r129`、`yoga_pair00_052_c4_r261` 等（c=候选序号、r=随机种子）。
- **变体后缀**：`.skeleton_only`（只给骨架，不给 B 原图）、`.with_b`（给 B 原图作对照）、`.source_fit` / `.b_canvas`（按源/按 B 画布）、`.fit`（拟合臂复跑）、`_b_canvas` 等。
- **cross 组**：`cross_*_from_pair00/02` 是跨对迁移实验（动作来自另一对），输入在 `../pairs_cross/`（跨对输入目录，按对分子目录）。
- 实跑清单、逐对指标与状态以 `python3 ../report.py`（或 `fit_dual_report.py`）输出为准；横向比较不要依赖 `latest_run.json`（它只反映最后一次执行）。

## 与上下层的关系

- 上游：`../batch_dual.sh` / `../finalize_dual.sh` 依据 `../config.json` 与 `../pairs/`（及 `../pairs_cross/`）生成；评测读 `geometry/dual_keypoints.npz`。
- 下游消费：`../evaluate_dual.py`（转调共享层 `../../src/pose_edit/` 的检测器）、`../compare_dual.py` / `../comparisons/`（成对读数）、`../fit_dual_report.py`（拟合臂）。
- 指纹与缓存判定和单人线一致：`identity`（设置/代码/模型/输入哈希）进指纹，绝对路径只进 `runtime`，改目录名不失效；改代码会报 `workflow code changed`（共享层 `src/pose_edit/` 属 `SHARED_CODE`，改动影响两边全部阶段缓存）。

## 注意与坑

- 同一对图有多个变体 run，**比较时必须固定 framing/模式/画布三个变量**，只看目录名会漏掉差异（各 run 的 `run.json` 有完整记录）。
- `hug_skeleton_only`、`*_source_fit` 等是消融/复跑组，不是新数据；批量清理前先跑 report 确认没有唯一产物。
- 早期 run 的记录格式可能与现行不同，`report.py` 会按 schema 标注，解读时以各 run 的 `run.json` 为准。
