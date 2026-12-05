# 5.workflow/ —— workflow 相关实验预留区（当前为空）

本目录是 `experiments/` 重组（2026-10-13）时预留给 **workflow 两阶段基座流水线**相关实验的占位分组，当前为空，没有任何 run 或资产。

项目的技术线 ③ 是 `workflow/` 两阶段基座流水线（无 adapter：Stage1 用 Qwen21 Body Adapter 确立姿态构图，Stage2 用 BFS/Face Retargeting 做局部高分辨率精修）。这条线本身的运行产物与测试集主要落在仓库根的 `workflow/`（含 `batch.sh`、`report.py`，二者依赖 `2.qwen-test/qwen-2.1-test/data/testset/pairs/` 的 7 对测试集），而非本目录。

## 里面有什么

- 当前为空目录。

## 与上下层的关系

- 上游/平行：`workflow/`（两阶段基座流水线本体与脚本）、`2.qwen-test/`（提供 workflow 测试集 7 对来源）。
- 本分组是为将来在 `experiments/` 下归置 workflow 相关对照实验预留的位置；若后续要把 workflow 的某次评测/消融作为可归档 run 管理，应放进这里，保持 `experiments/` 五个分组的职责边界清晰。

## 注意与坑

- 勿把 workflow 的运行产物误放进此空目录而偏离 `workflow/` 既有约定；当前 workflow 的测试与报告脚本路径（`workflow/batch.sh`、`workflow/report.py`）仍以 `2.qwen-test/qwen-2.1-test/data/testset/pairs/` 为准。
