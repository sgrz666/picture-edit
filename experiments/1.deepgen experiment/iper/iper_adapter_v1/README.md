# iper_adapter_v1/ —— V6 适配器训练的最早冒烟版本

## 实验目的
V6（Unified SMPL-X Adapter）系列的首版训练冒烟，验证适配器在 iPER 配对数据上能否完成过拟合式姿态重定向，属于方案可行性初探。

## 里面有什么
- `adapter_step_100.pt`：约 1.03GB 的 100 步训练权重（早期冒烟快照）。
- `overfit_comparison_grid.png`：过拟合多样本对比网格。
- `overfit_edited_result.png`：单样本编辑结果可视化。

## 关键结论
仅为 100 步冒烟权重，未做系统定量评测；其作用是确认训练链路与渲染管线可跑通。系统性定量指标见总矩阵中 `iper_adapter_finetune_v1` 与 `iper_v6_native_20k_v1` 的后续运行。

## 与其他实验的关系
属于**技术线 1**的"DeepGen V6 单人长程训练族"初始阶段，是 `iper_adapter_finetune_v1`、`iper_v6_native_20k_v1` 的前身基线。
