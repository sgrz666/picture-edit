# iper_adapter_finetune_v1/ —— V6 共享条件特征库与 3000 步微调

## 实验目的
在 iPER 上做 V6 适配器 3000 步微调，并建立贯穿 V6 全系列的离线 SMPL-X 条件特征缓存库（共享底层依赖）。

## 里面有什么
- `condition_cache/`：**584 个 iPER 样本的 SMPL-X 几何特征张量**——这是当前 V6 系列训练与推理的共享底层依赖，不可删除。
- `adapter_step_3000.pt`：约 1.56GB 的 3000 步权重。
- 日志：`train.log`、`launcher.log`、`eval.log`。
- `eval_results/eval_metrics.json`：50 样本评估结果。
- `stage_evolution/`：分阶段演变产物。
- 可视化套件：`multi_stage_evolution_grid.png`、一组 `nature_*` 趋势图/仪表盘（png/pdf/svg/tiff）、`pipeline_architecture.*`（架构图与概览）。

## 关键结论
基于 `eval_metrics.json` 的 summary：50 样本平均 **PSNR 22.61 dB**、**SSIM 0.9608**、**MAE 8.48**、单图耗时 **3.98 s**（总矩阵另记 Step3000 验证集损失 0.1981）。

## 与其他实验的关系
属于**技术线 1**的"DeepGen V6 单人长程训练族"，同时承担 V6 条件缓存基座职责，被 `iper_v6_native_20k_v1` 等后续训练复用。
