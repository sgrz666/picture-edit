# hi4d_overfit_archive/ —— Hi4D 拥抱姿态早期过拟合训练归档

## 实验目的
在 Hi4D 数据集上做拥抱（hug）姿态的过拟合训练归档，探索双人物理接触场景下 V6/双人适配器的记忆拟合能力与损失收敛动态。

## 里面有什么
- `hug_120steps/`：120 步过拟合运行。含 `model_step_0000.png`~`model_step_0120.png`（每 30 步一帧）、`condition_cache/`、`comparison_grid.png`、`summary.json`、`experiment_config.json`、`03_LANGUAGE_EDIT_PROMPT.txt`，以及源/目标图与 depth/normal/pose/mask 四类条件图。
- `hug_1000steps/`：1000 步过拟合运行。含 `model_step_0000.png`~`model_step_1000.png`（每 100 步一帧）、`condition_cache/`、`comparison_grid.png`、`summary.json`、`experiment_config.json` 等同类产物。

## 关键结论
- `hug_120steps/summary.json`：`completed_steps=120`，末步 loss 0.0584，梯度范数 0.21~0.53。
- `hug_1000steps/summary.json`：`completed_steps=1000`，末步 loss 0.0337（loss 持续收敛，step800 出现 0.837 尖峰后回落）。
- 总矩阵记录拥抱过拟合 **PSNR 达 29.85 dB（+17.5 dB）**；该 PSNR 数值来自总矩阵，summary 中仅直接记录 loss/梯度诊断，未含 PSNR 字段。

## 与其他实验的关系
属于**技术线 6（Qwen 2.1 双人交互族）**的早期探索归档（总矩阵第 6 族），为后续 `qwen21_hi4d_dual` 的双人接触控制提供过拟合记忆基线。
