# champ_deepgen_formal_v1/ —— CHAMP 独立样本手势重定向正式运行

## 实验目的
在 CHAMP 独立样本上执行手势重定向（胸前双手比心手势），验证 V6 适配器在域外动作数据上的可控生成能力，并产出正式训练报告。

## 里面有什么
- 条件与结果图：`01_INPUT_SOURCE_IMAGE.png`、`02_GROUND_TRUTH_TARGET_IMAGE.png`、`03_INPUT_CONTROL_{DEPTH,NORMAL,POSE,SEMANTIC}.png`（四类控制信号）、`04_MODEL_OUTPUT_STEP_000_UNTRAINED.png` 及 `05_MODEL_OUTPUT_STEP_{030,060,090,120}.png`、`06_EXPERIMENT_COMPARISON_GRID.png`。
- `adapter_step_120.pt`：约 521MB 的 120 步权重。
- 配置与记录：`config.json`、`diagnostics.json`、`environment.json`、`loss_history.json`、`summary.json`。
- `CHAMP单序列姿态控制实验报告_champ_deepgen_formal_v1.docx` 及 `report_assets/`：实验报告与素材。

## 关键结论
`summary.json`：`completed_steps=120`、`first_loss=0.1659`、`last_loss=0.0798`、`all_outputs_valid=true`；损失由 0.1659 持续下降至 0.0798，梯度范数稳定在 0.28~0.43，产出 `adapter_step_120.pt`。

## 与其他实验的关系
属于**技术线 1**"DeepGen 定量评测与消融族"，是 V6 适配器在 CHAMP 域外动作上的外推验证，与 iPER 系列训练互补。
