# deepgen_no_control_ablation_v1/ —— 无控制消融对照（验证姿态控制因果性）

## 实验目的
验证姿态对齐确实由 SMPL-X 适配器注入产生，而非 DeepGen 基座先验或 Prompt 运气——即剥离控制信号后基座直出的质量上限。

## 里面有什么
- `01_INPUT_SOURCE_IMAGE.png`：源人物图。
- `02_GROUND_TRUTH_TARGET_IMAGE.png`：目标姿态真值图。
- `03_DEEPGEN_NO_CONTROL.png`：无控制（基座直出）结果。
- `04_ABLATION_COMPARISON_GRID.png`：四图消融对比网格。
- `config.json`：实验配置。
- `diagnostics.json`、`summary.json`：诊断与汇总。

## 关键结论
`summary.json` 显示 `all_outputs_valid=true`，最优结果标签为 `controlled_step_090`。总矩阵记录：无控制直出 PSNR 仅 **14.99 dB**、MAE 28.06，与受控实验（24.00 dB）形成约 9 dB 落差，强有力地证明了 SMPL-X 控制信号的因果性——姿态对齐并非基座或 Prompt 的偶然产物。

## 与其他实验的关系
属于**技术线 1**"DeepGen 定量评测与消融族"，是 `iper_v6_20k_eval_final` 受控/无控制对照的专门消融支撑。
