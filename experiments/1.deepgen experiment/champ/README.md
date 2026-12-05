# champ/ —— CHAMP 域外动作上的手势重定向验证（技术线 1）

本子分组是 `1.deepgen experiment/` 下针对 CHAMP 数据集的两个实验，目的不在长程训练，而是验证 V6 适配器在"域外动作数据"（CHAMP 独立样本、胸前双手比心手势）上的可控生成能力，并为姿态控制因果性提供专门的消融支撑。两个 run 的 `summary.json` 均已记录结构化结论。

## 里面有什么

- `champ_deepgen_formal_v1/` —— CHAMP 手势重定向正式运行。胸前双手比心手势 120 步训练，`adapter_step_120.pt`（约 521 MB）；四类控制信号图（DEPTH/NORMAL/POSE/SEMANTIC）+ 各步输出与对比网格；`summary.json` 记录 `completed_steps=120`、`first_loss=0.1659→last_loss=0.0798`。附带 `CHAMP单序列姿态控制实验报告_*.docx` 与 `report_assets/`。
- `deepgen_no_control_ablation_v1/` —— 无控制消融对照。剥离 SMPL-X 控制信号，让 DeepGen 基座直出，证明姿态对齐来自适配器注入而非基座先验或 Prompt。产出四图消融网格；`summary.json` 显示无控制直出 PSNR 仅 14.99 dB，与受控实验（24.00 dB）约 9 dB 落差。

## 与上下层的关系

- 上游：`src/pose_control/deepgen_*`（V6 适配器）与 CHAMP 数据集。
- 同属技术线 1 的"定量评测与消融"范畴：`deepgen_no_control_ablation_v1` 是 `iper_v6_20k_eval_final` 受控/无控制对照的专门消融；`champ_deepgen_formal_v1` 与 `iper/` 系列训练互补，提供域外动作外推证据。
- 下游：本子分组的消融结论被顶层总报告与 `2.qwen-test/16-test/` 引用。

## 注意与坑

- 两个 run 均为"验证/消融"性质，非长程训练基准；量化指标直接看各自 `summary.json`，不要与 `iper/iper_v6_native_20k_v1` 的长程曲线混比。
- CHAMP 为域外数据，结论代表的是适配器外推能力上限，不代表 iPER 训练集上的实测保真度。
