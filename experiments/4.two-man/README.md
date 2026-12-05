# 4.two-man —— 双人交互与物理接触组（Qwen 迁移线）

本组收纳 Qwen-Image-2.1 迁移线上的**双人**姿态控制与物理接触实验：从 Hi4D 拥抱过拟合归档、双人适配器设计验证（dual v8），到正式的双人复杂交互训练（hi4d_dual），以及最新的"双人提示词对照"Pilot。它把单人里程碑 `qwen21_iper_body` 的能力推向"双人空间重叠 + 物理接触 + 身份防互换"的更难场景。目录名原带尾随空格，2026-12-05 改为 `4.two-man` 以便 Windows 检出。

## 里面有什么

- `qwen21_hi4d_dual/` —— Hi4D 双人复杂交互与物理接触姿态控制（拥抱/推拉/太极）。初始化继承自 `qwen21_iper_body/full_20k/checkpoint_best.pt`，混入 iPER 单人样本做回放防遗忘；`single_hug_overfit/checkpoint_best.pt`（约 1.45 GB）为核心权重。评测：双人检测 2.0、Identity Swap = 0.0、Body 身份保持 A 0.850/B 0.857。
- `qwen21_dual_v8/` —— dual v8 双人适配器设计验证（对应 `research/qwen21_dual_upgrade_20261011`）：在 Hi4D pair14 对比 native 与 dual_v8 的双人检测/姿态/身份保持/接触控制。`eval_pair14_v8_300_rescore_v2` 显示 dual v8 在部分 seed 仅重构出 1 人、face swap_rate 达 0.333，门禁待打磨。
- `qwen21_dual_prompt_pilot/` —— 双人提示词（short vs structured）对照 Pilot：训练同一双人适配器，但对比"简短提示词"与"结构化逐人姿势描述提示词"对双人控制/防互换的影响。运行实体在 `20261013_v1/`（含 `short/`、`structured/` 两个 300 步分支）；研究侧证据在 `research/qwen21_dual_prompt_pilot_20261013/`（见其 README）。
- `hi4d_overfit_archive/` —— Hi4D 拥抱姿态早期过拟合训练归档：`hug_120steps/`（末步 loss 0.0584）与 `hug_1000steps/`（末步 loss 0.0337），为后续双人接触控制提供过拟合记忆基线。

## 与上下层的关系

- 上游：单人里程碑 `experiments/3.singel man/qwen21_iper_body/full_20k/checkpoint_best.pt`（warm start）、Hi4D 数据集、`research/qwen21_dual_upgrade_20261011`（dual v8 设计）、`research/qwen21_dual_prompt_pilot_20261013/`（提示词 Pilot 的研究侧证据与数据）。
- 平行：`experiments/2.qwen-test/qwen-2.1-test/`（最早双人原型，提供 `data/testset/pairs/` 等数据基础）、`workflow-multiple/`（现有 Dual Adapter 与双人工作流）。
- 下游：本组结论是双人方向的能力顶点；`qwen21_dual_prompt_pilot` 的提示词结论预期回馈到 `qwen21_hi4d_dual` 的训练提示词设计。

## 注意与坑

- 目录名 2026-12-05 由 `4.two man `（尾随空格）改为 `4.two-man`；旧路径在服务器上已不存在，仓库内脚本与测试的引用已同步更新。
- `qwen21_dual_prompt_pilot` 顶层**没有** README/summary，实际运行在子目录 `20261013_v1/`；研究侧证据（数据集、完整性审计、评估日志）在 `research/qwen21_dual_prompt_pilot_20261013/`，不在 experiments 树内。
- `qwen21_dual_v8` 的双人检测/防互换仍不稳定（部分 seed 重构单人、face swap 0.333），引用其结论时标注为"设计验证/门禁待打磨"，勿当作已收敛能力。
