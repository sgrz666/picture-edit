# Semantic Feedback-guided Flow RL 实验

验证 Qwen-Image-2.1 能否利用区域语义评价和 Teacher 的修正图改善手、脸及双人交互，同时维持姿态、身份、服饰和背景。第一轮使用冻结基座和独立初始化的 DiT LoRA。

- [运行说明](../../src/pose_control/qwen21_semantic_rl/README.md) 给出入口、参数和测试命令。
- [实机记录](report/smoke_report.md) 记录每段的配置、结果和服务器产物位置。模型、图片、轨迹放在服务器 `/data/shangguanrz/pic-edit-experiments/RL/semantic-feedback-flow-rl/`（2026-12-12 从原 `semantic-feedback-flow-rl/` 归入 `RL/` 族）。
- [Judge 校准](report/judge_stage1.md) 汇总 144 张姿态候选和 6 张双人交互候选。运行输出 `output/judge_stage1/blind/` 提供图片与评分表。
- [留出评测](output/heldout_eval_joint/eval.md) 与 [无反馈基线](output/heldout_eval_e0/eval.md) 为 2 个锁定条件、seed 7345、20 步的实机结果；[评审页](report/review/index.html) 汇总各阶段对照图。
- [研究与实施方案](../../research/semantic-feedback-flow-rl/README.md) 包含论文公式、代码映射、阶段门禁和对照组。
- [SSCD V2 训练与独立评估](report/sscd_v2.md) 记录 4 步 Hand Corrector、留出条件与速度场干预。用 `scripts/sscd_reload_check.py` 检查重载样本，用 `scripts/sscd_study.py` 共用同一批初始图做 E2/E3 配对评估。上游代码与版本见[源码映射](../../research/correction-distillation-v2/upstream_mapping.md)。

6 步 512×512 ODE 与官方 Pipeline 的最终 latent 相对误差为 0，G=8 组的首次 SDE 逐 token 比率偏差最大值为 0。该结果验证了采样与重放，是区域策略更新的前置检查。

stage5 联合训练留出评测（2 组平均）Student 相对基线：Body17 OKS 0.9589 vs 0.9699（−0.0110）、glintr100 余弦 0.8120 vs 0.8162（−0.0042）、Source A 背景 0.7654 vs 0.7754（−0.0100）。无反馈基线 Student 的 Body17 OKS 为 0.9596。**联合训练在这三个指标上暂未超过基线**，背景支持仅 2 组可测，手部合理性仅 1 组可测，结论受样本量限制。E11 Native Adapter 协同评测待实机验证。
