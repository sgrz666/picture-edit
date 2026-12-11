# Semantic Feedback-guided Flow RL 实验

验证 Qwen-Image-2.1 能否利用区域语义评价和 Teacher 的修正图改善手、脸及双人交互，同时维持姿态、身份、服饰和背景。第一轮使用冻结基座和独立初始化的 DiT LoRA。

- [运行说明](../../src/pose_control/qwen21_semantic_rl/README.md) 给出入口、参数和测试命令。
- [实机记录](report/smoke_report.md) 记录每段的配置、结果和服务器产物位置。模型、图片、轨迹放在服务器 `/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/`。
- [Judge 校准](report/judge_stage1.md) 汇总 144 张姿态候选和 6 张双人交互候选。运行输出 `output/judge_stage1/blind/` 提供图片与评分表。
- [研究与实施方案](../../research/semantic-feedback-flow-rl/README.md) 包含论文公式、代码映射、阶段门禁和对照组。

6 步 512×512 ODE 与官方 Pipeline 的最终 latent 相对误差为 0，G=8 组的首次 SDE 逐 token 比率偏差最大值为 0。该结果验证了采样与重放，是区域策略更新的前置检查。
