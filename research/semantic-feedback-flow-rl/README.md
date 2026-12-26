# Semantic Feedback-guided Flow RL —— 研究内容与方案总览

> 2026-12-26 补充 [Qwen 图像编辑 DiffusionNFT 复现和后续对照](Qwen图像编辑DiffusionNFT复现.md)、[DiffusionNFT 与 Spatial NFT 训练优化验收报告（第一至第六关实测 + 第十关评估）](DiffusionNFT与SpatialNFT训练优化验收报告_20261226.md) 及 [双人 Gemini 组评接入 DiffusionNFT 与 Spatial NFT 整改验收报告](双人Gemini组评接入NFT整改验收报告_20261226.md)。下文保留 12 月 12 日的研究方案，早期实机结果与复测命令见 [闭环记录](../../experiments/semantic-feedback-flow-rl/report/smoke_report.md)。

## 1. 研究目的

针对单人及双人姿态迁移任务中 Qwen-Image-2.1 生成结果常见的局部缺陷（手部多余/粘连/畸形、双人手部交互穿模、五官扭曲、遮挡序错误），在**不破坏现有 Native Adapter 训练/推理链路**的前提下，构建一条基于多模态大模型语义反馈的强化学习与纠错蒸馏闭环：

1. **阶段一**冻结 Qwen-Image-2.1 主干、VAE、Qwen3-VL 编码器与 Native Adapter（默认关闭），仅训练 Qwen DiT LoRA（默认 rank=32, alpha=32）。
2. 利用 **DeepSeek `deepseek-flash`**（已实测支持多图输入、`json_schema` 严格输出与逐 token `logprobs`）执行两阶段视觉评价：**动态 Rubric 生成**（组内共享、看图前锁定）与 **区域级 Critique 诊断**（0–4 五档打分、可信度、可见性、bbox、错误诊断与正向纠错提示词）。
3. 将局部反馈分别转化为两类训练信号：
   - **空间强化学习信号（Spatial Flow-GRPO）**：基于目标骨架 + SDPose 检测 + 交叉验证后的 Judge bbox 构建 16×16 token 级软掩码，计算区域级局部对数概率比与区域优势，同时保留全局约束与参考 KL。
   - **语义纠错与速度场蒸馏信号（Teacher Correction → Correction SFT / Semantic Velocity Distillation）**：由 Teacher 在 `[source, pose, Y0]` + 纠错提示词条件下生成修正图 `Y1`，经多评测器严格质量门筛选后，通过 Correction SFT 与速度场蒸馏将纠错能力内化到无外部反馈的 Student LoRA 中。

## 2. 目录文档导航

| 文档 | 内容 |
|---|---|
| [`paper_review.md`](paper_review.md) | 10 篇核心论文与 11 个外部开源仓库的逐项调研交付（含 Commit SHA、License、路径核验、公式与源码对应、成本估算） |
| [`code_mapping.md`](code_mapping.md) | 现有仓库（`native_rl`、`native_v62`、`evaluation`、`qwen21-hand-prior-lora`）↔ Flow-Factory / Edit-R1 / ReflectionFlow / SpatialFlow-GRPO 模块对照表与复用清单 |
| [`mathematical_derivation.md`](mathematical_derivation.md) | Flow-SDE token 级转移概率、区域级代理目标与全图 PPO 的数学区别、SpatialFlow-GRPO 公式对照、GDPO/PE-OPSD/DiffusionOPSD/DiffusionNFT 推导 |
| [`implementation_plan.md`](implementation_plan.md) | 新包 `src/pose_control/qwen21_semantic_rl/` 的架构设计、密钥与预算规则、DeepSeek API 实测规格与分阶段验收标准 |
| [`ablation_plan.md`](ablation_plan.md) | E0–E11 全链路对照、A0–A6 语义反馈有效性消融、B0–B4 RL 信用分配消融与 C0–C5 内化蒸馏消融设计 |
| [`judge_prompts.md`](judge_prompts.md) | 当前版本的双语 Rubric 和 Critique 原文 |

## 3. 关键设计原则与实测前提（2026-12-11）

- **DeepSeek 视觉能力核实**：经 `GET /models` 与 `POST /chat/completions` 实测，`deepseek-flash`（`DeepSeek-V4.1-Flash`）支持 `text + image` 多模态输入、`response_format={"type": "json_schema", "json_schema": {"strict": True, ...}}`、单请求 6+ 张图及 `logprobs=True, top_logprobs=3`；`deepseek-v4-pro` 仅支持文本。注意 `reasoning_tokens` 计入 `max_tokens` 配额，结构化长 JSON 输出须预留足够 `max_tokens`。
- **数据上传**：外部 Judge 不限制上送图像类别。小红书、B 站、Hi4D、InterHand 等真人 RGB 与合成图、骨架渲染图均可上送。2026-12-12 应用户要求取消原真人 RGB 禁令，客户端不再内置白名单。
- **工程隔离与红线遵守**：所有新代码置于 `src/pose_control/qwen21_semantic_rl/` 与 `scripts/train/train_semantic_feedback_rl.py`，不修改 `native_rl` / `native_v62` / `native_v91`；骨架评估严格统一复用 `src/evaluation/sdpose.py`（SDPose-Wholebody + YOLO11x，阈值 0.30）；不向 `qwen21` 环境安装额外包。

## 4. 与实验进展的联动

- 实机测试与闭环运行证据统一沉淀于 `experiments/semantic-feedback-flow-rl/`（本地保存小体积指标 JSON、Heatmap、对比拼图与报告 `report/judge_stage1.md`、`report/smoke_report.md`；大模型产物及轨迹落盘服务器 `/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/`）。
- 每完成一个实机阶段（环境确认 → Stage 1 Judge → Stage 2 空间 RL → Stage 3 纠错消融 → Stage 4 SFT/蒸馏 → Stage 5 联合训练），将实测指标回填至 [`implementation_plan.md`](implementation_plan.md) 与对应实验报告。
