# 实验与消融方案（Ablation Plan）

所有实验配置已固化于 `configs/semantic_feedback_rl_ablations.yaml`。统一要求：**同家族对照必须锁定同一初始 LoRA SHA、同一评测条件列表、同一随机种子与一致的采样总预算**；除明确标注外部对比外，所有测试评测统一不向 Student 输入 Judge 反馈与历史错误图。

---

## 1. 语义反馈有效性消融（Stage 3 门控核心，A0–A6）

固定同一批坏例 $Y_0$、同一 Teacher 初始权重与同一采样预算（每组样本每个臂各生成 1 张修正图，使用相同种子）：

| 实验 ID | 输入参考图 | 文本条件 | 验证假设 |
|---|---|---|---|
| **A0** | `[source, pose]` | 原始 Prompt（换新随机种子重采样） | 仅靠额外随机采样的基线收益 |
| **A1** | `[source, pose]` | 原 Prompt + 通用质量增强提示词（无定位/诊断） | 通用正向文本先验带来的收益（对应 E6） |
| **A2** | `[source, pose]` | 原 Prompt + 仅错误区域位置描述（如 "fix Person 1 left hand"） | 空间定位本身是否带来改善 |
| **A3** | `[source, pose]` | 原 Prompt + 错误位置 + 错误类别标签（如 `fused_fingers`） | 结构化类别标签的增量贡献 |
| **A4** | `[source, pose]` | 原 Prompt + 完整 DeepSeek 语义诊断与纠错指令（`prompt_only`） | 完整语言反馈（因果/解剖/保持约束）对文本纠错的作用（对应 E7-A） |
| **A5** | `[source, pose, Y0]` | 原 Prompt + 完整 DeepSeek 语义诊断与纠错指令（`image_conditioned`） | 历史错误图 $Y_0$ 条件对局部精修与非错区域保持的作用（对应 E7-B） |
| **A6** | `[source, pose]`（或 `+Y0`） | 原 Prompt + **随机打乱自其他样本的语义诊断** | 反证实验：验证收益确实来自语义对应性而非固定句式或额外 token 长度 |

**判定准则**：A4 或 A5 必须在目标区域改善率、质量门通过率及独立指标（SDPose/Hand Plausibility/glintr100/Background）上稳定优于 A0、A1 与 A6，方可开启正式规模的速度场蒸馏（`enable_velocity_distillation: true`）。

---

## 2. 强化学习信用分配消融（B0–B4）

锁定同一初始 LoRA SHA、相同的 `group_size=8`、相同训练步数与相同评价预算：

| 实验 ID | 奖励粒度 | 优势计算与优化目标 | 对应全量矩阵 |
|---|---|---|---|
| **B0** | 全局标量（Overall/复合分） | 标准 Flow-GRPO | E3 |
| **B1** | 多维结构化全局分（手/脸/姿/身份/背景） | 仅使用 `gdpo-guarded`（无空间掩码分配） | E4 |
| **B2** | 区域级分（每只手/每张脸/交互） | Region-aware Spatial Flow-GRPO（无全局项） | — |
| **B3** | 区域级分 + 全局保持项 + KL | B2 + $\lambda_{\text{global}} L_{\text{global}} + \beta L_{\text{KL}}$ | E5 |
| **B4** | 区域级分 + 全局保持项 + KL + 蒸馏 | B3 + 语义速度场蒸馏（交替更新） | E10 |

---

## 3. 语义纠错能力内化消融（C0–C5）

| 实验 ID | 训练方式 | Student 测试输入 | 验证目标 |
|---|---|---|---|
| **C0** | 初始 SFT LoRA（不训练） | `[source, pose]` + 原 Prompt | 基线水平 |
| **C1** | Feedback-free Correction SFT（模式 B） | `[source, pose]` + 原 Prompt | 筛选后伪标签 $Y_1$ 直接微调的收益（E8） |
| **C2** | Feedback-conditioned Correction SFT（模式 A） | `[source, pose, Y0]` + 纠错指令 | 评估 Teacher 自身经纠错 SFT 后是否更强（仅作 Teacher 上限对照） |
| **C3** | Offline Semantic Velocity Distillation | `[source, pose]` + 原 Prompt | 在 $Y_1$ 轨迹上执行语义条件 Teacher 蒸馏（E9-offline） |
| **C4** | On-policy Semantic Velocity Distillation | `[source, pose]` + 原 Prompt | 在 Student 自采样状态上执行蒸馏，消除暴露偏差（E9-onpolicy） |
| **C5** | Spatial RL + Semantic Distillation 联合训练 | `[source, pose]` + 原 Prompt | 强化学习探索与语义蒸馏内化协同（E10） |

---

## 4. 全链路主实验矩阵（E0–E11）

| 实验 ID | 配置描述 | 状态 / 备注 |
|---|---|---|
| **E0** | 原始 Qwen-Image-2.1 基座（无 LoRA，Native 关闭） | 可用 `eval` 直接运行 |
| **E1** | 现有 Native V9.1 Adapter（冻结对比基线） | 沿用仓库已有评测产物，不在本任务修改 |
| **E2** | SFT LoRA 基线（如手部先验 L1 LoRA 或新 SFT） | 初始参考策略 |
| **E3** | DeepSeek 全局标量 Reward + Flow-GRPO | 同 B0 |
| **E4** | DeepSeek 细粒度多维 Reward + GDPO | 同 B1 |
| **E5** | DeepSeek 区域级 Reward + Spatial Flow-GRPO | 同 B3 |
| **E6** | 等预算随机重采样及通用纠错 Prompt | 同 A0/A1 |
| **E7** | DeepSeek 真实语义反馈纠错（Teacher 推理） | 同 A4/A5 |
| **E8** | Feedback-free Correction SFT | 同 C1 |
| **E9** | Semantic Velocity Distillation | 同 C3/C4 |
| **E10** | Spatial RL + Semantic Velocity Distillation 联合训练 | 同 B4/C5 |
| **E11** | 最优 LoRA + 冻结 Native Adapter 协同推理 | 本轮仅实现加载与开关接口，真实验证列为后续阶段 |
