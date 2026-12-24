# 双人纯视觉质量评分与指缝奖励 V3 离线实验

## 1. 实验目的

验证 V3 **纯视觉质量评分 + 指缝自然度奖励 + 同一会话严重错误复核 + 整图严重畸形淘汰机制**在 5 组既有 V2 候选（40 张候选、80 张脸、160 只手）及补充困难样本上的离线表现，解决四类问题：

1. 视觉模型不再接触目标骨架 B、编辑提示词、手势标签或含动作信息的任务名（严格匿名化为 `Task_001`–`Task_NNN`，仅输入最多 12 张独立原像素图），让视觉模型专注评价视觉质量、SDPose 专注评价动作准确性。
2. 新增 `finger_separation` 属性（手部权重 `20/20/15/15/10/20`），识别指缝过窄、粘连与融合，且不可评价（`null`）时不按零分处理、不放大剩余权重。
3. 在阶段一同一会话末尾增加 `severe_review` 复核（额外会话数 = `0`），降低严重错误误报。
4. 确认整体严重人体结构错误（`overall_naturalness` 0–1 分）的候选整张淘汰：不参与阶段二排名、组内统计、融合与正负训练损失；按有效候选数执行 `8 / 6–7 / 4–5（低覆盖警告）/ 0–3（跳过整组）` 门限，并新增阶段二紧凑 `3×3` 方阵板与 `1×9` 横向板对照。

**当前状态**：已完成 **第一次审查（代码完成后）** 所需全部代码、单元测试与离线干跑（`--dry-run`）零泄露审计，**尚未调用外部 Gemini / Glimmer 模型**，亦未启动正式 RL 训练。

## 2. 里面有什么

- `scripts/v3_protocol.py`：V3 三档消融变体（`B` 纯视觉去提示词与骨架、`C` 加 `finger_separation`、`D` 完整 V3 加 `overall_naturalness` 与同一会话 `severe_review`）及阶段二纯视觉排名的提示词、严格 JSON Schema、一致性校验器与运行前零泄露审计器 `audit_payload_leakage()`。
- `scripts/prepare_v3_dataset.py`：复用 V2 锁定的 5 组 40 候选并逐字节校验像素 SHA256，剔除 `target_pose.png`，生成匿名化 `Task_001`–`Task_005` 的 12 图结构、双版阶段二无损对比板（紧凑 `3×3` 方阵与 `1×9` 横向板）以及历史 Rollout 池困难样本只读清点脚本（`--scan-hard-pool`）。
- `scripts/run_v3_experiment.py`：支持 Gemini 与 Glimmer 的可断点续跑评测器（复用 V2 `C1/C2` 作为 `A1/A2`，不重复调用），每次调用前强制执行零泄露审计；支持 `--dry-run` 导出模型实际看到的图片清单与完整提示词供审查节点 1 核验，以及 `--stage2-exclude-eliminated` 在阶段二物理排除整图淘汰候选。
- `scripts/evaluate_v3_benchmark.py`：执行「先淘汰 → 再组内标准化 → 再排名过滤 → 再 R0/R1/R2/R3 融合 → 局部安全门禁 → 空间预算分配（50/50 或 50/40/10）」与反事实零干扰自检，汇总 V3 方案第 10 节全部 11 项验收指标及防作弊监控（淘汰率、`null` 率）。
- `scripts/build_v3_html_report.py`：生成单文件中文交互式 HTML 工作台，覆盖源图/生成图、全部输入裁剪、完整发送提示词、八组原始评分、指缝证据、整图淘汰原因、同一会话复核结论、V2 vs V3 Canvas 优势热力图、异常案例筛选、R0–R3 实时切换与耗时/Token 统计。
- `data/hard_samples_blind_annotation_template.json`：困难样本（指缝粘连、正常并指、握拳/握持、遮挡、多脸、多余肢体、动作残留、正常对照）盲标模板，必须在查看任何 V3 模型输出前独立完成标注。
- `output/dry_run_audit_summary.json`：审查节点 1 的干跑审计摘要（零外部 API 调用）。
- 回归与契约测试：`tests/test_v3_visual_reward.py`。

### 复现与审查命令（在 `sg` 执行，须通过审查节点 1 后再取消 `--dry-run`）

```bash
R=/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224
P=~/nihaochen/envs/qwen21/bin/python

# 1. 准备匿名化 12 图数据集 + 3x3/1x9 阶段二板 + Rollout 池困难样本盘点（不调用模型）
"$P" scripts/prepare_v3_dataset.py --out-root "$R"

# 2. 审查节点 1：零调用干跑审计，导出完整提示词与输入清单
"$P" scripts/run_v3_experiment.py --out-root "$R" --model gemini --stages B C D S2_3x3 S2_1x9 --dry-run
"$P" scripts/run_v3_experiment.py --out-root "$R" --model glimmer --stages B C D S2_3x3 S2_1x9 --dry-run

# 3. 审查节点 1 通过后：小规模困难样本预检（按 --tasks / --cids 指定子集）
# "$P" scripts/run_v3_experiment.py --out-root "$R" --model gemini --workers 3 --stages D --tasks Task_001 --cids C04 C06

# 4. 审查节点 2 通过后：完整八组离线评测与交互工作台生成
# "$P" scripts/run_v3_experiment.py --out-root "$R" --model gemini --workers 3 --stages B C D S2_3x3 S2_1x9
# "$P" scripts/run_v3_experiment.py --out-root "$R" --model glimmer --workers 1 --stages B C D S2_3x3 S2_1x9
# "$P" scripts/evaluate_v3_benchmark.py --out-root "$R" --v2-ref ../双人RL奖励机制V2六组离线评分实验-20261222/data/blind_visual_reference.json --s2-layout 3x3
# "$P" scripts/build_v3_html_report.py --out-root "$R" --s2-layout 3x3
```

## 3. 关键结论

当前处于 **审查节点 1（代码与单元测试完成）**，离线模型评测尚未启动；代码层已通过全部单元测试验证以下硬性指标：

- 编辑提示词泄露：`0`（静态 + 动态禁用词在每次调用前硬断言）
- 目标骨架输入：`0`（12 图协议硬上限，`target_pose.png` 路径与内容均不进入数据集与模型上下文）
- 指缝字段完整率：`100%`（C/D 变体四只手强制输出 `finger_separation` 对象，不可评为 `null` 时不计零分、不放大其余 80% 权重）
- 淘汰候选入训与组内统计干扰：`0`（经反事实扰动验证，淘汰候选局部打分改为极端值对存活候选均值、标准差、排名与空间预算差异严格为 `0.0`）
- 额外复核会话数：`0`（`severe_review` 嵌入阶段一同一会话末尾）

## 4. 与其他实验的关系

- **上游**：直接复用 [双人 RL 奖励机制 V2 六组离线评分实验](../双人RL奖励机制V2六组离线评分实验-20261222/README.md) 锁定的 5 组原像素候选、冻结 `SDPose + glintr100` 指标及 `C1`/`C2` 历史原答（作为 V3 的 `A1`/`A2` 基线），并从 [人脸手部空间强化学习五组消融](../人脸手部空间强化学习五组消融-20261220/README.md) 的历史 Rollout 数据池（40 组）盘点困难样本。
- **下游**：本轮仅完成离线评测与交互工作台，不修改生产侧 `src/pose_control/qwen21_semantic_rl/face_hand_credit.py`；待审查节点 3 确认 V3 实测指标与最优融合比例后，再决定是否接入正式双人 RL 训练消融。
