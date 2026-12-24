# 双人纯视觉质量评分与指缝奖励 V3 离线实验

## 1. 实验目的

验证 V3 **纯视觉质量评分 + 指缝自然度奖励 + 同一会话严重错误复核 + 整图严重畸形淘汰机制**在 10 组匿名化双人候选（`Task_001`–`Task_005` 既有 V2 核心 5 组 + `Task_006`–`Task_010` 精选困难样本 5 组，合计 **80 张独立图片 / 80 整图 + 320 手部 = 400 个盲标区域**）上的离线表现：

1. 视觉模型不再接触目标骨架 B、目标 GT B、编辑提示词、手势标签或含动作信息的任务名（严格匿名化为 `Task_001`–`Task_010`，最多 12 张独立原像素图）。
2. 新增 `finger_separation` 属性（手部权重 `20/20/15/15/10/20`），不可评价（`null`）时贡献 0 优势、不按零分惩罚、不放大剩余权重；`B` 组提示词与 Schema 均不含 `finger_separation`。
3. 阶段一同一会话末尾执行双向一致性校验的 `severe_review`（`extra_review_sessions = 0`）：任何局部严重错误、`finger_separation <= 1` 或整图淘汰都必须有对应 `confirmed` 复核记录，禁止同一区域既确认又排除、禁止 `uncertain` 仍施加强惩罚。
4. 全部调用通过 6 重有效性门禁（返回码 0、完整读图无工具错误、零泄露通过、JSON 可解析、严格 Schema 校验、逻辑双向一致）；校验失败记 `invalid_scorer` 不得入训或复用。
5. `B/C/D` 阶段二排名板按组隔离（`S2_{layout}_{arm}`），`D1/D2` **默认在构建排名板前物理剔除淘汰、存疑、无效及缺失候选**，剩余有效候选 `< 4` 时直接跳过；阶段一与阶段二均受 8 字段不可变评测签名（`eval_signature_sha256`）保护，防止断点续跑误复用旧结果。

**当前状态**：已完成 **第一次 Mentor 审查全部 10 项 P0/P1 整改**、22 项回归测试、80 图独立盲标及含模拟淘汰的 10 组干跑审计与只读评测复核，**零新增外部模型调用、未启动 RL 训练、未修改正式训练奖励配置**，待 Mentor 复审通过后进入小规模实测。

## 2. 里面有什么

- `scripts/v3_protocol.py`：B/C/D 三档阶段一与纯视觉阶段二提示词、严格 JSON Schema、零依赖 Schema 校验器、双向 `severe_review` 一致性校验、6 重作业有效性校验器及 8 字段不可变签名 `compute_eval_signature()`。
- `scripts/prepare_v3_dataset.py`：同时准备 V2 核心 5 组与 `--hard-spec` 指定的历史 Rollout 困难组（`Task_001`–`Task_010`），生成 12 图原像素裁剪、双版无损阶段二对比板（紧凑 `3×3` 与 `1×9`）、盲评对照板，并将仅供人工审查的目标 GT B、目标骨架 B、真实训练 `masks.png`/`advantage.png` 路径严格隔离保存在 `private/task_anonymization_map.json`。
- `scripts/run_v3_experiment.py`：支持按组隔离阶段二（`S2_{layout}_{B1,C1,D1,B2,C2,D2}`）、默认淘汰后动态构板、签名保护断点续跑与 `--dry-run-simulate-eliminated` 模拟淘汰干跑验证。
- `scripts/evaluate_v3_benchmark.py`：显式区分 `not_run` / `invalid` / `eliminated` / `hold_uncertain` / `evaluated`（未执行组主要质量指标一律输出 `null`/`N/A`，杜绝假 FN/TN）；同时保留历史 V2 基线原始校验状态（`39/40`）与锁定复检状态（`40/40`）、复检器版本与 SHA256 及差异明细。
- `scripts/build_v3_html_report.py`：中文交互式 HTML 工作台，包含标准四图对照（`Source A | 目标 GT B | 目标骨架 | 生成结果`，标明 GT/骨架未传模型）、ROI 区域优势示意图与真实训练 `masks.png`/`advantage.png` 分区展示、以及各实验组实际送入模型的动态排名板（含剔除候选清单与 SHA256）。
- `data/hard_samples_spec.json`、`data/hard_pool_inventory.json`、`data/v3_blind_visual_reference.json`：困难样本组定义、历史 Rollout 池清点与 10 组 80 图 400 区域独立盲评真值。
- `output/dry_run_audit_summary.json`、`output/benchmark_summary_readonly_3x3.json`：含模拟淘汰前后对比的干跑审计报告与只读评测基准摘要（零外部 API 调用）。
- 回归测试：`tests/test_v3_visual_reward.py`（含全部 P0/P1 针对性回归用例）。

### 复现与复审命令（在 `sg` 执行，须通过 Mentor 复审后再取消 `--dry-run`）

```bash
R=/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224
P=~/nihaochen/envs/qwen21/bin/python

# 1. 准备 10 组匿名化数据集（Task_001-Task_010）+ 双版阶段二板 + 盲评对照板
"$P" "$R/scripts/prepare_v3_dataset.py" --out-root "$R" --hard-spec "$R/data/hard_samples_spec.json"

# 2. 零调用干跑审计（含模拟整图淘汰后的动态阶段二排名板验证）
"$P" "$R/scripts/run_v3_experiment.py" --out-root "$R" --model gemini --stages B C D S2_3x3 S2_1x9 --dry-run \
  --dry-run-simulate-eliminated Task_002:C03,C05,C06 Task_008:C02,C03,C06,C07 Task_009:C01,C02,C03,C04,C05,C06,C07,C08
"$P" "$R/scripts/run_v3_experiment.py" --out-root "$R" --model glimmer --stages B C D S2_3x3 S2_1x9 --dry-run \
  --dry-run-simulate-eliminated Task_002:C03,C05,C06 Task_008:C02,C03,C06,C07 Task_009:C01,C02,C03,C04,C05,C06,C07,C08

# 3. 审查通过后：先小规模困难样本实测（审查节点 2），再完整评测
# "$P" "$R/scripts/run_v3_experiment.py" --out-root "$R" --model gemini --workers 3 --stages B C D S2_3x3 S2_1x9
# "$P" "$R/scripts/run_v3_experiment.py" --out-root "$R" --model glimmer --workers 1 --stages B C D S2_3x3 S2_1x9
# "$P" "$R/scripts/evaluate_v3_benchmark.py" --out-root "$R" --v2-ref ../双人RL奖励机制V2六组离线评分实验-20261222/data/blind_visual_reference.json --v3-ref "$R/data/v3_blind_visual_reference.json" --s2-layout 3x3
# "$P" "$R/scripts/build_v3_html_report.py" --out-root "$R" --s2-layout 3x3
```

## 3. 关键结论（整改复审验证结果）

- **定向回归测试**：`pytest -v tests/test_v3_visual_reward.py tests/test_face_hand_phase1.py` 全部通过（**22/22**），显式覆盖 P0-1（无效/未读图回包拒入奖励与续跑）、P0-2（D1/D2 默认物理剔除与 B/C/D 隔离）、P0-3（4→3 候选强制跳过与签名隔离）、P0-5（严重指缝缺失复核/矛盾复核/存疑强罚拦截）、P1-1（未运行组返回 `N/A`）、P1-2（A1 39/40 归档 vs 40/40 复检双记录）及 HTML 四图/掩码/动态板校验。
- **独立盲评真值覆盖**：共 **80 张独立候选图**、**400 个标注区域**（80 整图 + 320 手部），涵盖 `confirmed_whole_body_deformity`（15 张：8 张 `extra_face`、3 张 `extra_limb`、4 张 `residual_source_pose`）、`local_only_defect`（13 张）、`normal_body`（52 张正常整图）；手部涵盖 `narrow_adhesion`（18 只手）+ `fused_fingers`（4 只手）= **22 处指缝粘连/融合**、`normal_closed_fingers`（**64 只正常并指手**）、`natural_separated`（**108 只自然分离手**）与 `unassessable_occluded`（**126 只握拳/握持/遮挡手**）。

## 4. 与其他实验的关系

- **上游**：复用 [双人 RL 奖励机制 V2 六组离线评分实验](../双人RL奖励机制V2六组离线评分实验-20261222/README.md) 5 组核心候选及 `C1`/`C2` 历史原答（作为 `A1`/`A2`），并从 [人脸手部空间强化学习五组消融](../人脸手部空间强化学习五组消融-20261220/README.md) Rollout 池及 `group-semantic-reward-rl` 历史归档抽取 5 组困难样本（`Task_006`–`Task_010`）。
- **下游**：本轮仅完成整改代码、盲标真值与零调用干跑/只读评测核验，待 Mentor 复审通过后再启动小规模实测（审查节点 2）。
