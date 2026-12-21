# 人脸手部空间强化学习五组消融

五组使用同一套 Gemini 脸手评分，比较 Spatial GRPO 与 Face-Hand Spatial DiffusionNFT 在双人姿态编辑中的表现。第一阶段只更新 DiT LoRA。每臂计划 10 次有效更新，正式候选和验证均为 40 步。

**交接状态 · 2026-12-21**　数据目录已产生，五组训练入口待接通。尚未执行新版 Gemini 真实校准或五组参数更新。接手先看[第一阶段任务书](../../docs/人脸手部空间强化学习第一阶段任务书.md)。

## 已有材料

- [scripts/prepare.py](scripts/prepare.py) 读取配对、Q4_K_M 提示词和 SDPose 关键点，初筛后在原始尺寸用 SDPose-Wholebody、YOLO11x 及前景分割逐对复核。两阶段分别写新文件和新目录。
- [训练内核](../../src/pose_control/qwen21_semantic_rl/face_hand_train.py)、[奖励分配](../../src/pose_control/qwen21_semantic_rl/face_hand_credit.py)、[数据池](../../src/pose_control/qwen21_semantic_rl/rollout_bank.py) 为可单独测试的模块。旧 `spatial-rl` 在新版开关打开时会拒绝运行，不能将其当成五组入口。
- [核心测试](../../tests/test_face_hand_phase1.py)与[组评测试](../../tests/test_semantic_rl_face_hand_judge.py)可在仓库根目录通过 `python -m pytest -q tests/test_face_hand_phase1.py tests/test_semantic_rl_face_hand_judge.py` 运行。

## 本轮数据结果

服务器 `sg` 上的目录为 `/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-20261220T101953253Z`。目录内 `base/` 是数据准备时的代码快照，缺少后续新增的训练模块。

| 证据 | 读法 |
|---|---|
| `audit/pool2.json` | 9,973 条配对中有 1,365 条通过第二版初筛，尚需原图复核 |
| `audit/native-v1.log` | 审查到第 450 个候选后因配额不足结束。保留报错与已生成的条件 |
| `native-v1/pool.json` | 训练 63 对近景、22 对全身，验证 20 对近景。距训练准备目标还缺 7 对近景、8 对全身，`ready=false` |

105 份入选 manifest 的文件摘要与数据池一致，训练与新增验证之间 note 和 RGB SHA 的交集均为 0。该结果尚不能证明人物身份互斥。当前筛选只保证近景和全身总配额，细分场景仍需核查。

在服务器上只读核验本轮记录：

```bash
R='/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-20261220T101953253Z'
cd "$R" || exit 1
sha256sum audit/prepare2.py audit/pool2.json native-v1/pool.json
tail -n 12 audit/native-v1.log
```

## 上下游

- 上游为[双人 Gemini 组评实验](../group-semantic-reward-rollout-20261214/README.md)的 Step 16 LoRA 和固定回归集。旧候选仅供明确标注的离线对照。
- 本轮保留五组独立权重、不可变 Rollout Bank 和同种子留出报告的设计。后续 Face-ID V2 与手部 Adapter 需另行通过 SFT 和独立评测。本目录当前没有可部署的五组权重。
