# 单双人配对数据与 RL 口径（自根 AGENTS.md §7 迁出）

> 2026-12-19 自根 `AGENTS.md` 第 7 节迁出。

## RL 采样与验证（2026-12-20 起）

新开的单人、双人、区域和语义 RL 训练，每张候选统一去噪 **40 步**。固定基线、留出验证、独立测试和最终出图均用 **40 步 ODE**。优化器更新次数、每组候选数和验证频率分别设置。

语义 RL 和区域 RL 默认轮换 SDE 索引 `[5, 9, 14]`，每条轨迹只回放一个随机转移。各入口的预设见 [Native RL](../src/pose_control/qwen21_full/native_rl/README.md) 和 [语义 RL](../src/pose_control/qwen21_semantic_rl/README.md)。已有实验保留原始配置和签名。切换步数时使用新目录，复核回放一致性，按新 SDE 位置重新校准逐步 KL 上限。

## 单双人配对数据口径（2026-11-22 起）

小红书新批次从采集到入库，按 [Agent 操作说明](XHS_AGENT_GUIDE.md) 核对下载清单、视觉判定、几何覆盖和四路训练数据。

双人姿态对产出**双口径**，目录与 manifest 分开，来源平台（小红书 / B 站 `bil/dual` 等）口径一致：

- **SFT 对**：背景相似度必须达标——同机位同背景，DINOv2 `bg_sim >= 0.83`、Lab L1 `<= 26`、人物服饰色 `person_col >= 0.52`，姿态变化走标准门。放 `pairs/sft/`。
- **RL 对**：**不要求背景完全一致**，只要求同一双人、姿态有明显变化（宽松门，如 `bg_sim >= 0.55`、`L1 <= 45`、每视频配额提高），供强化学习扩大覆盖。放 `pairs/rl/`。
- 两档的身份门一致（`face_sim >= 0.38`；未核到脸时仍锁严格背景，防止错人进对）。
- 每条 pair 的 manifest 记录所属档位与实际门限参数；看护/挖掘脚本参考 `/data/shangguanrz/bil/scripts/bil_dual_pair_watch.py`（增量、GPU 空闲门、断点续跑）。
- **RL 背景奖励固定取 Source A**。单人和同源双人用源图 A，独立双源用有序参考的第一张图 A（Qwen index 0）。只比较 A 到输出画布的可靠对应区域，排除 A 的原前景与目标所有人物的前景并集及边界。A/B 背景差异不限制这项奖励的资格；B 的 RGB 不参与背景评分。前景未通过资格门槛或画布无法对齐时记录不适用。已锁定的运行沿用原奖励签名。
- **新 SpatialReward 统一用 `face-hand` 协议**。通用和区域 RL 使用 SDPose 与 SCRFD 绑定 ROI，VLM 脸和手分别以 `0.10`、`0.15` 独立进入 GDPO。目标侧固定资格，候选合格区域漏检或不可评估计零并分别记录。严重畸形先离线校准，整图人体结构诊断不用于成本。双人按逐人均分 0.7 与最差人 0.3 聚合，人数奖励独立。旧协议用于离线历史对照及原快照续训。等预算消融锁定 SFT 父 SHA、评分协议、独立 test 和留出集。 [Native RL 运行说明](src/pose_control/qwen21_full/native_rl/README.md)
- **RL 手部与视觉选点按同一留出协议**。Hands42 先固定目标侧的可见关节、腕点和手框尺度，报告整图位置分与相对腕点的局部手势分。通用 RL 的 ODE 门禁检查适用的 Hands 总分、手势分和双人检出率。通过专用门禁的 checkpoint 与 SFT 用同一条件、seed 和图像 SHA 做独立视觉选点，训练用 SpatialReward 只作为诊断。SpatialReward 在 Guarded-GDPO 的默认临时方差门为 `max(0.005, --std-floor)`，正式校准要同时检查不同 batch size 和人工排序。 [独立视觉选点](src/pose_control/qwen21_full/native_rl/README.md#独立视觉选点)
- **新区域 RL 必须跑固定 validation ODE 门禁**。训练前锁定 SFT 基线、留出条件与 seed，独立使用 SDPose 和 glintr100。连续退化后停止，出图使用门禁批准的 `checkpoint`，末次优化权重以 `last_checkpoint` 单列。通用与区域 RL 都记录组内奖励相关性、优势抵消比例和低方差率，固定权重消融时这些统计仅用于观测。双人缺少接触证据时按不适用处理并报告覆盖率。
- **双人手部提示词批量生成统一采用 Q4_K_M 关思考单段 + SDPose 几何一致性校验生产规范（v2.2，2026-12-14）**：严禁用 4B 做双人手部描述，启动参数、请求参数、6 项文本门禁及 SDPose 几何校验细则见 [Native V7 与提示词生产规范](docs/V7_AND_PROMPT_GEN_SPEC.md#2-双人手部提示词批量生成规范v222026-12-14)。

---
