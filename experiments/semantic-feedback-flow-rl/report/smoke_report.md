# Semantic Feedback-guided Flow RL 实机记录

## 多图采样和逐 token 回放

2026-12-11 在 `sg` 的 Qwen21 环境使用 RTX 6000D，BF16，512×512。锁定基座为 `/data/shangguanrz/pic-edit-models/Qwen-Image-2.1`，24 个文件重新通过 `sha256sum -c`，manifest SHA256 为 `12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139`。使用 seed 42 独立初始化 rank-32、alpha-32 LoRA，共 224 层、448 个可训练张量、83,886,080 个参数。LoRA 张量摘要为 `40f8c1cf163c29687c7f8affbb2e51e90bf650b3a25ee0f21482b80ebd39e6c4`。

| 检查 | 实测 |
|---|---|
| 官方 Pipeline 全 ODE | 同 prompt、两张人工绘制的测试画布、seed 42、6 步、CFG 1.0、KV cache 关闭。终态 latent 相对 L2 误差 **0**，解码 RGB 逐像素相同 |
| 实机 Flow-SDE | G=8，seed 42–49，6 步，索引 1 为 SDE，其他为 Euler。8 张候选首次回放最大 `abs(ratio - 1)` 为 **0** |
| CUDA 峰值 | PyTorch 已分配 32.045 GiB，已保留 32.650 GiB |
| 定向测试 | Windows 10 项通过、1 项 CUDA 跳过。服务器 11 项通过 |

该运行比较同尺寸输入的采样路径，使用的人工绘制画布仅用于张量布局对照。

- 实验根目录 `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/`
- 镜像代码 `code/bb331c65-20261211T110248Z/`，压缩包 SHA256 `9a4cc3b7920554abb7536000dd27261aa719750331adc7d180d6f9816d9235e8`。
- 核验产物 `runs/step3-20261211T110248Z/{official_ode_parity.json,run.json}`。编号目录 `0000` 至 `0007` 保存 PNG、逐 token 轨迹及各自 SHA256。

## DeepSeek Judge 实机校准

用同一冻结 Qwen 基座以 seed 42、20 步生成一张 512×512 虚构人物图，并以 SDPose-Wholebody + YOLO11x 在 134 槽位、置信度阈值 0.30 下生成骨架和独立面部框。测试使用同一已知图作为 Source 和待评候选，让 Judge 在整图坐标上定位面部。两次请求用 `DeepSeek-V4.1-Flash-1017` 及严格 JSON Schema，Critique 使用模式 3。

| 请求 | 尝试次数 | 时延 | 用量 | 峰时费用上界 |
|---|---:|---:|---:|---:|
| Rubric | 1 | 7.475 s | 2,269 tokens | ¥0.01307 |
| Critique | 1 | 3.766 s | 2,852 tokens | ¥0.00967 |

归一化 0–1000 坐标下，SDPose 面部框为 `[392, 208, 606, 407]`，Judge 框为 `[380, 100, 590, 410]`，IoU 为 **0.577**。Critique 的面部分数使用 `logprob_expected`。台账累计 5,121 tokens，峰时费用上界 ¥0.02274。[官方费率](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

- [面部框叠图](judge_bbox_calibration.png) 的 SHA256 为 `93d0abd1a3037b530307fbf27b9cdd47a944ee930d83ed8fe8fcc3fe14fbde8b`。
- 远端运行目录 `runs/step4-20261211T111831Z/`。 `fixture/manifest.json` 保存合成图、骨架和模型来源，`judge/judge.json` 保存 Rubric、Critique、坐标和计费记录。
- 镜像代码 `code/bb331c65-20261211T111831Z/`，压缩包 SHA256 `7bddcd2dcd757193d6323818be4f329ff34754359d78eddbee39b9521efa69de`。CUDA 定向测试 78 项通过。

## 空间 RL 小规模真机闭环

使用同一冻结基座与 seed 42 独立初始化的 rank-32 LoRA。选取 `single-004` 和 `dual-contact-002`。512×512，每组 G=8、六步采样，共两次 AdamW 更新。两组有效 Critique 均为 8/8，分别有 4 个和 9 个有效区域。双人候选 `0007` 的第一人右手优势 −0.634、脸部优势 +1.216。

| 指标 | 更新 1 | 更新 2 |
|---|---:|---:|
| 区域策略损失 | 0.04119490 | 0.04119333 |
| 全局策略损失 | −1.34×10⁻⁹ | −1.54×10⁻⁷ |
| 参考 KL | 0 | 5.35×10⁻⁶ |
| LoRA 梯度范数（裁剪前） | 0.00167847 | 0.00141144 |

每个实际带梯度的首次 token 回放比率偏差为 0。权重更新后重载 Checkpoint，LoRA 摘要吻合。训练前后冻结 DiT、VAE 和编码器的参数摘要均为 `f9530dd54463e2bd2fda84c3d15e09ddc5df7c2fe153a350f551f0a143166d30`。PyTorch CUDA 峰值分配 32.5473 GiB，峰值保留 33.5781 GiB。

单人组 Critique 累计 10 次真实请求，62,482 tokens，峰时费用上界 ¥0.274426。验收复跑复用了相同输入的 8 个已计费回执。双人组 12 次真实请求，107,286 tokens，费用上界 ¥0.469380。

- 运行与损失：`sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage2-spatial-20261211T124345Z/`。 `run.json`、`update-000001.json` 和 `update-000002.json` 包含权重、梯度、KL、显存及台账证据。
- LoRA：`checkpoint-000002/pytorch_lora_weights.safetensors`，SHA256 `cae146aebe6b9e040c2a2fc700d8b34a26e22234863b1a4de6f325667c326d5f`。AdamW 与 RNG 保存在 `training.pt`。提交标记摘要为 `7a0388223af5bf59db7e4cf59a3f1337cecc9f571fbf0bfa2fe225e90ce24a78`。
- [单人优势热图](spatial_advantage_single.png) 与 [双人交互优势热图](spatial_advantage_dual.png)。`advantage` 命令从保存的分数与掩码重新渲染，两张图的 PNG 分别通过逐字节比较。复验 CUDA 定向测试 166 项通过。

## Teacher 等预算纠错

从冻结的 Stage 2 LoRA 生成 16 个病例的 A0–A6 共 112 张候选。已逐案例核对 7 个臂共享随机种子、初始噪声及 20 步 Euler 调度。A5 的参考图顺序为 Source、Pose、Y0，其余候选使用 Source、Pose。首轮得到 54 条有效回执，54 次请求因 DeepSeek 余额不足收到 HTTP 402，另外 4 条回执无效。[DeepSeek 错误码](https://api-docs.deepseek.com/zh-cn/quick_start/error_codes/)

整个人体框排除法下，16 个病例的 Source A 背景支持区均低于 10%。复核使用 YOLO11x-seg，权重 SHA256 为 `4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c`。人体实例以 SDPose 关节覆盖及框匹配为资格，随后复用原有 33 px 边界膨胀和 10% 最低覆盖率。16 个病例均获得可比较背景支持区。首轮有效回执中，A4 和 A5 各有 2 个样本通过质量门和 Y1 掩码校验。

- 首轮运行目录的 `correction_comparison.png` 含 Y0、随机重采样和两种语义纠错结果。
- 原真机记录 `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage3-correction-20261211T130228Z/`。首轮增加 646,481 个已上报 tokens，峰时费用上界 ¥2.872034。
- 首轮分割复核与训练数据 `runs/stage3-segmented-20261211T131836Z/corrections.jsonl`。SHA256 `95e0b185464a5b7ed58cda723d1b492dd610acad745a2b761e8df9ddd222e87c`。

### 补评及最终质量门

DeepSeek 恢复服务余额后，补评已有图像的 58 条无效回执，恢复 52 条，最终 106/112 条有效。补评新增 657,378 tokens，峰时成本上界 ¥2.992582。16 个病例的背景支持区复核均通过。

| 对照臂 | 有效评分 / 16 | 目标增益中位数 | 质量门通过 |
|---|---:|---:|---:|
| A0 原指令重采样 | 14 | 0.002 | 1 |
| A1 通用增强 | 15 | 0.988 | 2 |
| A2 位置 | 16 | 0.988 | 3 |
| A3 位置与类别 | 15 | 0.064 | 2 |
| A4 完整反馈 | 16 | 0.000 | 4 |
| A5 完整反馈与 Y0 | 16 | 0.003 | 2 |
| A6 打乱反馈 | 14 | 0.024 | 0 |

11 个病例具备完整配对。A4/A5 的配对结果未满足预定的稳定优势条件。A4 的 4 张与 A5 的 2 张合格修正图通过 Y1 掩码对齐，进入小规模 Correction SFT。速度场蒸馏沿用默认关闭的配置，可运行标记为机制验证的小规模测试。

- 补评记录 `runs/stage3-regraded-20261211T132246Z/`；最终重审 `runs/stage3-segmented-full-20261211T132246Z/`。
- 最终数据 `corrections.jsonl` 共 6 行，SHA256 `2bcb4e6587a21a3180672dedbc6ea549da0e7ba28cefcca20279a11ddfc031c1`，提交摘要 `55db7bbcd45a7f7d4b4f9a7737ecfc00c6d1fbec3437ce455180d7265bdda066`。
- [最终纠错对照图](teacher_correction_comparison.png) 展示三个实际样本的 Y0、A0、A4 和 A5。双人示例中 A5 保留了 Y0 的骨架线，A0 与 A4 去除了这部分伪影。图中标记的是复核后的门禁结果。

## Correction SFT 双臂实测

A 与 B 共用六张合格修正图和 Stage 2 父 LoRA，分别以 `region_balanced_v1` 做 5 次更新。冻结参数摘要与 Stage 2 一致。两组权重均通过 SHA256 核对及重载后的 6 步 ODE 出图。

| 模式 | 梯度范数范围 | CUDA 峰值分配 GiB | 重载推理参考 |
|---|---:|---:|---|
| A `feedback_conditioned` | 0.011047–0.067871 | 32.969 | Source、Pose、Y0，及纠错提示 |
| B `feedback_free` | 0.009766–0.031738 | 32.403 | Source、Pose，及原指令 |

- 模式 A `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage4-sft-a-20261211T133025Z/`，权重 SHA256 `6f8caf46cf42e5b8b1751d6e7d33685e695747eb44868d55c43ec46b33aecc8a`。[重载出图](sft-a-smoke.png)
- 模式 B `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage4-sft-b-20261211T133025Z/`，权重 SHA256 `090c7c4d44fe3c849f7354fb72204fce33ec1080ee653b6a0c65ea5ab00695d3`。[重载出图](sft-b-smoke.png)

## 速度场蒸馏机制

Student 从已验收的 SFT B 初始化，Teacher 固定加载 Stage 2 权重。两组共用六张合格样本。Student 使用 Source、Pose 和原指令，Teacher 另使用 Y0 与纠错指令。同一步共享完全相同的加噪 latent 和 timestep。

| 模式 | 训练步数 | LoRA 梯度范数范围 | 峰值分配 GiB |
|---|---:|---:|---:|
| 离线加噪 Y1 | 3 | 0.002975–0.029419 | 32.412 |
| 当前 Student 的 on-policy 轨迹 | 3 | 0.002502–0.009033 | 32.412 |

on-policy 的三个优化步记录了三个不同的策略版本和 rollout seed。两个运行的快照重载后，当前 LoRA 与冻结 Teacher 的摘要吻合。由于配对证据未通过，两项运行均记录 `mechanism_smoke=true`。

- 离线运行 `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage4-distill-offline-20261211T134205Z/`，权重 SHA256 `d91a2dd31335c78325167ed53ea587cac6d18c23139f1a2d506ad3a767171b97`。
- on-policy 运行 `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage4-distill-on_policy-20261211T134205Z/`，权重 SHA256 `2e929969c553ed807e163455a13623ba7b7cb96550f9cad5b8a2a0f1c69408f5`。

## 联合训练小规模真机闭环

从 SFT B 初始化，交替执行 RL、SFT 和速度蒸馏三个机制更新。每个更新重新生成一组 G=8 候选，三组的真实 DeepSeek 评价均为 8/8 有效。每组首次带梯度的回放比率偏差为 0。AdamW、LoRA 与冻结摘要均经回读校验。CUDA 峰值分配 33.363 GiB，真实评审峰时费用上界 ¥0.774265。

| 更新阶段 | 合并梯度范数 | RL 与 SFT 梯度余弦 | SFT 与蒸馏梯度余弦 |
|---|---:|---:|---:|
| RL | 0.00125122 | +0.06740 | −0.05545 |
| SFT | 0.00257874 | −0.00858 | +0.05172 |
| 蒸馏 | 0.00224304 | +0.00812 | +0.06015 |

- 联合运行 `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage5-joint-20261211T135911Z/`。每步 `terms` 保存 RL、SFT、蒸馏与 KL 的损失、实际权重与独立梯度范数，`pairwise_cosines` 保存配对监测值。
- 联合 LoRA SHA256 `fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0`，提交摘要 `7f6b632aea926d3b53839a8568b4a6a24914d792f9451f8f886dbeb81b37ecc9`。
- 文件队列用一项 Mock Judge 校准作业完成提交、独占领取、12 次复评和终态落盘。数据与状态见 `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage5-queue-20261211T135226Z/`。

## 留出集规范

固定 `single-012` 和 `dual-010`。每组 seed 7345，20 步 ODE。E0 纯 Qwen 基座试运行的平均 Body17 OKS 为 0.9596，平均 glintr100 余弦为 0.8143。整人框下出现背景覆盖不足。E0 的图像和独立指标位于 `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage5-eval-e0-20261211T135704Z/`。

最终配对评测在相同条件上比较联合机制权重与 Stage 2 LoRA，采用经过实例分割确认的 Source A 背景支持区。每次生成都使用原始指令、Source 和 Pose，独立评测由本地 SDPose 与 glintr100 等组件完成。

| 独立指标 | Stage 2 LoRA | 联合机制权重 | 配对差值 |
|---|---:|---:|---:|
| Body17 OKS，2 组 | 0.9699 | 0.9589 | −0.0110 |
| glintr100 余弦，2 组 | 0.8162 | 0.8120 | −0.0042 |
| Source A 背景分，2 组 | 0.7754 | 0.7654 | −0.0100 |
| 手部合理性，1 组可测 | 1.0000 | 1.0000 | 0.0000 |

两组样本的平均姿态、身份和背景分均较 Stage 2 基线低。这批样本供运行机制验收，后续选点需使用更大的独立留出集。
双人对照中，两组输出均可见骨架线与重复手部。

- 留出集的图像、逐图 SHA、条件与模型 lineage 见 `sg:/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage5-eval-joint-20261211T140913Z/eval.json`。
- [单人对照](heldout_single.png) 与 [双人对照](heldout_dual.png)。
- 共享 Judge 台账最终记录 6,432,821 tokens，峰时费用上界 ¥28.260578，另有预留 36,634 tokens、¥0.146996。 [官方费率](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)
- 待复验的范围为人工盲评、B/C 完整等预算对照与大规模训练、授权真人数据的完整链路及 E11 Native Adapter 组合。

## 最终定向测试

- Windows 跑 Semantic RL 全套和 SDPose、Native V6.2、Qwen 多参考相邻契约，共 298 项通过、4 项跳过。
- `sg` 的 Qwen21 环境启用 CUDA 门禁，Semantic RL 268 项通过。验证代码包位于 `code/bb331c65-20261211T141946Z/`，Semantic RL 归档 SHA256 为 `b4e4405a85d69ebef58a1bcda454eefed991f6b2b3ad013b39e547fe001a8a2f`。
- 最终入口 `check-env --skip-model` 逐文件核验基座，24/24 通过。核验记录为 `runs/final-check-env-20261211T141946Z.json`。
- [运行说明](../../../src/pose_control/qwen21_semantic_rl/README.md) 提供全套复测和训练入口。[消融配置](../../../configs/semantic_feedback_rl_ablations.yaml) 登记后续实验的条件、控制臂和 Teacher 证据门禁。
