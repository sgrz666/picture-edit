# Spatial DiffusionNFT 奖励与区域保护修复派工单

**当前任务见 [05 指挥复审后补修人数判定](#05-指挥复审后补修人数判定)。** 01–04 保留作为首轮验收依据。

2026-12-29 · 审查基线 `b0fdbea6` · 派工时核到 `33d6d3fc`，两版之间本任务相关代码未变。

## 交给实现 Agent

> 在 `D:\codeplus\pictureedit` 的 main 上完成下列 01–04。先复现旧结果，再分别修复人数误判和联合损失中的区域遗漏。逐手评分只做离线对照。交付提交号、测试结果和同一批候选的修复前后数据，停在指挥复核点。不要调用线上评分、启动真实训练、解锁正式入口或使用独立 test。

先读 [AGENTS.md](../AGENTS.md)、[配对与 RL 规范](PAIR_DATA_AND_RL_SPEC.md)、[SDPose 规范](SDPOSE_POSE_EVAL_SPEC.md) 和 [当前训练说明](../src/pose_control/qwen21_semantic_rl/README.md#diffusionnft-与-spatial-nft-对照)。按仓库约定先 fetch、核对主线，只提交本任务改动。本文的 `S/` 指 [src/pose_control/qwen21_semantic_rl/](../src/pose_control/qwen21_semantic_rl/)。

单人按 01 → 02 → 03 → 04 做。多人时，01 的基线确认后，02 和 03 可以并行。02 负责人数判定，03 负责区域掩码。集成人统一改 `spatial_rl.py`、`nft_scoring.py`、配置、签名与恢复逻辑，并完成 04。每项先写能重现问题的测试，再改实现。

## 01　锁定样本，复现三个问题

在仓库根目录先运行 `python -B scripts/audit/audit_hand_spatial_nft.py --sg`。已有脚本能复核五组记录、捧花样例和历史评分。补充离线审计，覆盖下表的人数争议、联合损失范围和反向传播。保留原脚本默认行为。

服务器根目录为 `sg:/data/shangguanrz/pic-edit-experiments/RL/`。全程只读历史目录。

- 五组实验在 `人脸手部空间强化学习五组消融-20261220/phase1-run-20261221T0825Z/`。按 `output/*/updates.jsonl` 的已接受记录关联 `Rollout数据池/index.jsonl`，用 bank SHA 去重。条件取同级 `phase1-data-20261221T0350Z/pool.json` 中的训练清单。核对提交摘要、条件、候选编号、seed 和图片 SHA。
- 隔离 U01 在 `DiffusionNFT与SpatialNFT整改验收-20261226/results/task4_arm_d_u01_isolated_v2/`。`task4_acceptance_report.json` SHA256 为 `d4fad87d60e9f4bf31fb07c7f72512718646b245efe27fbd618414b81a5c0cff`。按其中的评分回执核对 `rollout_scoring/*/credit.json` 与张量。该快照早于现行修复，单列结果。

| 固定输入 | 应复现的基线 |
|---|---|
| 旧 C、D、E 三臂去重后 15 组、120 张 | 56 个组内手位中，40 个至少有一张候选的局部优势非零，其中 12 个缺少有效拓扑分。4 组有交互框，仅 1 组有非零交互梯度 |
| `author6_pair_089_6944dc24`，旧 C、D、E 各 U03 | 24 张中有 20 张 SDPose 报三人，Gemini 均判两人。20 张都有一个人框被另一框覆盖超过 95%。仅因候选失败截掉 33 个手部和 8 个脸部正优势 |
| 15 组按当前联合 D 配方回放 | 44 处脸手被标为 `bbox_outside_prior`。其中 33 处 SDPose 框内的有效 token 全部进入整图项，含 13 处整图优势为正。按 token 中心落入框内计数，排除 padding |
| `author4_pair_164_6829aee9`，首轮共享 C01 → `0006` | [独立盲标](../experiments/双人纯视觉质量评分与指缝奖励V3离线实验-20261224/data/v3_blind_visual_reference.json#L28)标记 P1 右手融合。旧 C 臂该手优势 +0.12115、权重 0.40，交互优势 +0.37796、权重 0.20 |
| 隔离 D 组 U01，任务 715 | 32 个候选手位中 23 个有非零局部权重，16 个候选脸位均为零。按 4 个左右手分组看，仅 1 个手位的拓扑分项有效 |

旧 C、D、E 的含义见[历史复盘](双人手部LoRA与Spatial_DiffusionNFT_20261227.md)。下文按 [新版六臂](../src/pose_control/qwen21_semantic_rl/nft_ablation.py) 命名。旧候选只用于诊断。重算整图优势时按同一任务的 8 张图中心化，记录归一化分母。不要把回放值当作历史实际更新。

## 02　P0　人数分歧不能直接抹掉整张图的正优势

追踪 `S/anatomy_gate.py::count_guard` → `S/spatial_rl.py::score_generated_group` → `S/face_hand_credit.py::compile_credit` 和 `S/nft_scoring.py::extract_severe_candidates`。当前 `disputed` 也会进入 `failures`。局部正优势先被截断，后面再改 E 臂的开关已来不及。

- [ ] 分开记录原始人数、目标人物匹配、Gemini 判断、争议原因、复核依据和最终处理。保留原始 SDPose 人数分与验证口径。人数处理与严重畸形等其他失败原因独立。
- [ ] 双方确认人数错误，或存在独立的严重人体错误，保留原保护。若仅检测器多报，先查两名目标人物能否分别匹配、额外框是否重复、Body17 可见关节是否支持同一人。覆盖率只作线索，不能单独放行。
- [ ] 复核确认重复框后，只解除该项误判造成的截断。证据不足、仅 Gemini 报错或疑似漏人时，单列待复核，保留原始优势和原因。未决样本不得自动当作正确示范，不能绕过 E 臂保护。评测器异常仍中止该批。
- [ ] 增加真实第三人、两人重叠、漏人、重复框与严重畸形同时出现、匿名编号打乱等测试。复核证据绑定图片 SHA 和候选，禁止按任务号放行。

**验收**　用任务 089 做受控对照。固定其他分项和检测结果，仅在对照中解除这 20 张的争议截断，再按 D 的局部分配重算。获得正权重且优势为正的手位应从 5 增至 38，负向手位仍为 19。另报新规则实际放行、保留和待复核的数量。38 只用于校验计算，不能拿它倒推自动判定阈值。真实第三人和独立严重错误的反例不得因本修复获得新的正奖励。

## 03　P0　把保留区域和可学习区域分开

追踪 `S/regions.py::_fill_region`、`build_spatial_credit` → `S/nft_regions.py::prepare_regions` → `S/edit_nft.py::_candidate_loss`。现有 `ungated_masks` 早于方差筛选，却晚于框冲突和可评估性判断。仅扩大现有 Mask 无法找回已置空的框。

- [ ] 在判断局部分数能否使用之前，从已匹配且可信的候选几何构造独立保留区。与现有原始区域、保护区和冲突区取并集。保留区只限制联合损失的整图项，不能据此新增局部分数、权重或负奖励。
- [ ] 框不一致、低方差、正常遮挡、低置信度分别处理。有可靠候选框时继续保留该框。候选缺失时单列证据状态，遵守现有目标侧资格与异常缺失规则。不得用不可信大框遮住整个人，也不得用 GT 图像补分。
- [ ] D、E、F 使用 `outside = valid * ~reserved`，保留边界的有效面积。整图 B 和纯空间 C 保持各自的目标。保护损失单独算一次。全画布保留、区域重叠、全无局部信号均需测试，禁止靠参考项单独推进更新。

**验收**　任务 089 旧 D 臂 U03 的 C03 → `0005`，P2 右手 SDPose 框为 `[342,485,382,521]`，坐标以 1000 归一化。固定原分数，用非零残差和可求导的输出速度做探针。框内 12 个 token 收到整图项直接梯度的数量应从 12 变为 0，局部项仍为 0。另证框外有效 token 仍有梯度。对 15 组逐框复查，原 33 处全暴露区域不得残留整图直接梯度。单独开启区域修复时，原有局部优势、权重和有效 Mask 应保持一致。共享 LoRA 仍可能间接影响别处。

## 04　联调与逐手评分对照

**接通保存与恢复。** 两项修复分别配置、共同签名。仅在新版 NFT 协议下启用，旧五组和既有 GRPO 默认行为不变。核对 `S/nft_scoring.py` 的 `scorer_signature`、`seal_scored_group`、`restore_scored_group`、`replay_historical_bank` 及 `S/rollout_bank.py`。把人数处理依据、保留区与规则版本写入可校验的记录。对同一新协议，用模拟评分跑通即时计算与封存后恢复，逐项比较优势、权重、保留区和直接梯度。调换候选绑定、篡改掩码或复用旧校准均应被拒绝。仅打乱原答顺序时，相同 seed 结果应一致。旧签名先按原规则只读复现，再单独输出新规则诊断，严禁改写历史 bank。

**逐手评分先离线评估。** 复用 [已有审计](../scripts/audit/audit_hand_spatial_nft.py) 的 A1 组评和 C1 独立裁图原答。按整图及裁图 SHA、人物和左右手对齐。把手指连接、相对腕点手势和接触证据分开统计。盲标只作外部对照。按原 R0 口径检查 7 处严重缺陷获得正优势的数量，A1 为 2、C1 为 0。10 处指缝异常分别为 3 和 2。两套标签有重叠。另报正常手误伤、不可评估、有效拓扑手位与接触覆盖，追查捧花 C01 的符号变化。未标严重的手不能直接算作确认正常。暂不替换线上评委或调整权重。

**交付给指挥复核。** 用同一批数据分别列出原实现、只修人数、只修区域、同时修复四列结果。附逐候选证据路径、差异原因、新旧签名和可复跑命令。比对历史原值时允许浮点误差 `1e-6`，掩码与编号逐项一致。报告仍未通过的案例，不用丢弃困难样本换取通过。

```powershell
python -B -m pytest -p no:cacheprovider -q -rs tests/test_nft_training_contracts.py tests/test_nft_rectification_gates.py tests/test_semantic_rl_edit_nft.py tests/test_semantic_rl_nft_regions.py tests/test_semantic_rl_nft_schedule.py tests/test_face_hand_phase1.py tests/test_semantic_rl_anatomy_gate.py
python -B scripts/audit/audit_hand_spatial_nft.py --sg
python -B scripts/train/run_diffusion_nft.py preflight
python -B scripts/train/run_diffusion_nft.py dry-run
```

一并运行新增测试和受影响的评分、区域、恢复测试。基线首条命令为 132 通过、2 项 CUDA 跳过。默认预检应显示 `TEMPLATE_ONLY`，干跑真实请求、真实采样和优化器更新均为 0。旧规则可按原签名复现，新规则校验失败时停止，不自动退回旧规则。

**到此停下。** 我会复核人数反例、逐区域梯度和真实回放，再决定是否安排新校准与一次隔离更新。后续若获准，重新核对合格父权重和完整祖先，用新签名校准，先做 D 组 `1×8×4×1`。固定 40 步 ODE，对 SFT 和实际父权重分别跑 20 对近景、4 对回归，另做独立逐手盲评。通过防退步检查不能证明畸形减少。本轮保持 NFT 公式、学习率、精度和训练预算不变。

## 05 指挥复审后补修人数判定

**只做 05，完成后停在离线复核点。** 已复审 `ede5cf44` 和[首轮离线验收报告](Spatial_DiffusionNFT奖励与区域保护修复离线验收报告_20261229.md)。区域保护、历史回放和模拟封存恢复通过。两项人数问题均来自反例测试。复查的 280 条历史候选记录中未见这两种情况，不能据此估算发生率。记录包括旧 C/D/E 120 条、其他已接受组 128 条、跳过组 24 条和隔离 U01 8 条。

先在 [test_spatial_nft_repair_contracts.py](../tests/test_spatial_nft_repair_contracts.py) 补两个会失败的测试，再改实现。

### 05a　待复核候选仍会获得正整图优势

取旧 D U03 任务 089 的 C03（`0005`，seed `20664242`）。只在内存副本里把评委原答的 `preservation.person_count_correct` 从 `true` 改为 `false`，保留原始 SDPose 两人检出和全部数值分。原答校验通过，人数转为 `pending_review`，局部正权重消失。D 组整图优势仍为 `+1.438272`，在 `current = old`、非零残差的探针下，保留区外 6,632 个有效 token 都收到整图梯度。E 组为 0。

复用测试中的模拟评分器，给部分高分候选设置仅评委报错，保留其他正常高分候选。经封存、恢复，检查 [EditNFT.step](../src/pose_control/qwen21_semantic_rl/edit_nft.py#L546) 送入 `_backward` 的值。当前 D、F 均保留待复核候选的正值，E 已拦截。D、F 的 `anomaly_guard` 按消融设计关闭。

- [ ] 新版人数规则把待复核候选按 seed 传到联合损失。D、E、F 在组内归一化后将这些候选的整图优势限制为 `min(a, 0)`，保留负值和其他候选原值，不重新中心化。记录原因、原值和处理后值。E 继续独立处理其他严重错误，同一候选只计一次截断。
- [ ] 覆盖评委单方报错、检测器单方报错、确认重复框和未决负优势。即时评分和封存恢复均须通过。保持 B 整图、C 纯空间、历史协议以及 D 与 E 的异常保护差异。保留原始人数分，不用全开 E 的方式修改 D。

### 05b　同一副骨架可能同时匹配两名目标

复用测试中的 `_make_person`。画布为 512×512，目标中心为 (220, 260) 和 (280, 260)，两人宽 120、高 340。生成一个中心在 (250, 260)、相同宽高的候选骨架，复制成三份，仅将检测框宽度分别设为 120、190、300，保持中心和高度不变。令 SDPose 人数分为 0，评委判人数正确。最大框 IoU 为 0.633，两名目标的 OKS 都是 0.474，现行规则判为 `duplicate_box_cleared`，E 组也拿不到失败原因。

- [ ] 在 [anatomy_gate.py](../src/pose_control/qwen21_semantic_rl/anatomy_gate.py#L164) 解除争议前，检查两个已匹配框的可见 Body17 关节能否区分两个人。两个检测下标不同仍可能指向同一人。证据不足时标 `pending_review`，保留判据和绑定信息。用轻微关节抖动、检测顺序变化和紧密重叠的真实双人做正反例。
- [ ] 复测 089 的 20 张重复框，核查原来恢复的手部正优势。若有变化，逐张解释。禁止按任务号放行或按总数调阈值。

### 05 验收与交付

更新人数规则版本和评分签名，拒绝用旧签名的校准结果或历史 bank 做新更新。旧版仍须能只读复现。重跑[首轮报告第 7 节](Spatial_DiffusionNFT奖励与区域保护修复离线验收报告_20261229.md#7-可复跑验收命令)及新增测试，附两例修复前后数据和提交号。指挥复跑首轮共 249 项通过、3 项 CUDA 跳过，089 正向手位 5 → 38、负向 19 → 19，44 个争议框的整图梯度 token 合计 638 → 0。另核实隔离 U01 任务 715 的 C08（`0003`）P2 右手正常遮挡框，整图梯度 token 为 49 → 0，局部始终为 0。

本轮维持默认 `legacy`，在测试中显式启用新规则。不要改评委、训练超参数或历史产物，不接触独立 test，不请求线上评分，不启动真实校准或训练。
