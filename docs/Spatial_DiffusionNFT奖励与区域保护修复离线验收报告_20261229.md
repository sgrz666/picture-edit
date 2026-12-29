# Spatial DiffusionNFT 奖励与区域保护修复离线验收报告

2026-12-29 · 依据 [修复派工单](Spatial_DiffusionNFT奖励与区域保护修复派工单_20261229.md)（基线 `2ff95cd4`）完成 01–04 离线修复与只读历史验收。未启动正式训练、未调用线上 Gemini、未解锁正式入口、未修改 NFT 公式/学习率/精度/预算、未触碰独立 test。

## 1. 改动范围与配置签名

两项修复在新版 face-hand Spatial DiffusionNFT 协议下分别独立配置、共同签名，默认值均为 `legacy`；旧五组、既有 GRPO（`spatial_grpo` / A 臂）及 legacy 协议默认行为与配置签名不变，且 `SemanticRLConfig.validate()` 显式禁止在 GRPO 或旧协议下开启新开关。

- 人数争议复核：`region.count_dispute_policy = "duplicate_box_review_v1"`（[`anatomy_gate.py`](../src/pose_control/qwen21_semantic_rl/anatomy_gate.py)、[`spatial_rl.py`](../src/pose_control/qwen21_semantic_rl/spatial_rl.py)、[`face_hand_credit.py`](../src/pose_control/qwen21_semantic_rl/face_hand_credit.py)）
- 独立预资格保留区：`region.reservation_policy = "pre_eligibility_union_v1"`（[`regions.py`](../src/pose_control/qwen21_semantic_rl/regions.py)、[`nft_regions.py`](../src/pose_control/qwen21_semantic_rl/nft_regions.py)、[`edit_nft.py`](../src/pose_control/qwen21_semantic_rl/edit_nft.py)）
- 签名、封存、恢复与只读回放：[`config.py`](../src/pose_control/qwen21_semantic_rl/config.py)、[`nft_scoring.py`](../src/pose_control/qwen21_semantic_rl/nft_scoring.py)、[`rollout_bank.py`](../src/pose_control/qwen21_semantic_rl/rollout_bank.py)
- 离线验收审计与测试：[`scripts/audit/audit_spatial_nft_repairs.py`](../scripts/audit/audit_spatial_nft_repairs.py)、[`scripts/audit/audit_hand_spatial_nft.py`](../scripts/audit/audit_hand_spatial_nft.py)（保留原默认行为，增可选 `--repairs`）、[`tests/test_spatial_nft_repair_contracts.py`](../tests/test_spatial_nft_repair_contracts.py)

### 四种策略组合的新旧签名（以默认 `configs/semantic_feedback_rl_face_hand.yaml`、Joint、`agy-1.5.30`、占位 `cli_sha=0*64` 计算）

| 组合 | `config.signature()` | `scorer_signature` schema | `reservation` 标识 | `scorer_signature_sha256` |
|---|---|---|---|---|
| 原实现 (`legacy / legacy`) | `9a76001235656f7c…` | `gemini_nft_scorer_v2` | `pre_gate_roi_union_v1` | `8fbe84e41550d8c90b5082ee57ae6ccfe24301dbf74da5ab9cbea121618dda88` |
| 只修人数 (`duplicate_box_review_v1 / legacy`) | `475cb566971df406…` | `gemini_nft_scorer_v3` | `pre_gate_roi_union_v1` | `c1ca13bd0010ae3538765a236212a9a48254a0748104bff8cf71cf70cf57d0ed` |
| 只修区域 (`legacy / pre_eligibility_union_v1`) | `a14d4b2f29b5e88c…` | `gemini_nft_scorer_v3` | `pre_eligibility_candidate_geometry_union_v1` | `2a385a94499c8a825bdf3b2712329f7b0148d4b972afbb62bd0d4369ace39cd7` |
| 同时修复 (`duplicate_box_review_v1 / pre_eligibility_union_v1`) | `6e861c0eac378966…` | `gemini_nft_scorer_v3` | `pre_eligibility_candidate_geometry_union_v1` | `3f5e5c5ba69a9755c9ea37ecac75b259f5af44342ad849796e9c8a6f58223e08` |

## 2. 01 历史基线复现与一致性核验

所有历史文件均自 `sg:/data/shangguanrz/pic-edit-experiments/RL/` 只读拉取并逐文件核对 `bank.commit.json`、`pool.json` 与 `task4_acceptance_report.json` SHA256。重算的整图优势按单任务 8 张图中心化（分母 `r.std(correction=0) + 1e-4`），仅作离线诊断，不冒充历史实际更新。

- **旧 C/D/E 去重 15 组、120 张**：`56` 个组内手位中 `40` 个有非零局部优势，其中 `12` 个缺少有效拓扑分；`4` 组有交互框（32 候选槽位中 `24` 个 `no_contact_evidence`、`8` 个有效），仅 `1` 组有非零交互梯度。原规则逐张重算与 `credit.json['advantage']` 最大绝对误差 `0.0`（严格 `<= 1e-6`）。
- **任务 089（`author6_pair_089_6944dc24`，旧 C/D/E 各 U03）**：`24` 张中有 `20` 张 SDPose 报 3 人，Gemini 均判 2 人（`24/24`）；`20` 张均存在人框被另一框覆盖超过 95%；仅因 `failed_candidate` 截掉 `33` 个手部和 `8` 个脸部正优势。
- **15 组按联合 D 回放区域暴露**：`44` 处脸手被标为 `bbox_outside_prior`（8 脸 + 36 手）；其中 `33` 处 SDPose 框内有效 token 全部落入整图项（按 token 中心落入框内计数、排除 padding），含 `13` 处整图优势为正。
- **捧花 C01（`author4_pair_164_6829aee9`，首轮共享 `C01 -> 0006`）**：独立盲标（`v3_blind_visual_reference.json`）标为 P1 右手/左手融合；旧 C 臂实盘记录 P1 右手优势 `+0.12115`（权重 `0.40`）、交互优势 `+0.37796`（权重 `0.20`）、P1 左手 `0.0`（`occluded_normal`）。
- **隔离 D 组 U01（任务 715，`author5_pair_715_65b38376`，单列历史快照）**：`task4_acceptance_report.json` SHA256 核验为 `d4fad87d60e9f4bf31fb07c7f72512718646b245efe27fbd618414b81a5c0cff`，`credit.json` SHA256 `412c241faf64a4105be7d21395b10db462a1c058863ddb94a5a3e6b99101fa33`，`credit.pt` SHA256 `572057b375dabf631f0aa3a24fbf040d2186a49bb4ff689ebce83837ef696292`；候选手位非零局部权重 `23/32`，候选脸位 `0/16`；4 个手位中仅 `1` 个（`p1:right_hand`）拓扑分项有效；人数争议 `0` 处，`bbox_outside_prior` `0` 处，`p2:right_hand` 存在 `1` 处 `occluded_normal`。

## 3. 四列修复对照结果（同一批 15 组、120 张历史候选）

| 指标 | 原实现 (`legacy`) | 只修人数 (`count_only`) | 只修区域 (`reservation_only`) | 同时修复 (`both_repairs`) |
|---|---:|---:|---:|---:|
| 15 组 D 分配正向手位 (`w>0 & adv>0`) | 157 | 190 | 157 | 190 |
| 15 组 D 分配负向手位 (`w>0 & adv<0`) | 119 | 119 | 119 | 119 |
| 15 组 D 分配正向脸位 (`w>0 & adv>0`) | 88 | 96 | 88 | 96 |
| 15 组 D 分配负向脸位 (`w>0 & adv<0`) | 39 | 39 | 39 | 39 |
| 任务 089 D 分配正向手位（目标对照 5 → 38） | 5 | 38 | 5 | 38 |
| 任务 089 D 分配负向手位（应维持 19） | 19 | 19 | 19 | 19 |
| 任务 089 仅因候选失败截断手/脸正优势数 | 33 / 8 | 0 / 0 | 33 / 8 | 0 / 0 |
| 人数争议：放行 / 确认错误 / 待复核 | 0 / 0 / 0 | 20 / 0 / 0 | 0 / 0 / 0 | 20 / 0 / 0 |
| 原 33 处全暴露区域残留整图直接梯度数 | 33 | 33 | 0 | 0 |
| 原 33 处全暴露区域框内局部梯度 token 总数 | 0 | 0 | 0 | 0 |
| 44 处 `bbox_outside_prior` 自身槽位非零权重数 | 0 | 0 | 0 | 0 |
| 44 处 `bbox_outside_prior` 框内整图直接梯度 token 总数 | 638 | 638 | 0 | 0 |
| 探针 089 D U03 `C03→0005` P2 右手整图梯度 token（12 → 0） | 12 | 12 | 0 | 0 |
| 探针 089 D U03 `C03→0005` P2 右手局部梯度 token（应为 0） | 0 | 0 | 0 | 0 |
| 15 组平均保留区覆盖率 / 整图外区覆盖率 | 0.1188 / 0.8812 | 0.1188 / 0.8812 | 0.1325 / 0.8675 | 0.1325 / 0.8675 |
| 15 组独立保留区新增保护有效 token 总数 | 0 | 0 | 10366 | 10366 |
| 全画布保留候选数 | 0 | 0 | 0 | 0 |

- **只修区域局部严格不变性**：对比 `legacy` 与 `reservation_only`，全 15 组原有局部 `advantages` 最大差 `0.0`、局部 `weights` 最大差 `0.0`、有效局部 `masks` 最大差 `0.0`（均为严格 `0.0`）。
- **任务 089 受控对照校验**：固定其他分项和检测结果，仅解除 20 张争议截断按 D 重算，正权重且优势为正的手位从 `5` 增至 `38`，负向手位保持 `19 → 19`。新规则 `duplicate_box_review_v1` 基于第一性原理目标双人匹配 + 框重叠线索 + Body17 17/17 可见关节重合证据（非按任务号或 38 倒推阈值），在 15 组 120 张中实际放行 `20` 张、保留确认错误 `0` 张、待复核 `0` 张；全部反例（真实第三人、>95% 高框覆盖率但 Body17 偏离的第三人、高覆盖率但稀疏关键点、漏人、仅 Gemini 报错、重复框叠加独立严重畸形）均由单元测试锁定拒绝放行，且不绕过 E 臂保护。
- **任务 089 D U03 `C03 → 0005`（`seed=20664242`，`image_canvas_sha256=d20a5310d674845abd66a1a337d07ea714662c52e9f184f8004db236db0d7c28`）单框 autograd 探针**：P2 右手 SDPose 框 `[342, 485, 382, 521]`（1000 归一化，框内 `12` 个非 padding 有效 token，重算整图优势 `+1.438272`，归一化分母 `0.080416`）。在真实 `_candidate_loss` 反传下，框内 12 个有效 token 收到整图直接梯度的数量从 `12` 降至 `0`，局部直接梯度保持 `0`，框外 `6632` 个有效 token 全部保留非零整图直接梯度（`6632/6632`）。说明：共享 LoRA 参数更新仍可能间接影响其他位置。
- **15 组 44 处 `bbox_outside_prior` 逐框复查说明**：全部 44 处自身槽位局部权重均为 `0.0`；其中原 33 处全暴露区域在修复后残留整图直接梯度区域数从 `33 → 0` 且框内局部梯度 token 恒为 `0`；另外 11 处为部分暴露区域（因在画面上与同图其他有效局部区域存在 3–6 个相邻重叠 token），修复后其框内整图直接梯度同样全部降至 `0`（总计 `638 → 0` 个 token），相邻有效区域的局部梯度不受误伤。

## 4. 逐手独立评分离线对照（A1 组评 vs C1 独立裁图）

复用 `audit_hand_spatial_nft.py` 经整图与裁图 SHA256 逐一校验对齐的 5 个任务、40 张候选、160 个手位。盲标仅作外部对照；**V2 中未标严重的 153 个手位不能直接视为确认正常**，以下将 V3 明确标为正常指缝（91 处）与 V3 不可判遮挡（59 处）严格分列。

- **两套盲标重叠情况**：V2 严重畸形 `7` 处，V3 指缝异常 `10` 处，**两套标签重叠 `4` 处**（`T1_double_v_1345/C04_p2:left_hand, T1_double_v_1345/C06_p2:right_hand, T2_open_palm_bouquet_164/C01_p1:left_hand, T2_open_palm_bouquet_164/C01_p1:right_hand`）；仅 V2 严重 `3` 处（`T2_open_palm_bouquet_164/C02_p2:left_hand, T2_open_palm_bouquet_164/C03_p2:right_hand, T2_open_palm_bouquet_164/C08_p2:left_hand`）；仅 V3 窄缝粘连 `6` 处（`T1_double_v_1345/C02_p1:left_hand, T1_double_v_1345/C03_p2:left_hand, T1_double_v_1345/C06_p1:left_hand, T2_open_palm_bouquet_164/C06_p2:left_hand, T2_open_palm_bouquet_164/C07_p2:left_hand, T2_open_palm_bouquet_164/C08_p1:left_hand`）。

| 对照维度（160 个对齐手位 / 20 个组内手位） | A1（整组看图+拼图） | C1（逐候选原像素独立裁图） |
|---|---:|---:|
| 可评估手位 / 不可评估或低置信度手位 | 145 / 15 | 148 / 12 |
| 手指连接通道（`topology`）：有效组内手位 / 可评观测数 | 16/20 (144) | 19/20 (148) |
| 相对腕点手势通道（`gesture`）：有效组内手位（SDPose 可测 137/160） | 12/20 | 12/20 |
| 接触证据通道（`p1_p2:interaction`） | 归档无交互槽位（V2 专家层 16 槽：8 有效 / 8 无接触证据） | 归档无交互槽位（尚未补独立交互联合裁片） |
| V2 7 处严重缺陷：告警命中 / 原 R0 正优势 / 原 R0 负优势 | 1/7 · **R0+ = 2** · R0− = 4 | 6/7 · **R0+ = 0** · R0− = 7 |
| V3 10 处指缝异常：告警命中 / 原 R0 正优势 / 原 R0 负优势 | 3/10 · **R0+ = 3** · R0− = 5 | 8/10 · **R0+ = 2** · R0− = 8 |
| V3 确认正常指缝（91 处）：严重告警误伤数（率） | 10/91 (11.0%) | 11/91 (12.1%) |
| V3 确认正常指缝（91 处）：R0 负优势 / 强负（`<= -0.5`） / 正优势 | 31 / 17 / 58 | 37 / 20 / 50 |
| V3 不可判遮挡（59 处）：严重告警数 | 6/59 | 5/59 |
| V2 其余 153 处未标严重告警总数（含 V3 指缝异常与不可判） | 18/153 | 18/153 |

### 捧花 `author4_pair_164_6829aee9` C01（`0006`）符号变化追踪

| 手位 | 外部盲标（V2 / V3） | 旧实盘 C 臂（优势 / 权重） | A1 组评（期望分 / R0） | C1 独立裁图（期望分 / 错误类型 / R0） |
|---|---|---|---|---|
| `p1:left_hand` | 严重融合 / `fused_fingers` | `0.00000` / `0.00` (`occluded_normal`) | `null` / `0.000000` | `0.8` / `merged_hands` / **`-0.639502`** |
| `p1:right_hand` | 严重融合 / `fused_fingers` | **`+0.12115`** / **`0.40`** | `3.15` / **`+0.121153`** | `0.9` / `merged_hands` / **`-0.982381`** |
| `p1_p2:interaction` | 未单独盲标接触 | **`+0.37796`** / **`0.20`** | V2 离线归档无交互槽位 | V2 离线归档无交互槽位（尚需联合裁片对照） |

## 5. 仍未通过或尚待后续阶段解决的案例（不丢弃困难样本）

1. **C1 独立裁图仍有 2 处 V3 窄缝粘连获得 R0 正优势**：`T1_double_v_1345/C02_p1:left_hand`（期望分 `1.90`, `R0 = +0.160835`，拓扑项本身为负 `-0.113` 但被掌腕/形态正项盖过）与 `T2_open_palm_bouquet_164/C07_p2:left_hand`（期望分 `3.15`, `R0 = +0.559491`，拓扑项误给正值 `+0.245`）。
2. **C1 对 V2 严重缺陷仍有 1 处未触发严重告警**：`T2_open_palm_bouquet_164/C08_p2:left_hand`（期望分 `1.90`，虽 R0 为负 `-0.593863` 未误奖，但未达 `<=1` 严重告警门限）。
3. **C1 对 V3 确认正常手仍有 11/91（12.1%）严重告警误伤**（A1 为 10/91 = 11.0%），多集中在 `T1_double_v_1345`（8 处，主要是双 V 手势在单手裁图下的严苛判罚），按派工单要求本轮暂不替换线上评委或调权。
4. **拓扑方差与接触证据覆盖缺口仍存在**：15 组 CDE 中仍有 `12/40` 个活跃手位无拓扑方差、`4` 个交互组中 `3` 组（24 候选）为 `no_contact_evidence`；隔离 U01 任务 715 的 4 个手位仅 `1` 个拓扑有效；V2 的 A1/C1 离线原答不含独立交互联合裁片。这些需在后续数据采样与独立裁片方案中解决。

## 6. 逐候选证据清单（服务器相对路径均基于 `sg:/data/shangguanrz/pic-edit-experiments/RL/`）

### 6.1 任务 089 全部 24 张候选人数复核证据（旧 C/D/E 各 U03）

| 臂/步 | Bank SHA (前10) | 候选 (`cid`) | Seed | 画布 SHA (前12) | 原始人数 | 框最大覆盖 | 额外框 Body17 复核 (`匹配索引/最大覆盖/IoU/共享点/中位距/近点率`) | 旧拦截 | 新处理 |
|---|---|---|---|---|---:|---:|---|---|---|
| `D_U03` | `52b31f8955` | `0000` (`C02`) | `20664237` | `8d23a8e7d25a` | 3 | 1.0000 | m=1, cov=1.000, iou=0.644, sh=17/17, med=0.0008, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `D_U03` | `52b31f8955` | `0001` (`C08`) | `20664238` | `a705129b3f45` | 2 | 0.2929 | 无额外框 | 放行 | `pass` |
| `D_U03` | `52b31f8955` | `0002` (`C01`) | `20664239` | `c25966e06664` | 3 | 1.0000 | m=1, cov=1.000, iou=0.648, sh=17/17, med=0.0008, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `D_U03` | `52b31f8955` | `0003` (`C05`) | `20664240` | `6732452618a3` | 3 | 1.0000 | m=1, cov=1.000, iou=0.640, sh=17/17, med=0.0007, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `D_U03` | `52b31f8955` | `0004` (`C04`) | `20664241` | `77f56332ab25` | 3 | 0.9980 | m=1, cov=0.998, iou=0.640, sh=17/17, med=0.0006, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `D_U03` | `52b31f8955` | `0005` (`C03`) | `20664242` | `d20a5310d674` | 2 | 0.2965 | 无额外框 | 放行 | `pass` |
| `D_U03` | `52b31f8955` | `0006` (`C07`) | `20664243` | `859ec0292e9f` | 3 | 0.9997 | m=1, cov=1.000, iou=0.641, sh=17/17, med=0.0004, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `D_U03` | `52b31f8955` | `0007` (`C06`) | `20664244` | `36c15a39a05f` | 3 | 1.0000 | m=1, cov=1.000, iou=0.641, sh=17/17, med=0.0005, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `E_U03` | `34864d5cd2` | `0000` (`C01`) | `20764237` | `2302db6c228b` | 3 | 1.0000 | m=1, cov=1.000, iou=0.638, sh=17/17, med=0.0007, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `E_U03` | `34864d5cd2` | `0001` (`C05`) | `20764238` | `b866d47bfdc1` | 3 | 1.0000 | m=1, cov=1.000, iou=0.645, sh=17/17, med=0.0006, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `E_U03` | `34864d5cd2` | `0002` (`C07`) | `20764239` | `1510e5a14d94` | 3 | 0.9987 | m=1, cov=0.999, iou=0.639, sh=17/17, med=0.0006, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `E_U03` | `34864d5cd2` | `0003` (`C06`) | `20764240` | `23bec9bbcdcb` | 3 | 1.0000 | m=1, cov=1.000, iou=0.632, sh=17/17, med=0.0006, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `E_U03` | `34864d5cd2` | `0004` (`C08`) | `20764241` | `26a2a3d4a9d2` | 3 | 0.9991 | m=1, cov=0.999, iou=0.645, sh=17/17, med=0.0006, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `E_U03` | `34864d5cd2` | `0005` (`C04`) | `20764242` | `d78598364532` | 3 | 0.9997 | m=1, cov=1.000, iou=0.638, sh=17/17, med=0.0008, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `E_U03` | `34864d5cd2` | `0006` (`C02`) | `20764243` | `a9a74d42e024` | 2 | 0.8980 | 无额外框 | 放行 | `pass` |
| `E_U03` | `34864d5cd2` | `0007` (`C03`) | `20764244` | `22bdbf2ed5e1` | 3 | 0.9981 | m=1, cov=0.998, iou=0.649, sh=17/17, med=0.0008, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `C_U03` | `c56e239212` | `0000` (`C06`) | `20564237` | `a3154761bcde` | 3 | 1.0000 | m=1, cov=1.000, iou=0.648, sh=17/17, med=0.0011, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `C_U03` | `c56e239212` | `0001` (`C05`) | `20564238` | `4ec39f78b75f` | 3 | 0.9969 | m=1, cov=0.997, iou=0.646, sh=17/17, med=0.0007, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `C_U03` | `c56e239212` | `0002` (`C04`) | `20564239` | `e40bcfeb6606` | 3 | 1.0000 | m=1, cov=1.000, iou=0.641, sh=17/17, med=0.0005, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `C_U03` | `c56e239212` | `0003` (`C07`) | `20564240` | `a5547d6d3691` | 2 | 0.2941 | 无额外框 | 放行 | `pass` |
| `C_U03` | `c56e239212` | `0004` (`C02`) | `20564241` | `0341e463e7c3` | 3 | 0.9944 | m=1, cov=0.994, iou=0.645, sh=17/17, med=0.0006, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `C_U03` | `c56e239212` | `0005` (`C08`) | `20564242` | `b1dbfc0e5302` | 3 | 0.9991 | m=1, cov=0.999, iou=0.640, sh=17/17, med=0.0008, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `C_U03` | `c56e239212` | `0006` (`C01`) | `20564243` | `537f4aedb0ad` | 3 | 0.9991 | m=1, cov=0.999, iou=0.640, sh=17/17, med=0.0006, close=1.00 | 拦截 | `duplicate_box_cleared` |
| `C_U03` | `c56e239212` | `0007` (`C03`) | `20564244` | `40ae4d4e5aab` | 3 | 0.9993 | m=1, cov=0.999, iou=0.637, sh=17/17, med=0.0007, close=1.00 | 拦截 | `duplicate_box_cleared` |

对应 3 个 bank 路径：
- `D_U03` (`52b31f8955a81338037a50a85098c9dc7b9cef0517e65af10455f4ef369ae5ca`): `人脸手部空间强化学习五组消融-20261220/phase1-run-20261221T0825Z/Rollout数据池/D_脸手联合NFT有保护/U03/attempt-0001/author6_pair_089_6944dc24`
- `E_U03` (`34864d5cd2e593a2bc7a085885eb0dcad2bf7d09d70fb780a84d306c0615b4d4`): `人脸手部空间强化学习五组消融-20261220/phase1-run-20261221T0825Z/Rollout数据池/E_脸手联合NFT无保护/U03/attempt-0001/author6_pair_089_6944dc24`
- `C_U03` (`c56e239212659619b51a459b14341a829ba0d296515eab92f7d1b9bec6b1a422`): `人脸手部空间强化学习五组消融-20261220/phase1-run-20261221T0825Z/Rollout数据池/C_仅手部NFT有保护/U03/attempt-0001/author6_pair_089_6944dc24`

### 6.2 15 组 CDE 全部 44 处 `bbox_outside_prior` 逐框梯度复查证据

| 臂/步 | 任务 | Bank SHA (前10) | 候选 (`cid`) | Seed | 区域 | SDPose 框 (1000) | 框内有效 token | 重算整图优势 (分母) | 原全暴露 | 整图直接梯度 (`旧→新`) | 自身局部权重 |
|---|---|---|---|---|---|---|---:|---:|---|---:|---:|
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0000` (`C02`) | `20664237` | `p1:right_hand` | `[402, 662, 447, 702]` | 12 | `-1.8740` (`0.0804`) | 否(邻域重叠) | 9 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0000` (`C02`) | `20664237` | `p1:face` | `[420, 422, 496, 470]` | 25 | `-1.8740` (`0.0804`) | 是 | 25 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0000` (`C02`) | `20664237` | `p2:left_hand` | `[727, 600, 774, 652]` | 24 | `-1.8740` (`0.0804`) | 是 | 24 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0000` (`C02`) | `20664237` | `p2:right_hand` | `[342, 484, 384, 522]` | 12 | `-1.8740` (`0.0804`) | 是 | 12 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0001` (`C08`) | `20664238` | `p1:left_hand` | `[452, 662, 503, 699]` | 9 | `-0.1174` (`0.0804`) | 是 | 9 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0001` (`C08`) | `20664238` | `p1:right_hand` | `[400, 659, 450, 697]` | 16 | `-0.1174` (`0.0804`) | 是 | 16 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0001` (`C08`) | `20664238` | `p1:face` | `[422, 424, 495, 470]` | 25 | `-0.1174` (`0.0804`) | 是 | 25 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0001` (`C08`) | `20664238` | `p2:left_hand` | `[723, 592, 771, 639]` | 15 | `-0.1174` (`0.0804`) | 是 | 15 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0001` (`C08`) | `20664238` | `p2:right_hand` | `[345, 485, 386, 517]` | 12 | `-0.1174` (`0.0804`) | 是 | 12 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0002` (`C01`) | `20664239` | `p1:right_hand` | `[412, 662, 454, 703]` | 12 | `-0.3932` (`0.0804`) | 否(邻域重叠) | 9 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0002` (`C01`) | `20664239` | `p1:face` | `[420, 421, 496, 469]` | 25 | `-0.3932` (`0.0804`) | 是 | 25 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0002` (`C01`) | `20664239` | `p2:left_hand` | `[735, 586, 776, 635]` | 15 | `-0.3932` (`0.0804`) | 是 | 15 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0002` (`C01`) | `20664239` | `p2:right_hand` | `[344, 482, 384, 524]` | 12 | `-0.3932` (`0.0804`) | 是 | 12 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0003` (`C05`) | `20664240` | `p1:right_hand` | `[415, 669, 448, 709]` | 8 | `-0.1956` (`0.0804`) | 是 | 8 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0003` (`C05`) | `20664240` | `p1:face` | `[420, 422, 497, 470]` | 25 | `-0.1956` (`0.0804`) | 是 | 25 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0003` (`C05`) | `20664240` | `p2:left_hand` | `[727, 595, 775, 645]` | 20 | `-0.1956` (`0.0804`) | 是 | 20 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0003` (`C05`) | `20664240` | `p2:right_hand` | `[342, 482, 379, 524]` | 12 | `-0.1956` (`0.0804`) | 是 | 12 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0004` (`C04`) | `20664241` | `p1:right_hand` | `[413, 664, 457, 705]` | 12 | `-0.6983` (`0.0804`) | 否(邻域重叠) | 9 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0004` (`C04`) | `20664241` | `p1:face` | `[421, 422, 499, 469]` | 25 | `-0.6983` (`0.0804`) | 是 | 25 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0004` (`C04`) | `20664241` | `p2:left_hand` | `[729, 595, 774, 644]` | 15 | `-0.6983` (`0.0804`) | 是 | 15 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0004` (`C04`) | `20664241` | `p2:right_hand` | `[344, 483, 387, 520]` | 12 | `-0.6983` (`0.0804`) | 是 | 12 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0005` (`C03`) | `20664242` | `p1:face` | `[419, 421, 496, 470]` | 30 | `+1.4383` (`0.0804`) | 是 | 30 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0005` (`C03`) | `20664242` | `p2:left_hand` | `[735, 585, 778, 634]` | 15 | `+1.4383` (`0.0804`) | 是 | 15 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0005` (`C03`) | `20664242` | `p2:right_hand` | `[342, 485, 382, 521]` | 12 | `+1.4383` (`0.0804`) | 是 | 12 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0006` (`C07`) | `20664243` | `p1:right_hand` | `[410, 662, 453, 701]` | 12 | `+0.9981` (`0.0804`) | 否(邻域重叠) | 9 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0006` (`C07`) | `20664243` | `p1:face` | `[422, 423, 497, 470]` | 25 | `+0.9981` (`0.0804`) | 是 | 25 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0006` (`C07`) | `20664243` | `p2:left_hand` | `[727, 599, 773, 648]` | 20 | `+0.9981` (`0.0804`) | 是 | 20 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0006` (`C07`) | `20664243` | `p2:right_hand` | `[340, 485, 374, 524]` | 8 | `+0.9981` (`0.0804`) | 是 | 8 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0007` (`C06`) | `20664244` | `p1:right_hand` | `[415, 665, 455, 705]` | 12 | `+0.8421` (`0.0804`) | 否(邻域重叠) | 9 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0007` (`C06`) | `20664244` | `p1:face` | `[420, 421, 496, 468]` | 25 | `+0.8421` (`0.0804`) | 是 | 25 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0007` (`C06`) | `20664244` | `p2:left_hand` | `[730, 590, 774, 638]` | 15 | `+0.8421` (`0.0804`) | 是 | 15 → **0** | 0.0 |
| `D_U03` | `author6_pair_089_6944dc24` | `52b31f8955` | `0007` (`C06`) | `20664244` | `p2:right_hand` | `[339, 481, 381, 525]` | 15 | `+0.8421` (`0.0804`) | 是 | 15 → **0** | 0.0 |
| `E_U03` | `author6_pair_089_6944dc24` | `34864d5cd2` | `0001` (`C05`) | `20764238` | `p1:right_hand` | `[416, 661, 458, 701]` | 15 | `-0.6884` (`0.0691`) | 否(邻域重叠) | 11 → **0** | 0.0 |
| `E_U03` | `author6_pair_089_6944dc24` | `34864d5cd2` | `0002` (`C07`) | `20764239` | `p1:right_hand` | `[414, 659, 456, 700]` | 12 | `-2.2527` (`0.0691`) | 否(邻域重叠) | 9 → **0** | 0.0 |
| `E_U03` | `author6_pair_089_6944dc24` | `34864d5cd2` | `0006` (`C02`) | `20764243` | `p1:right_hand` | `[410, 660, 455, 698]` | 12 | `+0.8902` (`0.0691`) | 否(邻域重叠) | 9 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0002` (`C04`) | `20564239` | `p1:left_hand` | `[442, 664, 490, 701]` | 12 | `+0.3516` (`0.0817`) | 是 | 12 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0002` (`C04`) | `20564239` | `p1:right_hand` | `[394, 657, 440, 696]` | 12 | `+0.3516` (`0.0817`) | 是 | 12 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0003` (`C07`) | `20564240` | `p1:right_hand` | `[419, 665, 464, 706]` | 16 | `+1.0106` (`0.0817`) | 否(邻域重叠) | 10 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0004` (`C02`) | `20564241` | `p1:right_hand` | `[407, 663, 454, 704]` | 12 | `-2.2062` (`0.0817`) | 否(邻域重叠) | 9 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0005` (`C08`) | `20564242` | `p1:left_hand` | `[457, 664, 504, 702]` | 12 | `-0.9812` (`0.0817`) | 是 | 12 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0005` (`C08`) | `20564242` | `p1:right_hand` | `[413, 662, 459, 703]` | 12 | `-0.9812` (`0.0817`) | 是 | 12 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0006` (`C01`) | `20564243` | `p1:left_hand` | `[456, 662, 503, 698]` | 9 | `+0.6564` (`0.0817`) | 是 | 9 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0006` (`C01`) | `20564243` | `p1:right_hand` | `[411, 661, 457, 698]` | 12 | `+0.6564` (`0.0817`) | 是 | 12 → **0** | 0.0 |
| `C_U03` | `author6_pair_089_6944dc24` | `c56e239212` | `0007` (`C03`) | `20564244` | `p1:right_hand` | `[420, 666, 458, 707]` | 8 | `+0.5405` (`0.0817`) | 否(邻域重叠) | 4 → **0** | 0.0 |

## 7. 可复跑验收命令

```powershell
# 1. 派工单指定基线测试 + 新增修复契约测试（141 passed, 2 skipped [CUDA]）
python -B -m pytest -p no:cacheprovider -q -rs tests/test_nft_training_contracts.py tests/test_nft_rectification_gates.py tests/test_semantic_rl_edit_nft.py tests/test_semantic_rl_nft_regions.py tests/test_semantic_rl_nft_schedule.py tests/test_face_hand_phase1.py tests/test_semantic_rl_anatomy_gate.py tests/test_spatial_nft_repair_contracts.py

# 2. 受影响的评分、区域、恢复与编排回归测试（108 passed, 1 skipped [CUDA]）
python -B -m pytest -p no:cacheprovider -q -rs tests/test_semantic_rl_regions.py tests/test_semantic_rl_rewards.py tests/test_semantic_rl_face_hand_judge.py tests/test_face_hand_orchestrator.py tests/test_semantic_rl_credit_safety.py tests/test_semantic_rl_local_signals.py tests/test_semantic_rl_spatial_loss.py tests/test_semantic_rl_spatial_rollout.py tests/test_semantic_rl_checkpoint.py tests/test_semantic_rl_ablation_config.py tests/test_semantic_rl_group_reward.py tests/test_semantic_rl_strict_spatial.py

# 3. 原历史只读审计（保留原默认行为）+ 完整离线修复验收与逐手对照审计
python -B scripts/audit/audit_hand_spatial_nft.py --sg
python -X utf8 -B scripts/audit/audit_spatial_nft_repairs.py --summary-only

# 4. 统一入口预检与干跑（TEMPLATE_ONLY，0 外发、0 采样、0 更新）
python -B scripts/train/run_diffusion_nft.py preflight
python -B scripts/train/run_diffusion_nft.py dry-run
```
