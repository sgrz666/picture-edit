# Spatial DiffusionNFT 重新校准、D 组单次更新与对照评测验收报告

2026-12-31 · 依据 [重新校准与 D 组单次更新对照评测派工单](Spatial_DiffusionNFT重新校准与D组单次更新对照评测派工单_20261229.md)（提交 `93dc3a5f`），基于基线快照 `5dcdfee38fe69d1ff94cbfcd03b2aa517b7f5254` 在服务器 `sg`（RTX 6000D 89 GB，GPU 1）完成阶段 01–04 全流程执行、证据落盘与离线核验。未进入 U02、未启动正式六组训练、未发布权重、未触碰独立 `test` 图像。

## 结论摘要（供指挥复审）

| 验收维度 | 结论 | 核心证据 |
|---|---|---|
| **D 组单次更新（U01）是否接受** | **接受（`accepted=true`, `step=1`）** | `author4_pair_368_643a71f7`（seed `2026122932`）：`loss=0.373726`、`grad_norm=0.0703125`、`delta_l2=0.074539`、`readback_bit_exact=true`、`reference_unchanged=true`；8/32 速度审计全部远低于上限；隔离权重 `production_eligible=false` |
| **手部奖励信号是否进入更新** | **通过（手部与交互梯度主导）** | `p1:right_hand` 梯度范数 `0.037429`、`p1_p2:interaction` `0.019641`、`p2:left_hand` `0.014260`、`p2:right_hand` `0.002404`（4 个活跃局部槽位范数和 `0.073734`，抵消率 `9.73%`），显著大于 `global` `0.006387`；`p1:left_hand`（6/8 `occluded_normal`）与双脸低方差区均由 `pre_eligibility_union_v1` 完整保留隔绝整图梯度 |
| **四项防退步量化门禁** | **4/4 全部通过（`failures=[]`）** | `validation_20` 与 `regression_4` 分别对 `parent`（Step 16）与 `sft`（Stage 4）四项比较全部通过，覆盖率无下降、人数正确率均保持 `1.000`；但近景 `hands_placement`（`-0.0050` vs parent / `-0.0085` vs SFT）与 `hands_gesture`（`-0.0040` / `-0.0047`）均值略负，主要由 `author5_pair_181_65c5eb6a` 单例出现 1 处候选手漏检引起；**通过防退步检查不证明畸形减少** |
| **独立逐手盲评是否支持改善** | **盲评未完成** | 已在服务器交付完整匿名盲评包（`261` 条手部待标记录 + `18` 条交互待标记录，逐对随机打乱 `CAND_A/B/C`，私钥独立隔离保存，附解盲汇总脚本）；本报告严格不以执行者自评或训练评委替代独立审阅者 |
| **检查点状态区分** | `approved_checkpoint` = `last_checkpoint` = `checkpoint_u01_isolated` | `production_eligible=false`；仅代表单组 1 次更新、单一评测 seed（`20261214`）的初步证据，无同条件旧规则更新对照 |

---

## 1. 阶段 01：输入冻结、代码快照、血缘与环境核验

- **服务器实验根目录（`$RUN`）**：`sg:/data/shangguanrz/pic-edit-experiments/RL/双人空间奖励重新校准与D组单次更新对照-20261229T1432Z`
- **干净代码快照**：自 Git `5dcdfee38fe69d1ff94cbfcd03b2aa517b7f5254` 以 `git archive` 导出 `configs/`、`conftest.py`、`scripts/`、`src/`、`tests/` 经 `scp` 投递至 `$RUN/input/snapshot_5dcdfee3.tar.gz`（SHA256 `4cf73cb5262381680d06d2230be8e65f43b0030b16e5f4d05325ee752c6ca2a9`），解压于 `$RUN/snapshot` 并全程从快照根运行。核对本地 `5dcdfee3..HEAD` 仅含派工单提交与无关 `human100` 提交，`src/`、`scripts/`、`configs/`、`tests/` 零差异。
- **硬件与环境**：NVIDIA RTX 6000D（89.17 GB，GPU 1）；训练解释器 `/home/shangguanrz/nihaochen/envs/qwen21/bin/python`（PyTorch `2.8.0+cu128`）；SDPose 评测解释器 `/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python`（`SDPose-Wholebody` + `YOLO11x`、`order=geometry`、`conf>=0.30`，代码 SHA `8f7a11572dea…`；SCRFD `5838f7fe0536…`；glintr100 `4ab1d6435d63…`）。服务器直连 Google API 超时，全程按既有脚本参数显式启用 `--use-mihomo-proxy`。
- **实验配置与评分签名**：`$RUN/input/联合D组.json`（文件 SHA256 `d81ede007be3d04c53b2427a98168d6dea0b0ab3e32868df51eb6ad713ccf58c`）显式启用 `count_dispute_policy="duplicate_box_review_v2"` 与 `reservation_policy="pre_eligibility_union_v1"`，`config.signature()` = `790d92cce7abaec9eeb5a026fd75e668a2272fbdfc99d309e913d7597fb1ced4`，`scorer_signature` schema = `gemini_nft_scorer_v4`，`signature_sha256` = **`2efd581d1f587b5281490182639799f2eb37bab57a23fa07a720ed6a0784f6fe`**（与派工单锁定值完全一致）。
- **预检与测试**：`preflight` 返回 `TEMPLATE_ONLY`；`dry-run --arm D` 外发/采样/更新均为 `0`；本地基线 + 回归测试保持 `251 passed, 3 skipped`；服务器 GPU 1 `pytest`（`test_semantic_rl_edit_nft.py`、`test_semantic_rl_checkpoint.py`、`test_spatial_nft_repair_contracts.py`）`33 passed, 2 skipped`（含 CUDA RNG 流实跑通过）。

### 1.1 锁定输入、基座与四级 LoRA 血缘核验清单

| 角色 | 路径 / 标识 | 实测 SHA256 | 核验说明 |
|---|---|---|---|
| Qwen-Image-2.1 基座清单 | `base.sha256`（24/24 文件逐一重算，106.9s） | `12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139` | `verify_base_manifest` 24/24 通过 |
| Stage 2 Spatial Step 2 | `stage2-spatial-20261211T124345Z/checkpoint-000002` | `cae146aebe6b9e040c2a2fc700d8b34a26e22234863b1a4de6f325667c326d5f` | `seeded_lora` seed=42，commit `7a038822…` |
| Stage 4 SFT-B Step 5 | `stage4-sft-b-20261211T133025Z/checkpoint-000005` | `090c7c4d44fe3c849f7354fb72204fce33ec1080ee653b6a0c65ea5ab00695d3` | 继承 Stage 2，commit `14ff5077…`，张量 `650676aa…` |
| Stage 5 Joint Step 3 | `stage5-joint-20261211T135911Z/checkpoint-000003` | `fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0` | 继承 Stage 4，commit `7f6b632a…`，张量 `986969c7…` |
| 语义 RL Step 16（训练父） | `gpu1-forty-helium-r15-20261219T1030Z/to-16/checkpoint-000016` | `010651a26fc60bd0e6dcd4b95dbf883b45a5177800273f8816b8d595344ff388` | 直接父 Step 15（`65799588…`），初始化边 Stage 5，commit `cce995f8…`，张量 `5fb12afc…`；分支无更新 checkpoint |
| `agy` 二进制 | `$H/bin/agy` (`1.5.30`) | `54665b3dac7445b08a0c2807e6db12de03ff5872e3d3adb59f8a0a8b1ead9c78` | 仅 `gemini-helium-high@agy-1.5.30` |
| 数据池 / 划分锁 | `pool.json` / `splits.lock.json` | `2073635bb6d3…` / `f7cf57536d6e…` | 近景 20 清单摘要 `e496537b…`，回归 4 清单摘要 `3eebb2d7…` |
| 统一验证门禁锁 | `validation_gate_lock.json` | `0cf7b5da3a95dda4f32d72a353e85bc06c791cda5d9124d073562a65434f4346` | 4 份校准计划与 D 组预检/执行完全一致 |

- **数据隔离核验**：5 对训练样本共 `10` 个不同源图/目标图 RGB SHA，与 `validation`（20 对）、`regression`（4 对）、`test`（20 对，仅用 ID 与元数据排除，未读取任何图像）、旧五臂主运行 12 个唯一 bank、上轮 2 对校准及任务 715 零交叉；五对具体 manifest SHA 均与派工单前 12 位一致。

---

## 2. 阶段 02：四组重新校准与 1,280 个速度偏移测量

4 份校准计划（`校准计划1..4/collection_plan.json`）均锁定同一初始 Old 策略 `c6a003aeddc42c26be8ffd7bf59a911fa1ae5821f6ba97a452f6526dd6d5ea24`、同一评分签名 `2efd581d1f58…` 与同一验证锁 `0cf7b5da3a95…`。

### 2.1 四组校准采集引用与异常记录

| 组别 | `pair_id` | Seed 区间 | 采集目录 | Bank SHA256 | 读图 | 耗时 | 消耗 Token | 局部活跃 / 手部活跃 | `v2` 人数复核与备注 |
|---|---|---|---|---|---|---:|---:|---:|---|
| 校准 1 | `pair_379_680ce28c` | `2026122900–07` | `校准采集1` | `a8da0bf3198f1ee3657c8e0451a614f48761fb583eba99691debaf2f39b3cf62` | 20/20 | 2,046s | 91,396 | 19 / 13 | `C06`（seed `2026122901`）标 `pending_review` 并写入 `pending_count_candidates` |
| 校准 2（中断现场） | `author7_pair_014_6a1555d9` | `2026122908–15` | `校准采集2`（只读保留） | 未提交 | 尝试 1: 20/20 | 2,436s | 97,802 | — | 尝试 1 因 `C06.p1:left_hand` 冲突（`partially_visible` + `normal_occlusion`）拒收；尝试 2 触发 `visual_quota_exit_3`（0 tok）硬停 |
| 校准 2（恢复后验收） | `author7_pair_014_6a1555d9` | `2026122908–15` | `校准采集2_重试1` | `08b289eda20f1670da163b4f3b4d81b96cff0b1ff2c0def3c4dc1ccd6df04668` | 20/20 | 1,659s | 201,850 | 23 / 23 | 额度恢复后于新目录重跑，一次通过，0 重试/0 修复 |
| 校准 3（交互） | `author4_pair_661_645a2c01` | `2026122916–23` | `校准采集3` | `e586bf4aa05a5a84774316de0d0671608500d3b6c662f719e5ee78280042e777` | 20/20 | ~1,600s | 155,652 | 22 / 22 | 一次通过，0 重试/0 修复 |
| 校准 4（大手近景） | `author5_pair_112_66854af8` | `2026122924–31` | `校准采集4` | `33f80039b6be4f345fcf2f247ddb3769c6840dec69de8f1309884a38f38fc064` | 20/20 | 1,577s | 97,595 | 40 / 24 | 一次通过，0 重试/0 修复 |

### 2.2 逐位置速度校准结果（`逐位置速度校准.json`）

- **汇总输入**：`$RUN/input/四组校准记录.json`（SHA256 `3328ebac3afad80b253cbf55ca8786f92f199e467363e73f185c501f81d9e7ad`）；`calibrate-limits` 耗时 `12,899s`，排除 U01 样本 `author4_pair_368_643a71f7` 及全部留出/测试 ID。
- **校准校验**：`schema = nft_velocity_calibration_v2`，`source_split = train_only`，`source = verified_gemini_ode_banks`，`external_calls = 0`，`committed_updates = 0`（四次单组试算后全部回滚至冻结父权重 `5fb12afc…`，Adam 清空）。
- **文件与内部摘要**：文件 SHA256 = `860f399d051c92a805a5e93c91683704c60c4310c881a435513a2a208dc66479`；内部 `calibration_sha256` = **`467c7652dad3c87a1c28f9412697e0e2a0df928111fe9ae95665c8afedbc94b5`**。
- **测量分布**：位置 `0–39` 每处恰有 `32` 个实测值，合计 **`1,280` 个**；逐位置满足 `max(3 × P95, 2 × max_observed, 1e-6)`，无占位常量或非有限值。上限最小值 `1.1643e-4`（pos 11），中位值 `1.8305e-4`（pos 28），最大值 `3.6017e-3`（pos 0）；完整 40 位置数值存盘于 `$RUN/逐位置速度校准.json`。代表位置摘录：

| 位置 | `n` | `P95` | `max_observed` | 校准上限 (`limit`) |
|---:|---:|---:|---:|---:|
| 0 | 32 | `1.200560e-3` | `1.242327e-3` | `3.601681e-3` |
| 1 | 32 | `6.857543e-4` | `7.887894e-4` | `2.057263e-3` |
| 5 | 32 | `6.783330e-5` | `8.777864e-5` | `2.034999e-4` |
| 11（最低） | 32 | `3.881154e-5` | `4.495273e-5` | `1.164346e-4` |
| 20 | 32 | `4.410398e-5` | `4.670645e-5` | `1.323119e-4` |
| 28（中位） | 32 | `6.101516e-5` | `6.407848e-5` | `1.830455e-4` |
| 35 | 32 | `1.041125e-4` | `1.151082e-4` | `3.123376e-4` |
| 39 | 32 | `1.820879e-4` | `1.876189e-4` | `5.462638e-4` |

---

## 3. 阶段 03：D 组 `1×8×4×1` 真实单次更新证据

- **预检锁**：`$RUN/D组预检/acceptance_manifest.json`（文件 SHA256 `60a3ff347214b0f0aee4a5f784b8505f3298716124f8f4461c65dcfcf7768c2f`，`matrix_sha256` = `21225436351e5bdd354cc33f8616cd93804fcc66e65b1dcec6ae5969862089c2`，`production_eligible=false`）。
- **执行与更新回执**：样本 `author4_pair_368_643a71f7`（seed `2026122932–39`，条件摘要 `5a511bf7bc77…`），1 次视觉组评（读图 `20/20`，`97,279` tokens，0 数值修复）、8 条新 ODE 轨迹、**32 次反传**、1 次 Adam 提议；总耗时 `4,351.97s`，显存峰值分配 `36.006 GB` / 保留 `39.934 GB`；`acceptance.sqlite` 记录 `ledger=1`。
- **更新接受与权重回读**：`accepted=true`、`step=1`、`loss=0.373726`（有限）、`gradient_norm=0.0703125`、`delta_l2=0.074539`、`reference_unchanged=true`（仍为 `5fb12afc…`）、`lora_changed=true`、`readback_bit_exact=true`、`production_eligible=false`。
  - **新权重路径**：`$RUN/D组单次更新与三组评测/checkpoint_u01_isolated/pytorch_lora_weights.safetensors`
  - **文件 SHA256**：`f74e23097dd9d362ed5e315e16a06e6311a700467fa195b76ea43434de4412e1`
  - **张量摘要**：`cd6c030218a44b36538561e0661cbc073dd47f73b6ba317ea589ba28b5e69f5b`
  - **提交摘要**：`b8a0ee532459ac02b19aa1a65ddec82f5e4ff49eed697e04987f25c9cee4c65d`

### 3.1 逐候选速度偏移审计（实际审计 8/32，每候选审计 1 个预选位置）

| 候选 Seed | 采样 4 位置 | 实际审计位置 | 实测速度 MSE | 校准上限 | 占比 | 结果 |
|---:|---|---:|---:|---:|---:|---|
| `2026122932` | `[37, 22, 2, 13]` | 37 | `8.2558e-5` | `4.4236e-4` | 18.7% | 通过 |
| `2026122933` | `[29, 8, 35, 15]` | 29 | `4.4641e-5` | `2.0268e-4` | 22.0% | 通过 |
| `2026122934` | `[38, 11, 27, 7]` | 38 | `1.1072e-4` | `5.8125e-4` | 19.0% | 通过 |
| `2026122935` | `[20, 8, 31, 16]` | 20 | `2.9709e-5` | `1.3231e-4` | 22.5% | 通过 |
| `2026122936` | `[26, 16, 32, 2]` | 26 | `4.4772e-5` | `1.6816e-4` | 26.6% | 通过 |
| `2026122937` | `[12, 26, 30, 9]` | 12 | `3.6561e-5` | `1.2756e-4` | 28.7% | 通过 |
| `2026122938` | `[28, 33, 19, 2]` | 28 | `4.8117e-5` | `1.8305e-4` | 26.3% | 通过 |
| `2026122939` | `[39, 2, 13, 20]` | 39 | `8.0535e-5` | `5.4626e-4` | 14.7% | 通过 |

### 3.2 手部、脸部、交互、整图与参考项梯度分解及保留区抽查

| 通道 / 槽位 | 资格状态（8 候选） | 拓扑观测 / 方差 | 活跃数 (正/负) | 实际权重 | LoRA 梯度范数 | 说明 |
|---|---|---|---:|---:|---:|---|
| `p1:left_hand` | 6 `occluded_normal`, 2 `candidate_geometry` | 0 / 无（`valid=2<4`） | 0 (0/0) | `0.00` | `0.000000` | 8/8 由 `pre_eligibility_union_v1` 纳入保留区（40–60 token/张），隔绝整图梯度 |
| `p1:right_hand` | 8 `candidate_geometry` | 8 / **有效** (`[2,3,4,3,4,4,1,4]`) | 7 (5/2) | `0.40` (cand3 `0.00`) | **`0.037429`** | cand 3 与 `p1_p2:interaction` 重叠反号触发冲突中和 |
| `p2:left_hand` | 8 `candidate_geometry` | 8 / **有效** (`[2,3,4,3,2,4,1,3]`) | 8 (5/3) | `0.20` (cand3 `0.40`) | **`0.014260`** | 与 `p1:right_hand` 梯度余弦 `+0.7425`，与交互 `+0.8981` |
| `p2:right_hand` | 8 `candidate_geometry` | 8 / 恒定 (`[4]*8`) | 8 (7/1) | `0.20` (cand3 `0.40`) | **`0.002404`** | 非拓扑项提供方差 (`std=0.30`)，梯度方向与左手/交互略反向 |
| `p1_p2:interaction` | 8 `candidate_geometry`（有真实接触证据） | 接触分 8/8 有效（`C07` 检出 `merged_hands`） | 8 (5/3) | `0.20` | **`0.019641`** | 与 `p1:right_hand` 余弦 `+0.9076`、与 `p2:left_hand` `+0.8981` |
| `p1:face` / `p2:face` | 各 8 `candidate_geometry` | —（低方差 `std=0.0121 / 0.0083 < 0.05`） | 0 / 0 | `0.00` | `0.000000` | 全部 8 张双脸 210–225 token 纳入保留区，无整图泄漏 |
| `global`（整图外区） | 保留区外覆盖 `88.47%` | — | — | `global_share=0.35` | `0.006387` | 远低于局部手部/交互梯度范数 |
| `reference`（参考项） | `ref == current` 初始点 | — | — | `1e-4` | `0.000000` | 初始步 `v - ref = 0` |

- **人数判定与保留区核查**：本组 8 张候选人数争议 `0` 处、`pending_count_guard` 截断 `0` 处（未触发）；`anomaly_guard=False`（符合 D 臂配方）。保留区平均覆盖 `11.53%`（`all_canvas_reserved_candidates=0`，全组相对活跃局部并集多保护 `3,534` 个低方差/遮挡脸手 token，其中预资格保留区新增 `25` 个遮挡手 token），冲突 token 率 `0.181%`，受保护冲突 token 率 `0.144%`，4 个活跃局部槽位总梯度抵消率仅 `9.73%`。

---

## 4. 阶段 04：三组固定条件对照评测与独立逐手盲评

`eval_validation_20`（20 对 × 3 = 60 张）与 `eval_regression_4`（4 对 × 3 = 12 张）均已核验：`eval_seed=20261214`、`steps=40`（ODE）、`judge_applied=False`；三组 LoRA 实盘 SHA 分别为 `parent=010651a2…`、`sft=090c7c4d…`、`arm_d_u01=f74e2309…`；每对三组 `fairness`（条件、初始噪声、时间表）严格一致，全部 72 张有效裁图与 72 张画布图 SHA 逐一校验一致。

### 4.1 四项防退步量化对照汇总（`validation_20` 与 `regression_4` 分别对 `parent` 与 `sft`）

#### A. 20 对近景验证集（`validation_20`，门限：身份/背景/姿态/手位置/手势最大降幅 `0.03`，人数 `0.05`）

| 指标（越高越好） | 共同可测 (基线/U01) | U01 均值 | U01 − Parent（均值 / W-T-L / 最差案例） | U01 − SFT（均值 / W-T-L / 最差案例） | 门禁 |
|---|---:|---:|---|---|---|
| `identity_cosine` | 20/20 (20/20) | `0.708825` | `-0.000186` · 12/0/8 · `pair_482` (`-0.0079`) | `+0.000851` · 11/0/9 · `pair_802` (`-0.0154`) | ✅ 双过 |
| `background` (Source A) | 20/20 (20/20) | `0.421903` | `-0.000159` · 9/0/11 · `pair_469` (`-0.0043`) | `-0.000332` · 9/0/11 · `pair_469` (`-0.0028`) | ✅ 双过 |
| `pose_oks` | 20/20 (20/20) | `0.873538` | `+0.000479` · 9/0/11 · `pair_181` (`-0.0115`) | `+0.003014` · 9/0/11 · `pair_181` (`-0.0128`) | ✅ 双过 |
| `hands_placement` | 20/20 (20/20) | `0.783195` | `-0.005034` · 10/0/10 · `pair_181` (`-0.1185`) | `-0.008547` · 5/0/15 · `pair_181` (`-0.1284`) | ✅ 双过 |
| `hands_gesture` | 20/20 (20/20) | `0.553949` | `-0.004035` · 7/0/13 · `pair_181` (`-0.0614`) | `-0.004682` · 8/0/12 · `pair_181` (`-0.0456`) | ✅ 双过 |
| `person_count` | 20/20 (20/20) | `1.000000` | `+0.000000` · 0/20/0 · 无下降 | `+0.000000` · 0/20/0 · 无下降 | ✅ 双过 |

> 辅助手部诊断（`validation_20`）：`target_hand_structure` 为 SFT `0.6271` (16/20) / Parent `0.6333` (16/20) / U01 `0.6235` (17/20)；`hand_plausibility` 为 SFT `0.6067` (10/20) / Parent `0.6033` (10/20) / U01 `0.5967` (10/20)。最差案例 `author5_pair_181_65c5eb6a` 在 U01 上出现 `1` 处手部漏检（`candidate_misses=1`，Parent 与 SFT 为 `0`），使 `hands_placement` 由 `0.7975` 降至 `0.6790`、`hands_gesture` 由 `0.4279` 降至 `0.3665`，贡献了近景手部均值微降的主要部分。

#### B. 4 对历史回归集（`regression_4`，门限：身份/背景/姿态/手位置/手势最大降幅 `0.04`，人数 `0.05`）

| 指标（越高越好） | 共同可测 (基线/U01) | U01 均值 | U01 − Parent（均值 / W-T-L / 最差案例） | U01 − SFT（均值 / W-T-L / 最差案例） | 门禁 |
|---|---:|---:|---|---|---|
| `identity_cosine` | 3/4 (3/3) | `0.228255` | `-0.008682` · 2/0/1 · `vpair_1375` (`-0.0315`) | `+0.005637` · 2/0/1 · `vpair_1211` (`-0.0004`) | ✅ 双过 |
| `background` (Source A) | 4/4 (4/4) | `0.478217` | `-0.000083` · 2/0/2 · `vpair_1211` (`-0.0010`) | `+0.000369` · 2/0/2 · `vpair_1375` (`-0.0010`) | ✅ 双过 |
| `pose_oks` | 4/4 (4/4) | `0.980736` | `+0.000325` · 4/0/0 · 全胜 | `+0.000030` · 3/0/1 · `vpair_1211` (`-0.0001`) | ✅ 双过 |
| `hands_placement` | 4/4 (4/4) | `0.954574` | `-0.000030` · 3/0/1 · `vpair_1291` (`-0.0009`) | `-0.000329` · 1/0/3 · `vpair_1211` (`-0.0006`) | ✅ 双过 |
| `hands_gesture` | 4/4 (4/4) | `0.443249` | `+0.000158` · 2/0/2 · `vpair_1375` (`-0.0072`) | `+0.000571` · 2/0/2 · `vpair_1211` (`-0.0073`) | ✅ 双过 |
| `person_count` | 4/4 (4/4) | `1.000000` | `+0.000000` · 0/4/0 · 无下降 | `+0.000000` · 0/4/0 · 无下降 | ✅ 双过 |

### 4.2 完整可视化对照板（服务器路径）

所有整图对照板均按 `源图 A | 目标 GT 原图 B（仅展示，不参与生成与评分）| 实际目标骨架（生成+姿态评分）| SFT | Parent Step16 | Arm D U01` 六列排列，后附同尺度手部局部裁图对照板：

- **近景 20 对**：`$RUN/report/visual_comparison/validation_20/validation_20_6col_board_01..04.png`（4 张整图板）+ `validation_20_hand_crops_01..06.png`（6 张手部裁图板，覆盖全部 72 个目标手位）。
- **回归 4 对**：`$RUN/report/visual_comparison/regression_4/regression_4_6col_board_01.png`（1 张整图板）+ `regression_4_hand_crops_01..02.png`（2 张手部裁图板，覆盖全部 15 个目标手位）。
- **D 组 U01 训练 8 候选**：`$RUN/D组单次更新与三组评测/visual_review/task4_8candidates_4col_board.png` + `face_roi_board.png` + `hand_roi_board.png`。

### 4.3 独立逐手匿名盲评包（状态：**盲评未完成**）

按派工单第 04 节规定，独立盲评必须由未看过组名、训练分与评测结果的独立审阅者完成，执行 Agent 不得自评也不得用训练评委替代。现已交付完备匿名材料包与独立私钥：

- **匿名材料目录**（不含任何组名、训练分或评测分）：`$RUN/report/blind_hand_review/`
  - 目标 `build_anchors` 冻结手位：近景 `72` 手位（`216` 条）+ 回归 `15` 手位（`45` 条）= **`261` 条待标手部记录**；另有交互框近景 `5` 对（`15` 条）+ 回归 `1` 对（`3` 条）= **`18` 条待标双手交互记录**（与池内 `measurable_hands` 近景合计 `48`、回归 `0` 及评测 `Hands42` 覆盖 `72` / `15` 分别统计）。
  - 空评分模板：`blind_hand_rating_template.csv`（SHA256 `d5699a469412…`）、`blind_hand_rating_template.json`（`30c35922cac3…`）、`blind_interaction_rating_template.csv`（`1eafa42f2b23…`）、`blind_interaction_rating_template.json`（`b4bc5a5c4db6…`），配合 `full_images/`、`hand_crops/`（已按 `valid_rect` 校正偏移）、`interaction_crops/` 与 `instructions.md`。
- **独立私钥与解盲脚本**：私钥单存于 `$RUN/report/blind_hand_review_private_key/blind_key.json`（SHA256 `804c378d5fd6ebfff596fb34b2518828a879bf483243b2de722847333e9703af`，不入 Git）；独立审阅者填表并冻结 SHA256 后，运行 `$RUN/scripts/unblind_and_summarize.py <已填评分表> <blind_key.json> <输出汇总.json>` 自动完成校验、解盲与覆盖率检查。

---

## 5. 费用账单、异常清单与可复跑命令

### 5.1 合并账单汇总（上限 `30,000,000` tokens）

| 阶段 / 组别 | 视觉调用（成功/失败） | 数值修复 | 消耗 Token | 备注 |
|---|---:|---:|---:|---|
| 校准 1 (`pair_379_680ce28c`) | 1 / 0 | 0 | `91,396` | 验收封存 |
| 校准 2 中断现场 (`校准采集2`) | 0 / 2 | 0 | `97,802` | 尝试 1 校验拒收（`C06.p1:left_hand`）；尝试 2 `visual_quota_exit_3`（0 tok）硬停 |
| 校准 2 恢复后 (`校准采集2_重试1`) | 1 / 0 | 0 | `201,850` | 验收封存 |
| 校准 3 (`author4_pair_661_645a2c01`) | 1 / 0 | 0 | `155,652` | 验收封存 |
| 校准 4 (`author5_pair_112_66854af8`) | 1 / 0 | 0 | `97,595` | 验收封存 |
| D 组 U01 (`author4_pair_368_643a71f7`) | 1 / 0 | 0 | `97,279` | 验收并接受 1 次 Adam 更新 |
| 校准计算 + 72 张三组对照评测 + 盲评包 | 0 / 0 | 0 | `0` | 零外部调用 |
| **全轮总计** | **5 成功 / 2 失败** | **0** | **`741,574`** | **保留优化器更新 `1` 次；无超预算** |

### 5.2 失败与异常清单

1. **校准 2 首次配额硬停**（`$RUN/校准采集2`，保留原始现场未覆盖）：尝试 1 因 `ValueError: C06.p1:left_hand: normal occlusion and visibility must agree` 被严格校验拒收；尝试 2 触发 `visual_quota_exit_3` 立即停机汇报，待用户补充额度后于新目录 `校准采集2_重试1` 完成并通过验收。
2. **近景 `author5_pair_181_65c5eb6a` 单例手漏检**：U01 出现 `candidate_misses=1`（Parent/SFT 为 `0`），虽未触发任何门禁失败，建议指挥在 6 列对照板 `validation_20_6col_board_03.png` 与手部裁图板中重点目视复核。

### 5.3 服务器可复跑入口脚本（全部归档于 `$RUN/scripts/`）

- 阶段 01 核验：`bash $RUN/scripts/run_stage01.sh`
- 阶段 02 计划与采集：`bash $RUN/scripts/run_stage02_plans.sh`；`bash $RUN/scripts/collect_cal_group.sh <0..3> <输出目录名> <日志标签>`；`bash $RUN/scripts/run_stage02_calibrate.sh`
- 阶段 03 预检与执行：`bash $RUN/scripts/run_stage03_prepare.sh`；`bash $RUN/scripts/run_stage03_execute.sh`
- 阶段 04 审计与盲评解盲：`python -B $RUN/scripts/stage04_audit_and_blind_pack.py "$RUN"`；`python -B $RUN/scripts/unblind_and_summarize.py <已填评分表> "$RUN/report/blind_hand_review_private_key/blind_key.json" <解盲汇总.json>`
