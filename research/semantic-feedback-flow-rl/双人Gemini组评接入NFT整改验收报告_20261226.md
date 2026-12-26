# 双人 Gemini 组评接入 DiffusionNFT 与 Spatial NFT 整改验收报告

- **日期**：2026-12-26
- **整改依据**：[`docs/双人Gemini组评接入DiffusionNFT与SpatialNFT整改清单_20261226.md`](../../docs/双人Gemini组评接入DiffusionNFT与SpatialNFT整改清单_20261226.md)（基线提交 `4d42baa3` / 清单提交 `c7eceaf7`）
- **执行边界声明**：严格限于代码整改、离线回放与故障注入、六组干跑、训练侧速度偏移校准，以及授权范围内的 **D 组单组真实闭环验收（`1 Prompt × 8 候选 × 40 步 ODE × 4 分层位置 × 1 次隔离更新`）**。**未启动正式训练、未批量运行 A–F、未执行第二次优化器更新、未发布或替换任何生产权重、未改写历史实验目录与 `sg:/home/shangguanrz/project/pic-edit` 主目录**。所有图片、轨迹、权重与缓存仅保留在服务器 `/data/shangguanrz/` 隔离目录，不进入 Git。

---

## 一、四项整改与 21 个检查项总览

| 任务 | 核心检查项 | 验证性质 | 结论 | 关键证据 |
|---|---|---|---|---|
| **1. Gemini 真实评分接入三路 NFT** | 1.1 `_make_group` 分离生成与评分，`score_generated_group` 接入 `EditNFT._collect`，仅解码本次 Old 终态且禁止改写 latent | 单元 + 真实 7B | **通过** | `spatial_rl.py`、`nft_scoring.py`、`test_nft_rectification_gates.py` |
| | 1.2 沿用 `configs/semantic_feedback_rl_face_hand.yaml` 与 `GroupRewardJudge`，锁定模型/agy 版本与 SHA/协议/20 图读取，GT 不进评分 | 历史回放 + 真实 Gemini | **通过** | `agy-1.5.30` SHA `54665b3d...`，`required_reads = 20/20` |
| | 1.3 复用匿名映射、SDPose-Wholebody+YOLO11x、SCRFD+glintr100、Source A 背景、`compile_credit`，逐候选全量绑定 | 历史回放 + 真实 Gemini | **通过** | `8/8` 候选一一绑定 condition/Old/seed/cid/轨迹/图像 SHA |
| | 1.4 单份合格回包派生 Global / Spatial / Joint 三路输入，明确整图公式、缺失规则与保护区隔离 | 单元 + 历史回放 + 真实 Gemini | **通过** | `formula_sha256 = 02c3c96b...`，`outside = valid * ~reserved` |
| | 1.5 历史组 `author4_pair_180_67f26705` 只读复算验收（先验 bank SHA、不把现成优势当输入、C06 核对、乱序不变） | **历史只读回放（sg）** | **通过** | `bank_sha = 36a19232...`，`max_abs_diff = 0.0`（≤ `1e-4`），`C06→0007` 误差 `0.0`，乱序还原一致 |
| | 1.6 `1/4/10` 时间位置单组仅消费 1 份评分；5 类故障注入（漏读、重 seed、换 SHA、缺回包、SDPose 异常）拦截并单列计费 | 单元测试（可控故障） | **通过** | `test_nft_rectification_gates.py` 全部拦截，失败不转零分 |
| **2. 受控训练入口与六组配置校验** | 2.1 受版本控制入口 `scripts/train/run_diffusion_nft.py`，默认只读 `preflight`，正式路径显式授权，仅用测试替身验调度 | CLI 实测 + 单元 | **通过** | `preflight`、`dry-run`、`formal-run --test-double` 全部通过 |
| | 2.2 修复 `validate_ablation_matrix`：规范化重算摘要、独立锁核对、区分文件 SHA/张量摘要/提交标记/Old 版本 | 单元测试 + 实机绑定 | **通过** | `nft_ablation.py`，`verify_runtime_binding` 实机通过 |
| | 2.3 按组名强校验 A–F 算法、采样器、校准类型与开关；A（SDE+KL）与 B–F（ODE+速度上限）隔离不混用轨迹 | 单元 + 干跑 | **通过** | `B_vs_C`、`C_vs_D`、`D_vs_E`、`D_vs_F` 单变量校验通过 |
| | 2.4 外层/内层/运行时三方一致；正式 `640/臂`（总 `3,840`）、`256` 组合/步；单组验收另签 `1×8×4×1` | 单元 + 干跑 + 实机 | **通过** | `SINGLE_GROUP_SCHEMA` 与 `FORMAL_SCHEMA` 隔离 |
| | 2.5 六组分别干跑（0 外发/0 采样/0 更新）；末组失败原子中止不更新；恢复不重复扣费/消费 bank | 干跑 + 单元测试 | **通过** | `external_calls=0, real_rollouts=0, optimizer_updates=0` |
| | 2.6 7 类篡改回归测试 + E 组区分“已评无严重错误”与“缺评审结果” | 单元测试（负例） | **通过** | `test_nft_rectification_gates.py` 全部拦截 |
| **3. 策略偏移校准与验证停机门禁** | 3.1 仅用训练侧数据逐位置校准速度 MSE（覆盖 `0..39`），存样本量/分位数/推导规则/SHA，拒绝占位阈值 `1.0`/`1e-12` 与留出泄漏 | **真实 7B 校准（sg）** + 单元 | **通过** | `calibration_sha256 = 3ce68915...`，2 条互斥训练对，`n=4/位置` |
| | 3.2 复用 `run_eval_arms`，锁定 SFT/父权重、20 对近景验证与 4 对历史回归分报、40 步 ODE、独立 test 隔离 | 单元 + **真实 7B 评测（sg）** | **通过** | `validation_gate_lock.json`（`lock_sha = 8d3b2f09...`） |
| | 3.3 补手部位置、相对腕点手势、双人检出与适用覆盖率，预写规则锁，分离 `approved_checkpoint` 与 `last_checkpoint` | 单元 + 真实 7B 门禁 | **通过** | `nft_validation_gate.py`，`GateStateTracker` |
| | 3.4 逐候选可追溯审计位置/偏移/上限，标明 `1/4 = 25%` 覆盖率；超限与非有限值回滚；断点恢复与连续运行一致 | 单元 + **sg CUDA** + 真实 7B | **通过** | `4/4` CUDA 测试通过；Task 4 8/8 候选全量审计落盘 |
| | 3.5 可控数据模拟手势下降、漏人、覆盖率下降、连续退化、评分器故障、seed 错配，重启保留计数，附正/反报告 | 单元测试 + 可控正反演示 | **通过** | `task3_gate_demo.json`（U01 通过 / U05+U10 跨重启停机） |
| **4. Arm D 单组真实 Gemini 闭环验收** | 4.1 执行前核对父权重全链、锁定评测器/条件/预算，选未调参训练对，仅 D 组 `1×8×4×1` | **真实 7B + 真实 Gemini（sg）** | **通过** | `author5_pair_715_65b38376`、`acceptance_manifest_sha = 17191e11...` |
| | 4.2 同 Old 生成 8 候选、Gemini 一次组评 `20/20`、8 seed/8 图像 SHA/8 轨迹一一对应、32 候选×位置组合、仅 1 次更新 | **真实 7B + 真实 Gemini（sg）** | **通过** | `required_reads = 20/20`，`backward_calls = 32`，`step = 1` |
| | 4.3 真实局部梯度非零、联合损失有限、参数更新非零、参考未变、隔离 checkpoint 回读位级一致、跑完固定 20 验证 + 4 回归 | **真实 7B + 真实 Gemini（sg）** | **通过** | `loss = 0.3508`，`grad_norm = 0.0304`，`delta_l2 = 0.0697`，48/48 评测通过 |
| | 4.4 交付 8 候选四列对照图与局部裁剪板，监工全链路抽查 1 脸 + 1 手 + 分歧样例（另单列历史脸手反向样例） | **真实 7B + 真实 Gemini（sg）** | **通过** | 三张可视化板 SHA256 锁定 + 全链路明细表（见第五节） |
| **本轮禁止项** | 正式六组消融（A–F `3,840` 候选）、连续多步（U02+）、替换/发布生产权重 | 授权边界 | **未执行（按规停机）** | 隔离权重显式标记 `production_eligible = false` |

---

## 二、第 1 项：Gemini 真实评分接入三种 NFT 目标

### 2.1 代码实现摘要

- **[`src/pose_control/qwen21_semantic_rl/spatial_rl.py`](../../src/pose_control/qwen21_semantic_rl/spatial_rl.py)**：从 `_make_group` 拆出独立函数 `score_generated_group(...)`，只接收已解码候选图、资产与 SDPose 检测结果，不再触发采样；原 `_make_group` 直接委托该函数，保持历史流程与 40 项既有单测全部兼容。
- **[`src/pose_control/qwen21_semantic_rl/nft_scoring.py`](../../src/pose_control/qwen21_semantic_rl/nft_scoring.py)**：
  - `GeminiNFTGroupScorer`：在 `EditNFT._collect` 的 `score(condition, canvas, rows)` 回调中执行。评分前记录 8 个 `final_latent` 的无损字节指纹（`bfloat16` 经 `view(torch.uint8)` 哈希），仅解码当前 `rows`，校验无重复 seed、SDPose 健康、`required_files_read_count == 20/20`、匿名编号双向映射与图像 SHA/seed 一致，以及评分后 latent 零改写。
  - **一份合格回包派生三路输入**（`derive_nft_scores`）：
    - **Global 整图公式**（`formula_sha256 = 02c3c96b6b4ed1a0aaddbfd6a23e2d42e8dd0a3cb4b6c9ff995c5a7d1862cec4`）：`judge_overall=0.50`、`identity=0.20`、`pose=0.12`、`preserve_clothing=0.10`、`background=0.05`、`person_count=0.03`；仅在目标端不适用时剔除 `identity`/`background` 并重归一化，必选分项缺失直接报错；返回按 seed 索引的原始分，交给 `EditNFT` 仅做一次归一化。
    - **Spatial**：直接通过 `RegionScores` 传递 `compile_credit` 输出的逐人逐部位优势、16×16 token Mask 与保护区，不做二次标准化。
    - **Joint**：通过 `JointScores` 同时传两路，整图损失仅作用于 `outside = valid * ~reserved`，绝不覆盖脸/手、重叠冲突区、保护区及 padding。
  - **计费与失败隔离**（`GroupBillingLedger`）：独立统计 `visual_calls`、`repair_calls`、`retries`、`failed_calls`、`cache_hits`、`visual_tokens`、`repair_tokens`；任何漏读、缺回包、SHA/seed 错配或专业评测器异常立即抛出阻断整批更新，绝不自动转零分继续训练。
  - **E 组严重错误审查区分**（`extract_severe_candidates`）：严格区分 `anatomy_reviewed=True` 且无严重错误（空字典放行）与 `anatomy_reviewed=False`（E 组必须停机）。

### 2.2 历史 Rollout Bank 只读回放实测（`sg` 真实历史数据）

- **样例目录**：`/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-run-20261221T0825Z/Rollout数据池/A_空间GRPO脸手联合基线/U02/attempt-0000/author4_pair_180_67f26705`
- **`bank.commit.json` 核验 SHA256**：`36a19232d89758c8c43eef15da549933a426f158aafdbd8e9b103bf97f841c85`（与清单要求完全一致）
- **复算口径**：从校验后的原始 Gemini 响应、候选匿名映射与冻结专业分重新执行 `compile_credit`，**未把历史 `credit.json` 中的优势作为输入**，再逐候选逐部位对照原 `credit.json`。
- **结果**：`required_files_read = 20/20`、`candidates_matched = 8/8`、**全组最大绝对误差 `max_abs_advantage_diff = 0.0`（≤ `1e-4`）**；使用 `--shuffle-seed 20261226` 随机打乱回包顺序后按 seed 还原，全组 8 候选所有部位与正序回放**完全一致（`shuffled == unshuffled: True`，`max_abs_diff = 0.0`）**。该历史组严格只读，未进入任何在线更新。

| 候选目录 | 匿名编号 | Seed | 画布图像 SHA256（前 12 位） | 原始 Global 分 | `p1:face` 复算优势 | `p1:right_hand` 复算优势 | `p1:left_hand` 复算优势 | `p2:face` 复算优势 | `p2:left_hand` 复算优势 | 对照 `credit.json` 最大绝对误差 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0000` | `C07` | `20363221` | `8ad92695f0be` | `0.8299` | `+0.1500` | `-0.8669` | `+0.6891` | `+0.2605` | `-0.3081` | `0.0` |
| `0001` | `C04` | `20363222` | `d6bf21f67a27` | `0.7638` | `-0.1500` | `-0.1472` | `-0.9150` | `-0.6267` | `+0.7985` | `0.0` |
| `0002` | `C08` | `20363223` | `d5fcaf4ab920` | `0.8539` | `-0.1500` | `+0.6064` | `+1.1786` | `-0.6267` | `+0.5471` | `0.0` |
| `0003` | `C05` | `20363224` | `51c5483967d2` | `0.9025` | `-0.1500` | `+0.4581` | `+0.5401` | `+0.2605` | `+0.7737` | `0.0` |
| `0004` | `C03` | `20363225` | `425923d3ae32` | `0.8297` | `+0.1500` | `+0.0104` | `-0.5623` | `+0.2605` | `+0.5759` | `0.0` |
| `0005` | `C02` | `20363226` | `033c2f6a6de9` | `0.7824` | `-0.1500` | `+0.7299` | `+0.4677` | `-0.0493` | `-1.5314` | `0.0` |
| `0006` | `C01` | `20363227` | `5e1e74046ac7` | `0.7865` | `+0.1500` | `+0.2073` | `-0.5874` | `+0.2605` | `-0.1619` | `0.0` |
| **`0007`** | **`C06`** | **`20363228`** | **`7ba16864bd3f`** | **`0.6207`** | **`+0.1500`** | **`-0.9981`** | **`-0.8107`** | **`+0.2605`** | **`-0.6937`** | **`0.0`** |

> 重点核对样例 **`C06 -> 0007`**（`seed = 20363228`）：复算 `p1:face = +0.150000`、`p1:right_hand = -0.998129`，同人同图脸正手负信号清晰分离，绝对误差均为 `0.0`（≤ `1e-4`）。

### 2.3 多时间位置单次评分与故障注入（单元测试验证）

在 [`tests/test_nft_rectification_gates.py`](../../tests/test_nft_rectification_gates.py) 中独立验证：
- **单组单评复用**：`times = 1 / 4 / 10` 三种配置下，`scorer` 调用次数严格为 `1`（`score_groups = 1`），`backward_calls` 依次为 `8 / 32 / 80`。
- **5 类故障阻断**：漏读一图（`19/20`）、重复 seed、交换候选图片 SHA256、缺失 Gemini 回包、SDPose 评测器抛异常，均在进入反向传播前抛错中止整批更新，且账本中明确区分 `failed_calls` / `incomplete_reads` / `specialist_error`，不自动置零分继续训练。

---

## 三、第 2 项：受控训练入口与六组配置校验

### 3.1 受版本控制入口与命令

新增 [`scripts/train/run_diffusion_nft.py`](../../scripts/train/run_diffusion_nft.py)（默认子命令为只读 `preflight`），所有命令均可在仓库根目录直接复现：

```bash
# 1. 默认只读预检（0 权重读写、0 采样、0 外发）
python scripts/train/run_diffusion_nft.py preflight

# 2. 六组 A–F 干跑（输出路由入口、参数锁、预算估算；0 外发/0 采样/0 更新）
python scripts/train/run_diffusion_nft.py dry-run

# 3. 正式编排测试替身演练（验证 8 组原子批次与断点账本；无 --allow-formal-training 或无 --test-double 拒绝真实开跑）
python scripts/train/run_diffusion_nft.py formal-run --allow-formal-training --test-double

# 4. 历史 Rollout Bank 只读回放（sg 执行）
python scripts/train/run_diffusion_nft.py replay-bank \
  --bank-dir /data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-run-20261221T0825Z/Rollout数据池/A_空间GRPO脸手联合基线/U02/attempt-0000/author4_pair_180_67f26705 \
  --expected-bank-sha 36a19232d89758c8c43eef15da549933a426f158aafdbd8e9b103bf97f841c85 \
  --condition-manifest /data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-data-20261221T0350Z/conditions/author4_pair_180_67f26705/manifest.json \
  --shuffle-seed 20261226
```

### 3.2 六组 A–F 干跑实测结果（`matrix_sha256 = f3cdd2550d2a00134d5de38bec6956d301db96cf51e372353d1945fdfec6fee2`）

干跑实测：`all_arms_wired = true`、`external_calls = 0`、`real_rollouts = 0`、`optimizer_updates = 0`；默认基座 `12075ae6...`、父 LoRA `semantic_rl_step16`（文件 SHA `010651a2...`、commit SHA `cce995f8...`）、评审 `gemini-helium-high@agy-1.5.30` / `group-face-hand-v1` / `expected` / `rank_weight=0.0`、单变量控制对 `B_vs_C=['objective']`、`C_vs_D=['global_share','objective']`、`D_vs_E=['anomaly_guard']`、`D_vs_F=['stage_weighting']` 全部校验通过。

| 臂 | 组名 | 路由入口 | 采样器 / 校准类型 | 有效候选（10 步） | 每步候选×位置组合 | 预计评分 Token（基准 / 含 15% 重试） | 预计 GPU 小时（bs=1） | 状态 |
|---|---|---|---|---:|---:|---:|---:|---|
| **A** | `A_空间GRPO基线` | `face_hand_train:update`（Spatial GRPO + SDE） | `sde` / `kl_by_step`（与 B–F 整套方法对照，不复用轨迹） | `640` | `64`（8×8×1 SDE） | `10,259,440` / `11,798,356` | `38.84` | `READY_DRY_RUN` |
| **B** | `B_整图DiffusionNFT` | `edit_nft:EditNFT (global)` | `ode` / `velocity_mse_by_position` | `640` | `256`（8×8×4） | `10,259,440` / `11,798,356` | `38.84` | `READY_DRY_RUN` |
| **C** | `C_空间SpatialNFT` | `edit_nft:EditNFT (spatial)` | `ode` / `velocity_mse_by_position` | `640` | `256`（8×8×4） | `10,259,440` / `11,798,356` | `38.84` | `READY_DRY_RUN` |
| **D** | `D_全局加空间联合NFT` | `edit_nft:EditNFT (joint)` | `ode` / `velocity_mse_by_position` | `640` | `256`（8×8×4） | `10,259,440` / `11,798,356` | `38.84` | `READY_DRY_RUN` |
| **E** | `E_联合NFT加异常保护` | `edit_nft:EditNFT (joint + anomaly_guard)` | `ode` / `velocity_mse_by_position` | `640` | `256`（8×8×4） | `10,259,440` / `11,798,356` | `38.84` | `READY_DRY_RUN` |
| **F** | `F_联合NFT加分阶段奖励` | `edit_nft:EditNFT (joint + stage_weighting)` | `ode` / `velocity_mse_by_position` | `640` | `256`（8×8×4） | `10,259,440` / `11,798,356` | `38.84` | `READY_DRY_RUN` |
| **合计** | 6 组 | — | 原始像素补齐 32 倍数 / 40 步 ODE | **`3,840`** | 1 次 Adam / 更新 | `61,556,640` / `70,790,136` | `233.04` | 仅干跑，未开跑 |

### 3.3 负例回归测试与原子批次恢复（单元测试验证）

在 [`tests/test_nft_rectification_gates.py`](../../tests/test_nft_rectification_gates.py) 与 [`tests/test_semantic_rl_edit_nft.py`](../../tests/test_semantic_rl_edit_nft.py) 中全部写为自动回归测试并通过：
1. 替换父 LoRA SHA256 → 被独立锁与规范化摘要拦截。
2. 仅把 B–F 内部 `recipe.candidates` 改为 `2` → 被外层/内层三方一致性校验拦截。
3. 把 A 组篡改为 `diffusion_nft` → 被组名身份硬校验拦截。
4. 把 E 组 `anomaly_guard` 设为 `None` → 被布尔类型与 E 组开关强校验拦截。
5. 篡改清单后重新计算 `matrix_sha256` → 被独立外部 `lock` 校验拦截。
6. 替换留出验证/回归清单或恢复时更换评分版本 → 被 `verify_runtime_binding` 与 `lock` 拦截。
7. E 组“已评且无严重错误”（放行） vs “缺少评审结果”（直接报错停止）。
8. 模拟 8 组批次中第 8 组失败 → 整批原子中止，`applied_updates = 0`（绝不用前 7 组更新）；断点恢复时前 7 组命中持久化账本，**不重复扣费、不重复消费 bank**，仅补跑第 8 组后完成单次提交。

---

## 四、第 3 项：策略偏移校准、异常回滚与独立验证停机门禁

### 4.1 真实 7B 训练侧逐位置速度 MSE 校准（`sg` GPU 2 实测）

- **产物路径（sg）**：`/data/shangguanrz/pic-edit-experiments/RL/DiffusionNFT与SpatialNFT整改验收-20261226/results/velocity_calibration_train_only.json`
- **`calibration_sha256`**：`3ce68915e6626cd6bb8cb2f43237323aeb922626cfaaacb1c37802a81a6bf1a3`
- **数据隔离**：仅使用 2 条训练对 `author4_pair_664_653e6ed7`、`author5_pair_412_64a80a58`（与 `validation_20`、`regression_4`、`test_20` 以及第 4 项验收对 `author5_pair_715_65b38376` **完全互斥**）。
- **配置绑定**：基座 `12075ae6...`、父 LoRA `semantic_rl_step16`（文件 SHA `010651a2...`、张量摘要 `5fb12afc...`）、`lora_rank = 32`、`lr = 1e-5`、`beta = 1.0`、`clip = 1.0`、`40` 步 ODE 调度器。
- **覆盖范围与阈值推导**：完整覆盖全部 `0..39` 共 40 个调度器位置（同时满足分层抽样 `1..39` 及包含 `0` 的均匀抽样），每位置 `n = 4` 个实测样本；上限公式为 `max(3.0 × p95, 2.0 × max_observed, 1e-6)`。[`nft_calibration.py`](../../src/pose_control/qwen21_semantic_rl/nft_calibration.py) 加载时严格拦截留出集泄漏、缺位与 `1.0`/`1e-12` 平坦占位阈值。

| 调度器位置 | 样本数 `n` | 最小实测 MSE | 中位 MSE | P95 MSE | 最大实测 MSE | 推导上限 `limit` |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `4` | `4.906e-4` | `6.085e-4` | `8.333e-4` | `8.522e-4` | **`2.500e-3`** |
| `1` | `4` | `2.105e-4` | `4.238e-4` | `6.358e-4` | `6.438e-4` | **`1.907e-3`** |
| `5` | `4` | `4.867e-5` | `5.454e-5` | `6.393e-5` | `6.551e-5` | **`1.918e-4`** |
| `10` | `4` | `3.407e-5` | `3.688e-5` | `3.843e-5` | `3.868e-5` | **`1.153e-4`** |
| `20` | `4` | `3.016e-5` | `3.693e-5` | `3.848e-5` | `3.871e-5` | **`1.154e-4`** |
| `30` | `4` | `4.365e-5` | `4.777e-5` | `5.262e-5` | `5.344e-5` | **`1.579e-4`** |
| `38` | `4` | `1.054e-4` | `1.195e-4` | `1.404e-4` | `1.431e-4` | **`4.211e-4`** |
| `39` | `4` | `8.338e-5` | `9.419e-5` | `9.920e-5` | `9.927e-5` | **`2.976e-4`** |

> 全 40 位统计：上限最小值 `1.038e-4`，最大值 `2.500e-3`（位置 `0`），内部位置 `1..39` 中位上限 `1.496e-4`。

### 4.2 异常回滚与断点恢复验证（单元 + `sg` CUDA 实测）

- **审计覆盖率显式回报**：`EditNFT._audit` 在回执中固定写明 `audit_positions_per_candidate = 1`、`sampled_positions_per_candidate = 4`、`audit_coverage_rate = 0.25`，以及每张候选的 `seed`、`audited_position`、`indices`、`velocity_mse`、`limit`、`passed`。
- **超限与非有限值回滚**：分别注入过紧阈值（触发 `accepted = False`）与非有限速度输出（触发 `FloatingPointError` 捕获并回滚），验证 Current、Old、Reference、Adam 状态（`exp_avg`/`exp_avg_sq`/`step`）、有效步数均严格不前进，且残余梯度完全清零。
- **CUDA 恢复一致性（`sg` GPU 实测）**：`test_real_qwen_edit_nft_cuda`、`test_real_qwen_joint_staged_checkpoint_cuda`、`test_real_diffusers_pack_latents_row_major`、`test_training_resume_restores_all_cuda_rng_streams` **4/4 通过（12.41s）**，确认保存并跨重启恢复后下一次更新与连续运行位级一致。

### 4.3 独立验证与历史回归停机门禁：可控正/反例报告（模拟验证，与第五节真实 7B 分列）

- **门禁锁规则**（[`nft_validation_gate.py`](../../src/pose_control/qwen21_semantic_rl/nft_validation_gate.py)）：锁定 `identity_cosine`、`pose_oks`、`background`、`hands_placement`、`hands_gesture`、`person_count` 六项指标、方向（均 `higher_is_better`）、最大允许降幅（`val20`：`0.03` / 人数 `0.05`；`reg4`：`0.04` / 人数 `0.05`）、最少可测数与最低覆盖率，检查计划 `U01/U05/U10`，`max_consecutive_failures = 2`，两套结果严格分报，独立 `test_20` 哈希锁定排除。
- **可控模拟正/反例结果**（`lock_sha256 = a99240b7779fce82d36afa9e07f241437bbfb438b7597e3f8910c4b4f5b8827c`）：
  - **正例（模拟 U01 通过）**：`val20` 与 `reg4` 六项全通过（`passed = true`、`failures = []`、`consecutive_failures = 0`），`approved_checkpoint` 与 `last_checkpoint` 均指向 `ckpt_u01`。
  - **反例 1（模拟 U05 故意退化）**：注入 `val20` 手势下降 `-0.06`、手势覆盖率降为 `17/20 = 0.85 < 0.90`、漏人 `person_count -0.10` → 拒绝选点（`passed = false`，命中 5 条失败项：`below_min_measured`、`below_min_coverage`、`coverage_drop`、`drop_exceeded:hands_gesture`、`drop_exceeded:person_count`），`consecutive_failures = 1`，**`approved_checkpoint` 仍保持 `ckpt_u01`（未被覆盖）**，`last_checkpoint` 更新为 `ckpt_u05`。
  - **反例 2（重启后模拟 U10 二次退化）**：重建 `GateStateTracker` 读取持久化 `gate_state.json`，保留 `consecutive_failures = 1`；注入 `val20` 与 `reg4` 双退化 → 累计 `consecutive_failures = 2`，触发停机 `stopped = true`（`stop_reason = "consecutive_validation_degradation:2"`），**`approved_checkpoint` 仍安全锁定在 `ckpt_u01`**，`last_checkpoint` 为 `ckpt_u10`。
  - **其余故障注入**（`test_nft_rectification_gates.py`）：评分器异常（`evaluator_error`）、`seed` 错配、步数非 40、组列表篡改、状态文件哈希篡改均直接报错中止。

---

## 五、第 4 项：Arm D 单组真实 Gemini 20/20 + 真实 7B 闭环验收（`1×8×4×1`）

> 本节全部为 **`sg` GPU 2（NVIDIA RTX 6000D 89.2 GB）新鲜实机结果**，非模拟、非历史回放。**一次隔离更新仅用于验通全链路，不宣称画质提升，隔离权重不可用于生产。**

### 5.1 执行前预检与全链路输入锁

- **输出目录（sg）**：`/data/shangguanrz/pic-edit-experiments/RL/DiffusionNFT与SpatialNFT整改验收-20261226/results/task4_arm_d_u01_isolated_v2`
- **单组独立验收清单 SHA256**（`acceptance_manifest.json`）：`17191e11e45bbeb51fb95b79989b90cf522d144db323704a820552d2866b291b`
- **基座与父权重全链**：
  - Qwen-Image-2.1 基座 manifest SHA256：`12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139`
  - 父 LoRA：`semantic_rl_step16`（路径 `/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z/to-16/checkpoint-000016/pytorch_lora_weights.safetensors`，未使用上轮代理评分测试权重）
  - 父权重文件 SHA256：`010651a26fc60bd0e6dcd4b95dbf883b45a5177800273f8816b8d595344ff388`
  - 父权重加载张量摘要：`5fb12afc7a63b3b8f882b3a6b1c4ecf5900d7eac0b370f08294b024f8dd1ccfd`
  - 父权重 commit SHA256：`cce995f8ed324ce2a27c380000e5f159ce7e73cfb9a96f782deff7a35ae9004f`
  - 采样初始 Old 策略版本：`8c57903035eb30bb68759e4084289a52a2268475d5f36b2651f3eadc3c7f8d9d`
- **真实评分器与校准锁**：
  - 评审模型与 CLI：`gemini-helium-high` + 锁定只读 `agy-1.5.30`（SHA256 `54665b3dac7445b08a0c2807e6db12de03ff5872e3d3adb59f8a0a8b1ead9c78`，`--sandbox`）
  - 评分协议签名 SHA256：`c6696ef52f71d2dd37ceee0d1a61bc9dc0f0fd1a0b9eb1dd418b9435b6c97727`（`group-face-hand-v1` / `expected` / `rank_weight = 0.0`）
  - 速度偏移校准 SHA256：`3ce68915e6626cd6bb8cb2f43237323aeb922626cfaaacb1c37802a81a6bf1a3`
- **训练对与超参**：
  - 训练对：`author5_pair_715_65b38376`（`train` 集双人近景，`both` 类、4 只可测手、人脸 208.9px、手掌 153.6px；与校准/验证/回归/测试集及历史 Rollout Bank 均无重叠；原图 `1440×1080` 按 32 倍数补齐至 `1440×1088`，`6,120` token / 图、`6,075` 有效 token）
  - 算法与超参：仅 D 组联合 NFT，`rank = 32`、`lr = 1e-5`、`beta = 1.0`、`clip = 1.0`、`global_share = 0.35`、`reference_weight = 1e-4`、`4` 个分层内部时间位置、`anomaly_guard = false`、`stage_weighting = "uniform"`、`seed = 20261226`、`updates = 1`。

### 5.2 脱敏评分账本、耗时与峰值显存

- **脱敏计费账本**（`nft_group_billing_ledger_v1`）：
  - `required_files_read_count`: **`20 / 20`**
  - `visual_calls = 1`、`repair_calls = 0`、`retries = 0`、`failed_calls = 0`、`cache_hits = 0`
  - `visual_tokens = 159,673`、`repair_tokens = 0`、`total_tokens = 159,673`（远低于 30,000,000 上限）
  - 产物签名：`credit.json` SHA256 绑定于 `task4_acceptance_report.json`，无任何凭证或秘钥落盘。
- **实测耗时与峰值显存（RTX 6000D 89.2 GB）**：
  - 模型加载：`326.1 s`（5.4 min）
  - U01 单步训练闭环（含 8×40 步原生分辨率 ODE 采样、SDPose/SCRFD、真实 Gemini 20/20 组评 7.4 min、32 组合带逐部位梯度审计反向传播、速度偏移审计与 Adam 更新）：`5,304.7 s`（88.4 min；注：本轮 SDPose worker 跑在默认 CPU 模式且开启了 6 路逐部位 `autograd.grad` 全审计；正式训练关闭 `audit_gradients` 且启用 GPU SDPose 后将大幅提速）
  - 48 样本原生分辨率 40 步 ODE 留出评测（`eval_validation_20` 40 组 + `eval_regression_4` 8 组）：约 `112 min`（`20:24` 至 `22:16`）
  - 训练阶段 GPU 峰值显存：**Allocated `36.004 GB` / Reserved `39.869 GB`**（占 89.2 GB 显存的 44.7%，未发生 OOM 或缩放降分辨率）。

### 5.3 八张新鲜候选全量映射、分数、优势与逐候选速度偏移审计

全组 8 张新鲜候选均由同一初始 Old 生成，`8/8` 候选的 seed、匿名编号、画布图像 SHA256、轨迹 SHA256 严格一一对应；两张人脸 `p1:face`（均值 `0.9541`、std `0.0154`）与 `p2:face`（均值 `0.9516`、std `0.0116`）8/8 均有效可评且质量极高，按 `std_floor = 0.05` 正常门控为 `0.0`，3 个手部区域（`p1:left_hand`、`p1:right_hand`、`p2:right_hand`）产生强烈非零局部优势与组内正负分歧：

| 候选 | 匿名编号 | Seed | 画布图像 SHA（前 12） | 轨迹 SHA（前 12） | Global 原分 / 优势 | `p1:left_hand` 优势 | `p1:right_hand` 优势 | `p2:right_hand` 优势 | 保留局部 Token 数 | 抽样 4 位置 / 审计位 | 实测速度 MSE / 上限（占比） | 审计 |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `0000` | `C06` | `20261226` | `9682a2172db2` | `e57458714477` | `0.6678` / `-1.7375` | `-0.3012` | **`-1.1382`** | **`+0.1947`** | `644` | `[39,17,2,20]` / `39` | `1.362e-4` / `2.976e-4` (45.8%) | **通过** |
| `0001` | `C05` | `20261227` | `c5c73cd3f17c` | `3bad812e5034` | `0.6881` / `-1.4686` | `-0.0911` | `-0.0884` | `-0.1658` | `644` | `[34,6,23,12]` / `34` | `7.013e-5` / `2.120e-4` (33.1%) | **通过** |
| **`0002`** | **`C01`** | **`20261228`** | **`06aa7ae16563`** | **`54f563aad3d9`** | **`0.8181` / `+0.2539`** | **`-0.7065`** | **`-0.3926`** | **`-0.2989`** | `639` | `[39,8,29,14]` / `39` | `2.042e-4` / `2.976e-4` (68.6%) | **通过** |
| `0003` | `C08` | `20261229` | `4c932b8f1a97` | `57c9c36fccd7` | `0.8438` / `+0.5943` | `+0.4588` | `+0.5406` | `0.0000` | `424` | `[38,5,13,28]` / `38` | `1.563e-4` / `4.211e-4` (37.1%) | **通过** |
| `0004` | `C07` | `20261230` | `755cf58ef2b5` | `fc98059e39fc` | `0.8630` / `+0.8488` | `+0.2100` | `+0.5412` | `+0.1959` | `659` | `[24,15,34,5]` / `24` | `4.765e-5` / `1.284e-4` (37.1%) | **通过** |
| `0005` | `C03` | `20261231` | `01d533c724d8` | `c816253c4942` | `0.8050` / `+0.0803` | `+0.0090` | `+0.3228` | `+0.1658` | `724` | `[9,34,11,28]` / `9` | `4.185e-5` / `1.496e-4` (28.0%) | **通过** |
| `0006` | `C04` | `20261232` | `969c56f41d94` | `735f6bf2af9e` | `0.8102` / `+0.1497` | `-0.1239` | `-0.2125` | `+0.2631` | `658` | `[9,25,10,37]` / `9` | `3.756e-5` / `1.496e-4` (25.1%) | **通过** |
| **`0007`** | **`C02`** | **`20261233`** | **`b292ced95900`** | **`ccb983f1f008`** | **`0.8955` / `+1.2791`** | **`+0.5450`** | **`+0.4272`** | **`-0.3548`** | `679` | `[7,36,24,13]` / `7` | `6.247e-5` / `1.847e-4` (33.8%) | **通过** |

> 审计覆盖率：`audit_positions_per_candidate = 1 / 4 = 25%`（每候选各审计 1 个预选内部位置，全组 8/8 均在训练侧校准上限的 `25.1%–68.6%` 内）。完整 8 候选 SHA 见 `sg` 产物 `task4_traceable_chain.json` 与 `task4_acceptance_report.json`。

### 5.4 真实 7B LoRA 梯度贡献、方向、更新与隔离 Checkpoint 回读

- **联合损失与更新**：`accepted = True`、`step = 1`、`backward_calls = 32`、`loss = 0.350772`（有限）、`gradient_norm = 0.030396`（非零）、`delta_l2 = 0.069714`（参数实际更新）。
- **权重与参考不变性**：
  - 更新后 Current LoRA 张量摘要：`a7787d481fbc551a7b53904e322a09fb427198d7bbdb27637c6fc2fde4e8d1c7`（≠ 父权重 `5fb12afc...`，`lora_changed = True`）
  - 冻结 Reference 摘要：`5fb12afc7a63b3b8f882b3a6b1c4ecf5900d7eac0b370f08294b024f8dd1ccfd`（`reference_unchanged = True`）
- **逐部位真实 LoRA 梯度审计（裁剪前加权损失）**：
  - `p1:right_hand` 范数 `0.020718`、`p1:left_hand` 范数 `0.008620`、`p2:right_hand` 范数 `0.006359`、`global`（仅 `outside` 91.79% 非保留区域）范数 `0.004264`、`reference` 范数 `0.0`（U01 初始 `v == ref`）。
  - 方向与抵消：`p1:left_hand vs p1:right_hand` 余弦 `+0.8188`；`p1:right_hand vs p2:right_hand` 余弦 `-0.0240`（正交微反，未错误抵消）；`p2:right_hand vs global` 余弦 `-0.0692`；局部三槽抵消率 `19.27%`（`sum_of_norms = 0.03570`、`norm_of_sum = 0.02882`），四策略项抵消率 `23.88%`。
  - 空间隔离验证：`active_support_coverage = 8.21%`、`conflict_token_rate = 0.0%`、`outside_coverage = 91.79%`，证明 `0002 (C01)` 的正整图优势（`+0.2539`）被严格隔离在局部手部之外，未覆盖其三只手的负向信号（`-0.7065 / -0.3926 / -0.2989`）。
- **隔离 Checkpoint 保存与位级回读**：
  - 目录（sg）：`.../task4_arm_d_u01_isolated_v2/checkpoint_u01_isolated`
  - `lora_file_sha256`：`17bc352e35359c31f316a3a3e4082f62dbe3a27cbcfe22605252994c5944af5c`
  - `commit_sha256`：`45c8f0c939eae14b9e73431f368a57ff1816d4a97751105f5d744671ff2823e6`
  - 破坏内存中 LoRA 权重后调用 `load_checkpoint` 回读，张量摘要精确还原为 `a7787d48...`（`readback_bit_exact = True`），且 `production_eligible = False`。

### 5.5 真实 7B 固定验证（20 对近景）与历史回归（4 对）门禁实测

固定 40 步 ODE、`eval_seed = 20261214`、SDPose-Wholebody+YOLO11x + SCRFD/glintr100 + Source A 背景，同初始噪声/调度器对比 `parent` 与 `arm_d_u01`（48/48 样本完整跑完）。锁 SHA256：`8d3b2f09763224c45484c7ef9a3cb6cdab7bc42718af59c8536ad7b4762acb13`，状态 SHA256：`a1a5b802757a0f0c95e4cf41ff2437feb7d3b02ffff0e9550d8b7f7a6ab125f3`。

#### (A) 20 对近景验证集（`eval_validation_20`，`passed = True`）

| 门禁指标 | `parent` 均值（可测数） | `arm_d_u01` 均值（可测数） | 配对差值（`u01 − parent`） | 允许最大降幅 | 结论 |
|---|---:|---:|---:|---:|---|
| `identity_cosine` | `0.7090` (20/20) | `0.7114` (20/20) | **`+0.0023`** | `-0.0300` | **通过** |
| `pose_oks` | `0.8731` (20/20) | `0.8690` (20/20) | `-0.0041` | `-0.0300` | **通过** |
| `background` | `0.4221` (20/20) | `0.4215` (20/20) | `-0.0006` | `-0.0300` | **通过** |
| `hands_placement` | `0.7882` (20/20) | `0.7822` (20/20) | `-0.0060` | `-0.0300` | **通过** |
| `hands_gesture` | `0.5580` (20/20) | `0.5546` (20/20) | `-0.0033` | `-0.0300` | **通过** |
| `person_count` | `1.0000` (20/20) | `1.0000` (20/20) | `0.0000` | `-0.0500` | **通过** |

> 辅助参考指标（非门禁）：`hand_plausibility` `0.6033 -> 0.6100`（配对 `+0.0148`，10/20）；`target_hand_structure` `0.6333 (16) -> 0.6275 (17)`（配对 `+0.0042`）；`worst_endpoint` `0.5434 -> 0.5055`（`-0.0379`）。

#### (B) 4 对历史回归集（`eval_regression_4`，`passed = True`）

| 门禁指标 | `parent` 均值（可测数） | `arm_d_u01` 均值（可测数） | 配对差值（`u01 − parent`） | 允许最大降幅 | 结论 |
|---|---:|---:|---:|---:|---|
| `identity_cosine` | `0.2369` (3/4) | `0.2306` (3/4) | `-0.0063` | `-0.0400` | **通过** |
| `pose_oks` | `0.9804` (4/4) | `0.9806` (4/4) | **`+0.0001`** | `-0.0400` | **通过** |
| `background` | `0.4783` (4/4) | `0.4782` (4/4) | `-0.0001` | `-0.0400` | **通过** |
| `hands_placement` | `0.9546` (4/4) | `0.9545` (4/4) | `-0.0001` | `-0.0400` | **通过** |
| `hands_gesture` | `0.4431` (4/4) | `0.4414` (4/4) | `-0.0017` | `-0.0400` | **通过** |
| `person_count` | `1.0000` (4/4) | `1.0000` (4/4) | `0.0000` | `-0.0500` | **通过** |

> 联合门禁结论：`passed = True`、`consecutive_failures = 0`、`stopped = False`、`failures = []`。再次重申：**单次 U01 更新仅验证闭环与门禁正常运转，不宣称画质提升**。

### 5.6 人工复核四列对照图与监工抽查全链路样例

**可视化交付件（仅存服务器 `/data/shangguanrz/`，不进 Git）**：
- 四列 8 候选总对照板（依次展示：**源图 A | 目标 GT B（仅展示，不参与生成与评分） | 实际目标骨架（参与生成与评分） | 生成结果**）：
  `/data/shangguanrz/pic-edit-experiments/RL/DiffusionNFT与SpatialNFT整改验收-20261226/results/task4_arm_d_u01_isolated_v2/visual_review/task4_8candidates_4col_board.png`
  （SHA256 `009f2e36fae48d7ff98052812f8541d9878ff1dac539ff0b7dd28b58e47301c2`）
- 局部裁剪对照板：
  - `face_roi_board.png`（SHA256 `2ddeb50e1c520510a634cb0a825495c7e493b6d7c5cea75bbc19825933584610`）
  - `hand_roi_board.png`（SHA256 `717295586e1e833aed35cc0095dd8a910841a1e3d5060268e9b433b829a2f37c`）

**监工全链路抽查样例（原始匿名编号 → 原评与分布 → 分项/优势 → Mask → 梯度 → 更新决定）**：
1. **人脸样例（`0000 / C06 / seed=20261226`，图像 SHA `9682a2172db2`）**：
   - Gemini 原评 `p1:face`：`visible`、`evaluable=True`、离散 `4`、分布 `{3:18%, 4:82%}`、证据“对照 SRC p1，身份与眨眼表情均高度还原，细节清晰干净”、bbox `[220, 250, 455, 465]`。全组 8/8 人脸均值 `0.9541`、std `0.0154 < 0.05`，经 `std_floor` 合理置 `0.0`，`p1:face` 局部梯度 `0.0`（低方差噪声不污染参数）。
2. **手部 + 组内正负分歧样例（新鲜组 `0000 / C06` 与 `0007 / C02`）**：
   - **`0000 / C06`**：`p1:right_hand` 原评 `3`、分布 `{2:15%, 3:67%, 4:18%}`、`severity=minor`（“下缘下方探出两枚略显突兀杂乱的指甲尖”）、bbox `[90, 465, 295, 600]` → 优势 **`-1.1382`**；同图 `p2:right_hand` 原评 `4`、分布 `{2:2%, 3:28%, 4:70%}`（“食指、中指、无名指 3 指分开且比例自然”）、bbox `[855, 800, 995, 990]` → 优势 **`+0.1947`**。两只手各自落入独立 Mask（全图保留 `644` token），产生非零独立 LoRA 梯度（`p1:right_hand = 0.02072`、`p2:right_hand = 0.00636`，余弦 `-0.0240`），速度审计 `1.362e-4 <= 2.976e-4` 放行。
   - **`0002 / C01`（整图正而三手全负）**：`global = 0.8181`（优势 `+0.2539`），但 `p1:left_hand = -0.7065`、`p1:right_hand = -0.3926`、`p2:right_hand = -0.2989`；Joint 模式将整图项限制在 `outside = valid * ~reserved`（占 91.79%），防止正整图信号覆写局部坏手。
3. **脸与手同人反向样例单列说明**：本轮新鲜组中 `p1:face` / `p2:face` 质量稳定（std `< 0.05`）未触发同人“脸正手负”活跃对；按清单约定不补采不伪造，单列第 1 项历史回放样例 **`author4_pair_180_67f26705` 中的 `C06 -> 0007`（`seed = 20363228`）** 验证同人脸手反向信号（`p1:face = +0.1500` vs `p1:right_hand = -0.9981`，复算误差 `0.0`）。

---

## 六、测试统计与未验证项

- **本地全量单元测试**（`pytest -q tests/test_nft_rectification_gates.py tests/test_semantic_rl_edit_nft.py tests/test_semantic_rl_nft_regions.py tests/test_semantic_rl_nft_schedule.py tests/test_semantic_rl_checkpoint.py tests/test_semantic_rl_group_reward.py tests/test_face_hand_phase1.py tests/test_face_hand_orchestrator.py tests/test_semantic_rl_anatomy_gate.py`）：**`145 passed, 3 skipped`**（3 项为本地 CPU 跳过之 CUDA 专属用例）。
- **服务器 `sg` CUDA 实测**（`pytest -q tests/test_semantic_rl_edit_nft.py -k cuda_or_real`）：**`4 passed in 12.41s`**。
- **未验证项（超出本轮授权边界，按规停机待监工批复）**：
  1. 正式六组 A–F 多 Prompt（`8×8×10 = 640/臂`，总 `3,840` 候选）连续多步训练与 U05/U10 门禁对比。
  2. Arm E 异常保护真实多步触发率与 Arm F 分阶段权重真实收益对比。
  3. 独立 `test_20` 留出盲评（严禁在本轮验收中使用）。
