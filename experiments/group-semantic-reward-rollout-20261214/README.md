# Workspace-based Group Semantic Reward Agent 单样本全回路 Rollout 验收（2026-12-14）

## 2026-12-19 40 步去噪续训（Step 11 → 13 → 16）与切换 Gemini Helium High

在 `two_image_prompt=true`、`dual_prompt_version=replace_pose_v1` 和 40 步采样（SDE 步位 `[5, 9, 14]`，对应 10 步 `[1, 2, 3]` 的 sigma 区间）下，先后完成两段续训：

1. **Step 11 → 13（`gpu1-forty-20261219T033623Z`，`gemini-4-hydrogen-high`）**：基于 Step 8→11 历史链 1.5× 最大 KL 校准上限（SDE 5/9/14 为 `1.499e−7 / 3.413e−7 / 8.412e−7`）。`batch-0013`（1106，SDE 9）提交 Step 12（`ed79d7d2...`，max KL `2.019e−7`），`batch-0014`（170，SDE 14）提交 Step 13（`a63b818a...`，max KL `5.252e−7`，4 张触发 `endpoint_misses`），`batch-0015`（016，SDE 5）仅 1 张候选 KL 达 `2.161e−7 > 1.499e−7` 被拒回滚。三组 24 张候选 0 严重畸形，40 步留出门禁通过。
2. **切换 `gemini-helium-high` 与 Step 13 → 16（`gpu1-forty-helium-20261219T0803Z` + `gpu1-forty-helium-r15-20261219T1030Z`）**：
   - 锁定只读 `bin/agy` 1.5.30（SHA256 `54665b3d...`）原生支持 `gemini-helium-high`。实测 `--json-schema` 探测时 `agy` 会触发结构化输出补全回合（`num_turns=2`），在 [event_validator.py](../../src/pose_control/qwen21_semantic_rl/judge/group_reward/event_validator.py) 与 [gemini_cli.py](../../src/pose_control/qwen21_semantic_rl/judge/gemini_cli.py) 放宽单会话回合校验为 `1 <= num_turns <= 3`（实际 18 图组评均一次 1 回合完成）。[spatial_rl.py](../../src/pose_control/qwen21_semantic_rl/spatial_rl.py) 新增显式 `judge_model_transition=True` 及 40→40 步重校准 KL 门禁，[组评配置](../../configs/semantic_feedback_rl_group_reward.yaml)默认模型切换为 `gemini-helium-high@agy-1.5.30`。
   - 从 Step 13 沿真实 5 步提交链（13→12→11→10→9→8）× 4 种子 × `[5, 9, 14]` 重新校准（12 条轨迹回放误差均为 `0.0`，取 2.5× 含 `batch-0015` 实测最大值且不超旧 10 步上限），新上限为 SDE 5 `5.403e−7`、SDE 9 `6.547e−7`、SDE 14 `1.120e−6`（详见 [calibration.json](output/gpu1-forty-helium-20261219/calibration.json)，SHA256 `2caceb9c...`）。
   - `batch-0017` 首次因超长时间戳目录触发模型路径漏字（`20261219` 漏写为 `202619`）中止，[pilot_helium_16.py](scripts/pilot_helium_16.py) 改用短隔离目录 `/data/shangguanrz/j16` 从已提交的 Step 15 续跑完成 Step 16。

| Batch / Pair | SDE | 模型 | 结果 | 参数差 L2 | 最大 KL / 上限 | 反向区 | 评分 tokens |
|---|---:|---|---|---:|---|---:|---:|
| `batch-0015` / 016 | 5 | `gemini-helium-high` | **Step 13 → 14** (`f2c5ea32...`) | 0.01414 | `2.136e−7` / `5.403e−7` | 0 | 78523 |
| `batch-0016` / 508 | 9 | `gemini-helium-high` | **Step 14 → 15** (`462c6a7d...`) | 0.01328 | `2.009e−7` / `6.547e−7` | 0 | 168426 |
| `batch-0017` / 508 | 14 | `gemini-helium-high` | 跳过（`invalid_judge_scores`） | — | — | — | 158739 |
| `batch-0018` / 1352 | 5 | `gemini-helium-high` | **Step 15 → 16** (`010651a2...`) | 0.01280 | `1.194e−7` / `5.403e−7` | 0 | 84946 |

三次提交均满足 448/448 张量变更、首次回放偏差 `0.0`、0 反向区、0 保护外反向 token，见 [全链参数审计](output/gpu1-forty-helium-20261219/audit_13_to_16.json)。最终 Step 16 LoRA SHA256 为 `010651a26fc60bd0e6dcd4b95dbf883b45a5177800273f8816b8d595344ff388`，位于 `sg` 的 `gpu1-forty-helium-r15-20261219T1030Z/to-16/checkpoint-000016/`。

### 留出指标与视觉核查结论

固定 4 对留出、seed 20261214，同图同噪声三臂对照 Step 11、Step 13、Step 16，见 [eval_40.json](output/gpu1-forty-helium-20261219/eval_40.json) 与 [eval_10.json](output/gpu1-forty-helium-20261219/eval_10.json)。

| 评测 | 指标 | Step 11 | Step 13 | Step 16 | 16 − 13 | 16 − 11 |
|---|---|---:|---:|---:|---:|---:|
| 40 步 ODE | 姿态 OKS | 0.9806 | 0.9805 | 0.9804 | −0.00014 | −0.00017 |
| 40 步 ODE | 身份余弦（3 对） | 0.2254 | 0.2219 | **0.2369** | **+0.01508** | **+0.01150** |
| 40 步 ODE | Source A 背景 | 0.4782 | 0.4778 | 0.4783 | +0.00053 | +0.00014 |
| 40 步 ODE | 相对腕点手势 | 0.4424 | 0.4444 | 0.4431 | −0.00134 | +0.00067 |
| 10 步 ODE | 相对腕点手势 | 0.4477 | 0.4316 | 0.4320 | +0.00041 | −0.01572 |

- **留出视觉（Step 11 / 13 / 16 × 10/40 步）**：4 对留出在三臂下均无多余人物或残肢，但 **Step 11、Step 13 与 Step 16 肉眼几乎完全一致**，手部细节、1291 长裤漂移为长裙、1410 抬腿运动模糊均无可见改善或退化。
- **训练候选视觉（32 张）**：历史 10 步旧模板下 8/8 错人数的困难样本 `508`，在 40 步 + 替换模板下首次解出干净双人图（`batch-0016` 5/8 干净、3/8 出现第 3 人；`batch-0017` 4/8 干净、4/8 出现第 3 人），但 Step 15 相对 Step 14 并未进一步压低多人物率，收益主要来自 40 步与新模板推理机制而非权重更新。
- **两项待解决瓶颈**：(1) 40 步 SDE 5 在 `noise_level=0.7` 下转移噪声仅 0.314，`batch-0015`（016）和 `batch-0018`（1352）各 8 张候选视觉高度趋同（均 0/8 残留、8/8 手部过关），缺乏足够组内手部对比信号；(2) `batch-0018`（1352）目视 8/8 均为干净双人，但 SDPose/YOLO11x 将 7/8 判为 `sdpose_wrong_person_count` 截断了正向优势（`batch-0016` 亦有 2 张干净图被误判）。

## 2026-12-19 两图替换模板与原 Q4_K_M 手部描述

[组评配置](../../configs/semantic_feedback_rl_group_reward.yaml)启用 `rl.two_image_prompt: true` 和 `rl.dual_prompt_version: replace_pose_v1`。模板明确每人仅出现一次，完整替换旧姿势，原人物移开的位置补回背景。中间插入对应目标图的 Q4_K_M 单段原文，末句要求隐藏骨架。[模板与迁移逻辑](../../src/pose_control/qwen21_semantic_rl/correspondence.py)仅替换已识别的旧外层模板，原共享工作流文件与历史缓存不变。

在 Step 11 条件池核对了 37 对训练与 32 对留出。69 条有效提示词中的手部段落均与原 hand_description.txt 去掉文件首尾空白后的内容一致，原提示词、关键点文件及 manifest 的 SHA 均通过复核。[逐对有效文本和哈希](output/two-image-q4-20261219T032337Z/audit.json)保留每条记录。CPU 502 项、CUDA 2 项测试通过。原手部文案中互相矛盾的描述也照原文保留。下节的 48 张实验使用精简动作句，未测试这版完整 Q4 文本。

从 Step 11 续训时，复制原配置并设定上述两项，向 run_spatial_rl 传入原 resume_cfg、对应 checkpoint 和 `two_image_transition=True`。除独立缓存路径外其余变量保持不变。训练步数仍为 10。若要比较 40 步 RL，另建同父对照并先校准 SDE 与 KL。以下命令在 sg 只读复核，不重新调用 Q4 或 Gemini。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/two-image-q4-20261219T032337Z
export PYTHONPATH="$PWD:$PWD/pilot" CUDA_VISIBLE_DEVICES=""
~/nihaochen/envs/qwen21/bin/python -B experiments/group-semantic-reward-rollout-20261214/scripts/audit_two_image_q4.py ../gpu1-three-20261218T163819Z
```

## 2026-12-19 原姿态残留与两图提示词

[查看 48 张对照图和各版提示词](output/residue-20261219T021552Z/index.html) · [逐图目视记录](output/residue-20261219T021552Z/visual.json) · [指标与调度表](output/residue-20261219T021552Z/summary.json)

锁定下节 Step 11 的 LoRA（SHA256 `a155b7e8dc9b55c89ae7746ba076e077c5f751e718a23cd1c3f695505e793ce0`），对 1420、1354、1374 三对训练样本各跑两个种子 20261214、20261215。每个样本与种子下的 8 张图核对了初始噪声 SHA、两张输入图 SHA、条件文本和输出图 SHA。全部用确定性 Euler ODE。第 2 个种子首次加载显存不足，未出图，后续串行补齐。没有更新模型或调用 Gemini。

| 提示词 | 10 步有残留 | 40 步有残留 | 手势分 10 → 40 | 身份余弦 10 → 40 |
|---|---:|---:|---:|---:|
| 历史原文 | 5/6 | 2/6 | 0.565 → 0.539 | 0.389 → 0.399 |
| 历史原文前加恰好两人 | 5/6 | 2/6 | 0.565 → 0.539 | 0.394 → 0.396 |
| 仅清理多余引用 | 5/6 | 2/6 | 0.519 → 0.559 | 0.435 → 0.409 |
| 两图重写、明确替换原姿势及补景 | 2/6 | 1/6 | 0.580 → 0.597 | 0.431 → 0.378 |

目视按每张图是否存在明显多余人物、残影、肢体计一次。40 步全部检测为两人，但仍有 7 张残肢。1354 第二个种子保留源图上举的手臂，1374 重写版第一个种子出现腰间多余手。1420 的原文版第二个种子在 40 步时把裙装改为长裤。重写还缩短了手部描述并逐对指定动作，不能将收益归因于某一句。1354、1374 来自同一 note，全部样本都参加过训练，结果只作故障诊断。

### 两图修复和下一轮训练

实际输入只有源图和目标骨架。37 对训练和 32 对留出均使用了带两张额外脸图引用的旧文案。新组评配置开启 `rl.two_image_prompt`，清除已知多余引用和粘贴脸图指令，保留原动作段，遇到其他越界编号时报错。新建 catalog、常规训练、评审和评测共用清理结果。双人数据生成与修复脚本使用两图模板，原共享模板和历史缓存未覆盖。[69 条核验结果](output/residue-20261219T021552Z/fixed/prompt_audit_final.json)记录原文和有效提示词的 SHA。CPU 498 项通过，CUDA 2 项通过。

从 Step 11 续训时复制该运行的原配置，仅打开 `rl.two_image_prompt`，传入 `resume_cfg=old, two_image_transition=True`。逐对重写版只用于对照，未替换生产手部描述。此次未做 40 步训练。含评测和保存的耗时从每张 22.90 秒升至 79.42 秒。按实测 sigma，10 步的 SDE 索引 1、2、3 分别最接近 40 步的 5、9、14。保持 noise_level=0.7 时，转移噪声标准差约从 0.713、0.498、0.400 降至 0.314、0.232、0.183。切换训练前需重新验证探索强度、回放一致性和逐步 KL 上限。

### 复核和复现

进入 sg 的 `/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/residue-20261219T021552Z` 后执行 `python3 pilot/summarize_residue.py` 只读核验。重新生成请从 fixed 快照使用新空目录，设置 PYTHONPATH 为该快照和其 pilot 目录，使用 qwen21 环境。将下列命令中的 RUN 指向同级 gpu1-three-20261218T163819Z，PROBE 指向 fixed/pilot/probe_residue.py。两次种子 20261214 的输出分开存放，以复现历史原文对照。

```bash
mkdir fixed
python "$PROBE" "$RUN" 20261214 original count replace
(cd fixed && python "$PROBE" "$RUN" 20261214 clean && python "$PROBE" "$RUN" 20261215)
```

在本地结果目录运行 `python ../../scripts/summarize_residue.py` 可复核汇总。[看图页脚本](scripts/residue_panel.py)读取 summary.json 及同级历史运行的源图和骨架，内含本轮专用目视标注，仅用于这 48 张原图。

## 2026-12-18 从 Step 8 连续更新到 Step 11

[查看 24 张候选和 4 对留出图](output/gpu1-three-20261218T163819Z/review.html)。本轮启用重叠保护和相对腕点手势补充。其余奖励、训练池、学习率 1e−5、优化器状态与分步 KL 上限沿用 Step 8。每组 8 张评分后更新一次，三次均提交。逐张核对策略版本，每步 448 个 LoRA 张量均有变化，首次回放偏差为 0。详见[参数审计](output/gpu1-three-20261218T163819Z/audit.json)。

| Pair | 更新 | 参数差 L2 | 最大 KL / 上限 | 严重候选 | 评分 tokens |
|---|---|---:|---:|---:|---:|
| 1420 | 8 → 9 | 0.02208 | 1.219e−6 / 1.784e−6 | 7/8 | 128032 |
| 1354 | 9 → 10 | 0.02084 | 1.976e−6 / 2.489e−6 | 4/8 | 74646 |
| 1374 | 10 → 11 | 0.01883 | 6.734e−7 / 1.122e−6 | 5/8 | 79529 |

1420 只有 C08 保留两人并获得正全局优势。1354 和 1374 来自同一 note，主要问题是新姿势出现后，原来的手臂或腿仍留在画面里。16 张严重候选均没有直接正向策略梯度。1354 的第一人左手通过手势信号激活。55 个有效区域中没有净梯度反转，也没有触发重叠中和，无法估计这项改动的独立收益。三组评审均一次成功，合计 282207 tokens。

### 手势与目视复核

固定原 4 对、seed 20261214、20 步 ODE。[评测记录](output/gpu1-three-20261218T163819Z/eval-20261214/eval.json)中 parent 为 Step 8。两臂各有 15 只手可评几何，手势均分从 0.481283 到 0.502303。1291、1410、1375、1211 的差值分别为 +0.00409、−0.00371、+0.08515、−0.00146。去掉 1375 后其余三对平均 −0.00036。

[逐手复测](output/gpu1-three-20261218T163819Z/gestures.json)显示 1375 的第二人右手从 0.1890 升至 0.4883，框与第一人左手高度重合。两张原尺寸图看不出明确的手指结构改善，外侧两手手势分略降。复测与原单组均分的最大偏差约 0.000031。四对均没有满足原手指结构评测条件的有效组。手位 +0.000181，姿态 OKS +0.000215，身份余弦 +0.000926（3 对），背景 −0.000297，人数正确率均为 1。通过原短程门禁，尚不能证明泛化。

### 权重和复核命令

Step 8 父权重 SHA256 为 `fba0b2338a84a499808b1a85b49858cc25e2a204693f65ebce4f426a2f6110ac`，Step 11 为 `a155b7e8dc9b55c89ae7746ba076e077c5f751e718a23cd1c3f695505e793ce0`。权重在下方运行目录的 `to-11/checkpoint-000011/`。[训练入口](scripts/pilot_eleven.py)绑定本次起点，拒绝重复使用这三组。PILOT_SSH_JUDGE=1 启用已有 SSH 转发线路。回归测试 CPU 491 项、CUDA 2 项通过。在 sg 上只读复核如下。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/pilot-three-20261218T163819Z
export PYTHONPATH="$PWD:$PWD/pilot" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
run=../gpu1-three-20261218T163819Z
py=~/nihaochen/envs/qwen21/bin/python
"$py" -B pilot/audit_three.py "$run"
"$py" -B pilot/gesture_breakdown.py "$run/eval-20261214" geometry.json
```

## 2026-12-18 重叠冲突与手势补充信号

在第 8 步父链的 8 组 64 张候选上做三路离线回放。前 5 组先用第 8 步规则重算，后 3 组核对实际训练信号。508 整组继续跳过。其余 7 组中，手部净梯度非零的候选区域由 159 增至 189。这里按每张图的每只手分别计数，不能当作新增 30 张图片。

| 规则 | 全部局部区域数 | 净梯度为零 | 整框净方向相反 | 严重保护区外的反向 Token 计数 |
|---|---:|---:|---:|---:|
| 第 8 步规则 | 257 | 0 | 3 | 46 |
| 仅处理重叠 | 257 | 5 | 1 | 0 |
| 处理重叠并补充手势 | 291 | 5 | 2 | 0 |

同一 Token 落在多个区域时按区域分别计数。1343 C01 的两只手及交互区、285 C08 的两只手完全落入冲突区，暂停这 5 个区域的直接更新。2234 C03 两只手与受保护的脸重叠，整框仍有 2 处净方向相反，10 个反向位置全部在脸部保护区内。手框其余位置的净方向正确。严重候选的策略梯度与对照逐项一致。

新组评配置开启 `neutralize_overlap` 和 `hand_gesture_fallback`。正负信号重叠时排除争议位置，优先保留严重缺陷惩罚。Gemini 未激活的手按目标端可见关节、腕点和手框尺度计算 SDPose 相对手势分，至少 4 张有效，标准差须大于 0.05。按组内偏差给分，限制在 ±0.25。1392 恢复两只手，1782 恢复一只，2234 恢复两只。2234 的第二人左手标准差 0.0412，保持关闭。手势分不能判断手指解剖质量。

见[三路逐候选审计](output/offline-overlap-20261218T135221Z/audit.json)。CPU 491 项、CUDA 2 项通过。没有调用 Gemini 或训练新权重。从第 8 步续训时复制原配置，只开启上述两项，传入原 `resume_cfg`、`resume` 和 `hand_reward_transition=True`，保持原 KL、优化器及条件池不变。旧配置默认关闭两项。

在 sg 上复核时执行以下命令。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/offline-overlap-20261218T135221Z
export PYTHONPATH="$PWD:$PWD/pilot" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
~/nihaochen/envs/qwen21/bin/python -B pilot/audit_overlap.py ../gpu1-three-20261218T125907Z
```

## SDG 与 Gemini 的冻结候选对照

**SDG 可作为手部缺陷的第二路定位信号。当前结果不足以支撑它承担 Gemini 的组内整体评分。** 4096 token 上限下，40 张图全部返回完整 JSON。1536 token 上限下为 31/40，9 张都缺完整的 `<answer>`，其中 6 张来自错人数的 508 组。

| Pair | SDG 秒/组 | Gemini 秒/组 | Artifact τ-b | 总代价 τ-b |
|---|---:|---:|---:|---:|
| 508 | 51.2 | 199.2 | +0.564 | +0.322 |
| 1392 | 42.5 | 0.051（缓存） | +0.500 | +0.286 |
| 1521 | 33.4 | 475.2 | −0.154 | −0.617 |
| 1782 | 75.2 | 248.6 | +0.545 | −0.182 |
| 285 | 28.2 | 211.4 | +0.040 | −0.197 |
| 五组均值 | | | **+0.299** | **−0.078** |

四个 Gemini 未命中缓存的组，SDG 评分共 188.0 秒，Gemini 共 1134.4 秒，约 6.0 倍。SDG 每组在 RTX 6000D 上批量推理 8 张，峰值 PyTorch 已分配显存 13.13 GiB。计时从每组预处理开始，包含推理与 JSON 解析。SDG 载入另用 2.87 秒，未计入表中。Gemini 用的是原运行的整组耗时，两套流程的读图范围不同。

- 手部缺陷框达到 IoU ≥0.5 的有 10/16，脸部 0/1，身体 1/36。身体框在 Gemini 一侧经常标整人，框不重合不能直接算漏检。
- 原训练有 37 个手部负优势区域，SDG 的 Artifact 框覆盖其中 18 个区域至少一半掩码权重，平均覆盖 50.2%。11 个负优势脸区平均覆盖 25.1%，没有一个达到一半。
- SDG 的缺陷描述指出了 9 张由 SDPose 和 Gemini 共同确认的额外人物图，分别是 508 的 8 张和 1392 C03。这里核对的是已知人数错误候选，未校准 SDG 的人数误报。
- 1782 C03 的 Gemini 整体期望分为 2.80，C02 因严重畸形为 0.85。SDG 总代价分别是 0.04821 和 0.02343，排序反向。小面积异常会被图均代价稀释，文本错位项也会改变排序。

[4096 逐候选结果](output/sdg-vs-gemini-20261218/summary-4096.json) · [1536 逐候选结果](output/sdg-vs-gemini-20261218/summary-1536.json)。两臂输入上下文不同，结果衡量两个实际评分流程的一致程度。未做独立人工真值标注或在线 RL 更新，本轮无法度量训练收益。

从已提交的第 5 步权重沿父链找回 508、1392、1521、1782、285 五组，共 40 张候选。按 Gemini 匿名 ID 对齐，逐张核验原始候选画布与评审用 `full.png` 的 SHA256。SDG 使用官方 Qwen3-VL-4B GRPO 合并权重，每次输入一张候选图和原编辑指令，采用 BoxFlow-GRPO 的带重要度模板。历史 Gemini Hydrogen High（`agy-1.5.30`）还读了同组候选、Source A、目标骨架和局部细节。

SDG 在 64×64 网格上计算图均代价。同类框重叠取最大重要度，Artifact 权重 0.50，Misalignment 权重 0.05。用代价的负值和 Gemini 整体期望分计算组内 Kendall τ-b。定位对照计算 Gemini 标为明显、严重或危急的脸、手、身体框与 SDG Artifact 框的 IoU。训练对照在原候选的 16 像素 Token 网格上统计 SDG Artifact 框覆盖的负优势掩码权重。人数沿用冻结的 SDPose 结果。

从 sg 复核时，在 `/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/sdg-vs-gemini-20261218T133535Z` 下运行 [compare_sdg.py](scripts/compare_sdg.py)。下例使用空闲 GPU 2 和新的输出目录。

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 ~/nihaochen/envs/qwen21/bin/python -B \
  compare_sdg.py scoring-recheck-4096 \
  --checkpoint ../gpu1-stop5-20261218T095652Z/to-05/checkpoint-000005 \
  --model /data/shangguanrz/models/sdg-detector-grpo-c04b67d \
  --prompt-file upstream-dense_grpo_rewards.py --max-new-tokens 4096
```

权重固定在 Hugging Face 提交 `c04b67d07bb6f0d51842e9ced5205215bb69f34f`，`model.safetensors` 的 SHA256 为 `7d37c57acbb1b1f5dab462514ffed8503834ee65179619720d96739bba9d25b1`。提示模板来自 SDG 提交 `23745709975315b3cf86a589629e28ed3525d35a` 的 `boxflow_grpo/src/flow_factory/rewards/dense_grpo_rewards.py`。[SDG GRPO 模型卡](https://huggingface.co/P1n3/sdg-detector-grpo) · [BoxFlow-GRPO 实现](https://github.com/nianbai006/SDG/tree/23745709975315b3cf86a589629e28ed3525d35a/boxflow_grpo)

## 2026-12-18 从第 5 步连续更新 3 组

第 5 步 LoRA `0161684650cf75b97a8d5f7af2a4dbe98305d1beebaa27a730c4f240ca1dc98b` 经 1343、1345、2234 三次更新到第 8 步 `fba0b2338a84a499808b1a85b49858cc25e2a204693f65ebce4f426a2f6110ac`。每组生成 8 张后更新一次，每次都保存 LoRA 和优化器状态。逐张检查 24 份 rollout.json，策略版本都与本组输入 checkpoint 一致。每步 448/448 个 LoRA 张量发生变化，首次回放偏差为 0，无跳过或回滚。

| Pair | 步数 | LoRA 差值 L2 | 最大 KL / 上限 | 激活区 | 手 / 脸梯度范数 | 评分 tokens |
|---|---|---:|---|---:|---|---:|
| 1343 | 5 → 6 | 0.02634 | 9.78e−7 / 1.78e−6 | 7 | 1.83e−3 / 2.61e−4 | 78374 |
| 1345 | 6 → 7 | 0.02589 | 1.64e−6 / 2.49e−6 | 4 | 2.96e−3 / 0 | 98326 |
| 2234 | 7 → 8 | 0.02317 | 5.26e−7 / 1.12e−6 | 3 | 3.74e−4 / 5.97e−4 | 103979 |

沿用原训练池与学习率 1e−5，显式切换到严重候选门禁、人数惩罚下限 0.03、局部方向保护、身份补充和腕踝权重 0.5。新签名 `702c46f5da204a0a051caf28f6763b7de2c295f0f624309188edc10d8901f774`。Gemini 三组均一次成功，合计 280679 tokens。账户周余额从 19% 到 17%，无法精确分摊到本次调用。

[逐组参数审计](output/gpu1-three-20261218T125907Z/audit-final.json)发现 103 个有效区域中有 3 个净梯度方向与局部优势相反。1343 C01 左手与交互区覆盖相同的 9 个 Token。2234 C03 左手和 C07 脸部均与相反方向的区域重叠。3 张严重候选均未收到正向策略梯度。1343 C06 的手套被评为粘指，缺少独立确认。1345 两脸身份标准差均低于 0.05，2234 只有一只手激活。

### 第 5 步与第 8 步对照

固定留出前 4 对、seed 20261214、20 步 ODE。[评测记录](output/gpu1-three-20261218T125907Z/eval.json)中的 parent 是第 5 步。姿态 OKS +0.000029，身份余弦 +0.002127（3 对），背景 −0.000530，均通过原定门禁。手位 +0.000363，手势 −0.004964，最差腕踝 +0.000280。两臂人数均正确，手指结构无可测样本。手势降幅主要来自 [1211](output/gpu1-three-20261218T125907Z/1211.png)（−0.01712）。另外三组见 [1291](output/gpu1-three-20261218T125907Z/1291.png)、[1410](output/gpu1-three-20261218T125907Z/1410.png)、[1375](output/gpu1-three-20261218T125907Z/1375.png)。本轮不能证明手部质量改善。

### 只读复核

在 sg 上执行以下命令。训练入口 [pilot_three.py](scripts/pilot_three.py) 专用于本轮起点，已用过的 Pair 会被拒绝再次启动。CPU 回归 482 项通过，两项 CUDA 测试另行通过。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/pilot-three-20261218T125907Z
export PYTHONPATH="$PWD:$PWD/pilot" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
~/nihaochen/envs/qwen21/bin/python -B pilot/audit_three.py ../gpu1-three-20261218T125907Z
cat ../gpu1-three-20261218T125907Z/completed.json
```

## 2026-12-18 面部同分、腕踝动作和独立手部评测

本轮用 40 张冻结候选验证新训练信号。独立评测使用原父模型和旧第 5 步 LoRA，两者都没有用本轮改动重新训练。结果见[逐候选与留出审计](output/offline-face-pose-hands-20261218T114553Z/review-final.json)和[补充评测原始记录](output/offline-face-pose-hands-20261218T114553Z/eval.json)。

### 训练信号

- 组评配置启用 `face_identity_fallback`。面部评分未激活时，仅对有可用脸框、身份可测且未判严重的候选，按人计算 glintr100 余弦偏差。至少 4 个有效值，标准差须大于 0.05，偏差截到 ±0.25，单列为身份信号。1521 两人各 8 张、1782 第二人 6 张共恢复 22 个候选面部信号。285 第一人标准差 0.0483，第二人缺源脸，均不启用。身份接近不能证明五官质量提高。
- `endpoint_weight: 0.5` 将训练姿态分设为原 Body17 OKS 与较低的腕踝分各占一半，上限为原 OKS。按目标可见腕踝计算，距离尺度为对应人物目标框对角线的 10%，漏检记零。任一可见腕踝偏差超过对角线的 20% 或漏检，归一化后全局优势最高为 0。局部合格手脸仍可学习。285 的 8 张右踝均未达标，姿态训练分由 0.8965–0.9118 降至 0.4675–0.4827，全局正优势由 5 张降至 0 张。上述权重和阈值为试验设置，尚未独立校准。
- 508 仍整组跳过。其余 4 组的有效区域由 132 增至 154，净梯度反向区域为 0。22 个局部方向相反的 Token 计数均在不同区域重叠处。旧配置缺省关闭这两项训练改动，旧运行不换签名。

### 独立评测

固定 seed 20261214，20 步 ODE。SDPose-Wholebody 与 YOLO11x 按 geometry 134 槽位和置信度 0.30 评估。手位用整图坐标，手势用相对目标腕点和手框尺度。手指结构单独按目标手筛查，保留 60 像素掌长门槛，漏检记零，尺寸不足记不可判。

| 原 4 对留出 | 父模型 | 第 5 步 | 配对差 |
|---|---:|---:|---:|
| 手位 | 0.964739 | 0.964218 | −0.000521 |
| 相对腕点手势 | 0.502090 | 0.486247 | −0.015844 |
| 最差腕踝位置 | 0.985415 | 0.984532 | −0.000883 |

两臂各 15 只手可评几何，均无可判结构的手。1375 手势从 0.5849 降至 0.5073，另三对略升。32 对留出中只有 2 对目标手满足结构筛查，共 3 只手。补测[319](output/offline-face-pose-hands-20261218T114553Z/319.png) 两臂两只目标手分别为 0.6 和 0.4，均无变化。[2311](output/offline-face-pose-hands-20261218T114553Z/2311.png) 两臂目标对应手均过小，且出现额外人物，SDPose 返回 4 个检测、匹配 2 人。补测不并入原 4 对，当前证据不足以判断畸形率改善。

### 复核

在 sg 运行以下命令，复用同一批冻结候选、已校验画布对应的 SDPose 输出和补测图。需要重新提取骨架时用 `pilot/holdout_geometry.py` 指定原评测目录和新文件名。补测入口 `pilot/supplement_hands.py` 接收原运行目录及新输出目录，需 GPU。训练和评测代码见 [local_signals.py](../../src/pose_control/qwen21_semantic_rl/local_signals.py) 和 [evaluation.py](../../src/pose_control/qwen21_semantic_rl/evaluation.py)。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/offline-face-pose-hands-20261218T114553Z/final
export PYTHONPATH="$PWD:$PWD/pilot" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
~/nihaochen/envs/qwen21/bin/python -B pilot/review_local.py ../../gpu1-stop5-20261218T095652Z ../geometry.json ../extra-hands
```

## 2026-12-18 全局奖励与局部训练方向

以人数门禁版 `a0c29e40` 为对照。508 的 8 张仍整组跳过。其余 32 张中，14 张的直接策略梯度发生变化，7 张严重畸形候选的梯度与上版完全一致。冻结回放没有更新模型或调用 Gemini。

| Pair | 非零局部优势且掩码有效的区域 | 区域净方向相反，改前 → 改后 | 方向相反的区域内 Token 计数，改前 → 改后 |
|---|---:|---:|---:|
| 1392 | 36 | 0 → 0 | 14 → 0 |
| 1521 | 32 | 6 → 0 | 115 → 0 |
| 1782 | 31 | 5 → 0 | 133 → 0 |
| 285 | 33 | 1 → 0 | 90 → 20 |
| 合计 | 132 | 12 → 0 | 352 → 20 |

按候选和区域分别统计，重叠 Token 可以计入多个区域。区域净方向取策略损失对各 Token 对数概率的负梯度，按原掩码加权求和，再与局部优势比较。285 C08 剩余 20 个位置同时属于正优势交互区和负优势手部，两个手区和交互区的净方向都正确。保留交叠处的手部惩罚。

新组评配置开启 `rl.preserve_local_direction`。局部权重生效后，若有效局部优势与全局优势异号，该区只混入原权重的局部项，同时从全局策略梯度中排除对应位置，保留原分母。严重缺陷保护优先。旧配置缺省关闭，KL 与评分器不变。训练的 replay 日志用 `local_conflicts` 标记冲突。测试覆盖正负两个方向、软掩码、区域外信号、预热及严重保护优先级。

在 sg 运行以下命令复核[逐区域结果](output/offline-regional-20261218T114006Z/replay.json)中的 `directions_before` 与 `directions_after`。CPU 测试 468 项通过，另 2 项在 CUDA 通过。结果反映固定候选在采样策略处的直接梯度，不能验证评分准确性、共享参数更新后的出图收益或整组未完成的抬腿动作。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/offline-regional-20261218T114006Z
export PYTHONPATH="$PWD:$PWD/pilot" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
~/nihaochen/envs/qwen21/bin/python -B pilot/replay_anatomy.py ../gpu1-stop5-20261218T095652Z/to-05/checkpoint-000005
```

## 2026-12-18 双人人数奖励复核

新组评配置用 `rl.count_penalty_floor: 0.03` 开启人数检查。该值是归一化后全局优势的临时惩罚下限，和人数奖励权重是两个独立参数，尚未用真实训练校准。缺省或设为 null 时沿用原签名与行为。

双人任务按训练候选顺序对齐 SDPose 的 person_count 和 Gemini 的 person_count_correct。即使 GDPO 因零方差停用人数维度，绝对判断仍然生效。两路都判错时，全局优势取原值与 −0.03 中更低的值。两路分歧时只截掉正项，不追加惩罚。以上两种情况都会屏蔽整张图的局部正项。全组被拦截时跳过更新，具体原因见 global_advantages.json 的 severe_candidate_gate.count_guard 及 skipped.json。双人计数缺失或非法时停止。单人沿用原逻辑。

[40 张冻结回放](output/offline-count-20261218T113602Z/replay.json)中两路一致，508 有 8 张人数错误，1392 有 1 张。前者已整组跳过，后者原本的惩罚更强，与上版相比梯度变化为 0/40。构造全局优势 +2 的混合组，双路确认错人数的候选变为 −0.03，分歧候选变为 0，其他正常候选保持 +2。该反例验证规则，不代表真实出图收益。

在 sg 复核时使用下节同一回放命令，将快照目录换成 `offline-count-20261218T113602Z`。CPU 测试 465 项通过，另 2 项在 CUDA 通过。

## 2026-12-18 严重畸形候选的离线回放

沿第 5 步父链复核 5 组共 40 张候选。新规则会跳过 508，其他 4 组保留 25 张普通候选和 7 张只接受惩罚的候选。回放未调用 Gemini，也未修改已有权重。历史第 5 步仍包含 508 的更新。

| Pair | 严重候选 | 这些图上收到正向策略梯度的 Token 数，旧版 → 新版 | 处理 |
|---|---:|---:|---|
| 508 | 8 | 13684 → 0 | 整组跳过，登记困难样本 |
| 1392 | 2 | 97 → 0 | C02、C03 只保留负项 |
| 1521 | 0 | 0 → 0 | 8 张梯度全部不变 |
| 1782 | 2 | 0 → 0 | C02、C05 只保留负项 |
| 285 | 3 | 0 → 0 | C01、C02、C06 只保留负项 |

[逐张结果](output/offline-anatomy-20261218T112130Z/replay.json)中的编号按 Gemini 匿名 ID 记录。脚本校验映射与原图 SHA256、策略版本、配置签名和 credit.pt，复算的混合优势、全局损失和区域损失均与旧 replay 日志一致。用 PyTorch 在新旧策略对数概率相等处求导。表中统计整张图上损失对 Token 对数概率导数小于零的位置，包含未损坏区域。25 张普通候选的梯度逐项相等，7 张严重候选均保留负向信号。

五组已提交记录合计报告 613711 个 Gemini tokens，其中 1392 命中缓存。508 评审耗时 199.15 秒，报告 89906 个 tokens。门禁在评审后生效，跳过仍消耗评分预算。冻结回放不包含独立 KL 项、模型参数更新和后续轨迹变化，不能据此估计畸形率降幅。

### 新实验怎么用

[组评配置](../../configs/semantic_feedback_rl_group_reward.yaml)已开启 `rl.severe_candidate_gate`。每次更新用 1 组，回放 1 轮，沿用 separated。旧配置缺省为关闭，旧签名和原恢复快照保持不变。新实验仍需单独绑定父权重、条件池、替换预算和 KL 门槛。模板替换预算为 0，耗尽时记录原因并停止。

- 有效评审确认严重解剖异常、人数错误或可评身体区域严重缺陷时，将该图归一化后的全局和区域优势分别截到最高 0。原始数据保留在 credit.json，训练实际采用的优势见 batch 目录的 global_advantages.json 中的 severe_candidate_gate。评审异常另行处理。
- 整组严重时跳过更新。每个 batch 的 skipped.json 以 `all_severe_anatomy` 标记，记录组 ID、候选顺序、原因、证据哈希和已报告用量。每次跳过占用一次替换预算，不增加有效步数。后续按原日程取样，不主动重抽该组。
- 从同目录 checkpoint 恢复时自动核验其后连续的困难组。若中断发生在另一个输出目录且未产生新 checkpoint，调用 run_spatial_rl 时通过 `resume_difficult_phases=(Path("中断的输出目录"),)` 指定对应目录。只接续配置、策略、批次和证据均匹配的完整记录。缺少完整记录的中断、其他跳过类型和回滚不在自动恢复范围内。

### 离线复核

在 sg 用以下命令打印 40 张候选的审计结果。CPU 测试 456 项通过，另 2 项在 CUDA 单独通过。跳过、恢复、预算耗尽与篡改检查使用模拟评审和微型模型。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/offline-anatomy-20261218T112130Z
export PYTHONPATH="$PWD:$PWD/pilot" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
py=~/nihaochen/envs/qwen21/bin/python
"$py" -B pilot/replay_anatomy.py ../gpu1-stop5-20261218T095652Z/to-05/checkpoint-000005
"$py" -B -m pytest -q tests/test_semantic_rl_anatomy_gate.py
```

## 2026-12-18 第 5 步验收

从第 3 步恢复，Pair 1782 和 285 各完成一次有效更新。第 5 步通过原定的短程 ODE 门禁后停止，未进入第 20 步。第 5 步 LoRA SHA256 为 `0161684650cf75b97a8d5f7af2a4dbe98305d1beebaa27a730c4f240ca1dc98b`。对照取 stage5-joint 第 3 步权重 `fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0`。

| 组 | Gemini 耗时 / tokens | SDE 步位 | 面部 / 手部梯度范数 | 最大 KL / 上限 | 受保护 Token |
|---|---|---|---|---|---|
| 1782 | 248.577 秒 / 131215 | 3 | 6.34e-4 / 5.30e-4 | 1.757e-6 / 2.489e-6 | 96 |
| 285 | 211.430 秒 / 121642 | 1 | 0 / 3.00e-4 | 4.568e-7 / 1.122e-6 | 181 |

两组各一次读完 18 个必读文件，均未触发数值修复。1782 的失败重试与耗尽分支只在冻结回放中验证。前 5 步有 3 步面部梯度非零。285 的两张脸各有 8 个有效评分，标准差都为 0，继续沿用 0.05 方差门。保护数量取自训练记录，不能单凭数量推断畸形率下降。每组仍只在一个 SDE 步位加噪，未做多步加噪消融。

37 对训练和 32 对留出各来自 31 个 note，跨集合 note 和图像路径无重叠。69 份清单均记录 SDPose v2.2 几何检查通过，关键点 SHA256 复核一致。取前 4 对留出、seed 20261214、20 步 ODE，按同对均值下降超过 0.03 或覆盖减少即停止。

| 指标 | 父权重 | 第 5 步 | 配对差 | 有效对数 |
|---|---:|---:|---:|---:|
| 姿态 OKS | 0.988470 | 0.988398 | −0.000072 | 4 |
| 身份余弦 | 0.196717 | 0.206675 | +0.009958 | 3 |
| Source A 背景 | 0.502589 | 0.504261 | +0.001672 | 4 |

1291 两臂各缺 1 人身份特征。两臂共 30 个可见手区域均为 `hand_too_small_to_judge`，无法判断手部改善。未做独立人工排序或全池双种子验证，保持 localized_body 负成本关闭。

本地 [五步审计](output/gpu1-stop5-20261218T095652Z/audit.json) 和 [ODE 记录](output/gpu1-stop5-20261218T095652Z/eval-5-20261214/eval.json) 随实验产物保存。对照图从左至右为 Source A、目标骨架、父权重、第 5 步。[1291](output/gpu1-stop5-20261218T095652Z/eval-5-20261214/groups/author3_video_rl_vpair_1291_68fa2396/preview.png)、[1410](output/gpu1-stop5-20261218T095652Z/eval-5-20261214/groups/author8_video_rl_vpair_1410_6ac26964/preview.png)、[1375](output/gpu1-stop5-20261218T095652Z/eval-5-20261214/groups/author3_video_rl_vpair_1375_6a25648e/preview.png)、[1211](output/gpu1-stop5-20261218T095652Z/eval-5-20261214/groups/author8_video_rl_vpair_1211_6a315587/preview.png)。

在 sg 上只读复核。快照的 `train.log` 记录训练，`suite.log` 与 `full.log` 分别记录 24 项通过、430 项通过和 1 项跳过。脚本按父链核对每步权重和实际使用的批次。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl
run=gpu1-stop5-20261218T095652Z
python3 pilot5-20261218T095556Z/audit_five.py "$run/to-05/checkpoint-000005"
cat "$run/completed-5.json"
```

本地 [recovery.py](scripts/recovery.py) 的训练入口固定从第 3 步恢复，到第 5 步结束。下文旧快照的 50 步日程仅作历史记录。

## 第 3 步停机复盘与只读恢复检查

**原任务曾暂停在 3/50。** 服务器原任务 `gpu1-resume-20261215T0425Z` 保留不变。下文按时间倒序记录历史运行，早期脚本各自绑定旧起点，不能用来恢复第 3 步。

在 sg 执行下面的检查，只读取旧任务和模型文件，不调用 Gemini、不生成候选、不更新参数。

```bash
cd /data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/judge-fix-offline-20261215T0720Z-v2
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. ~/nihaochen/envs/qwen21/bin/python pilot/recovery.py
```

本地对应 [recovery.py](scripts/recovery.py)。检查结果见服务器 `preflight.json`。第 3 步的 LoRA SHA256 为 `5afa497ccfaeb77a61223d444399cc6eddafb36e7e5198a80d21023716628540`，`training.pt` 为 `60dfa3f2a83d571da415233cb2f2666db7f04bbab5b6b6cc7b66dc1fc9196bd6`。恢复时复核父链、原签名、37 个训练条件和 32 个留出条件。只有已绑定 SHA、同策略、全区域未激活且没有回滚记录的 `batch-0003/0004` 才能跳过。下一个批次为 `batch-0005`，剩余替换预算 10 组，历史已报告用量为 1,549,240 tokens，未返回用量的失败调用无法追溯。恢复入口默认只检查。确需续训时必须另行授权，显式传入 `--train` 并从原任务同级新的空 `gpu1-*` 目录运行，指定本快照的 PYTHONPATH 和 GPU 1。分段更新数为 2、15、30。

### 停机原因和修复范围

- 4 组首次评审均因 CLI 的 Path 参数不接受相对路径而失败。当前版本 `group-semantic-reward-v1-absolute-reads-v2` 在创建隔离副本后填入其真实绝对路径，保留沙箱、文件哈希、工具白名单和全图覆盖检查。提示词和缓存签名随版本变化。训练使用服务器线路，正式 CLI 与探测副本均须只读。
- 1782 第二次评审读完 18 张图。C02 的整体分及 C05 的两只手和交互分均为 2，超过严重缺陷上限 1。旧数值修复进程只记录非零退出，无法确定当时的底层原因。新流程先核对结构，再用独立空目录、设置文件和 schema 文件发起纯文本修复。数值请求最长 300 秒，外层另留 15 秒。当前配置最多进行 2 次修复，只能改失败项的分数和分布。识别到可重试的联网错误时重新选路，不重发整组图片。每次调用记录已报告用量和错误类别，不保存原始 stderr。
- 严重缺陷上限、方差门和 KL 上限不放宽。只有已完成读图审计且评分不合格的指定情况可以消耗替换预算，整组不产生梯度。越权、版本或证据异常、未恢复的网络故障和预算耗尽仍停止。分步 KL 要求每张候选恰好审计一次。第 5 和 20 步的 ODE 门禁还检查非有限值和实际可配对数，避免两臂可测数量相同但对应样本不同。

### 验证

服务器 `suite.log` 记录 CPU 套件通过 452 项，另 2 项随后在 GPU 1 单测通过，合计 454 项。[1782 回放](scripts/test_frozen_1782.py) 使用原冻结图像哈希、工具记录和原始评分，补入模拟会话信息与测试用补丁，仅验证修复成功和重试耗尽两条路径。测试缓存与真实评审隔离。未进行在线复评或真实续训，不能据此判断模型收益和外部网络稳定性。

## GPU 1 从第 2 步恢复，服务器独立评审

当前目录为 sg 上的 `/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-resume-20261215T0425Z`。在该目录执行 `python3 pilot_status.py`，用 `grep -E 'Judge route|Update [0-9]|Waiting|Error' train.log | tail` 核对实际联网路径及更新。训练和 agy CLI 均在 sg 运行。上一轮第 2 步的 8/8 条评分有效、5 区激活，平均 KL 为 1.107e−6，回放误差为 0。第 3 组评分前 CLI 自动升级，触发 SHA 拒绝。本轮从 `gpu1-resume-20261215T0348Z/to-05/checkpoint-000002` 恢复，LoRA SHA256 为 `f4a0db7d2fd4def6620689c7f6552dc312499070582c1d91d65184a6318aa448`，继续 3、15、30 步，原签名、优化器及评测协议不变。

正式评审和网络检查各自使用只读目录中的 agy 1.5.30，分别为 `bin/agy` 和 `probe/agy`，核验同一 SHA。未命中缓存时依次检查服务器直连、专用 Mihomo、共享代理和可选桌面转发。实际只启用已通过 Google HTTPS 和模型列表校验的路径。日志中的 `server` 表示服务器专用代理。本次已关闭桌面转发，断开后独立 CLI 文本测试仍返回 NETWORK_OK。上线前曾有 TLS 间歇性超时，预检失败最多等待 6 小时，正在评分的请求仍受原 CLI 超时和错误处理限制。

专用 Mihomo 1.19.35 仅绑定 sg 回环地址，带独立认证。服务和用户私有配置位于仓库外的 `/data/shangguanrz/.config/rl-judge-20261215/`。在该目录用 `~/nihaochen/envs/qwen21/bin/python service.py` 单独验证连接。若服务器重启且本实例已停止，先确认 18693 端口空闲，再在该目录运行 `umask 077; nohup ./mihomo -d "$PWD" >/dev/null 2>&1 </dev/null & echo $! >core.pid`。服务不随开机自动启动，节点来自本次订阅快照，订阅链接和节点配置不进入项目。

复现这次续训需新建同级时间戳目录，按下节准备 src、configs、审计脚本、conditions 和 pilot*.py，另放入 `scripts/resume_48.py`，将上述 CLI 两个副本和各自目录均设为 0555。用下文 Qwen21 环境运行 `nohup python -u resume_48.py >train.log 2>&1 </dev/null & echo $! >train.pid`。此入口固定从第 2 步开始，不能用它覆盖或接续更晚的权重。网络选择和只读目录测试见 `scripts/test_resume_48.py`。

## GPU 1 从第 1 步恢复，目标累计 50 次有效更新

本次在 `/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-resume-20261215T0348Z` 运行。SSH 登录 sg 后进入该目录，执行 `python3 pilot_status.py` 查看已提交步数，`tail -f train.log` 查看训练和联网等待。第 1 步来自原目录。确认恢复可查 `to-05/transition.json`，首次新权重为 `to-05/checkpoint-000002/.commit.json`。完成第 50 步双种子评测后才产生 `completed-50.json`。

原任务在第 6 组中止。Gemini 把 `group_semantic_reward_v1` 写成了 `group_semantic-reward-v1`，C03 的 detail.png 被拒读。新任务把评审工作区放在更短的独立目录，读图指令逐行附上相对路径。仍核对 SHA、18 张图片、工具事件和目录边界，拒读即停。sg 上的 agy 自动升级到 1.5.31，本轮固定原 agy 1.5.30 的副本和 SHA256 `54665b3dac7445b08a0c2807e6db12de03ff5872e3d3adb59f8a0a8b1ead9c78`。服务器直连和共享代理在启动时均超时。CLI 在 sg 执行，当前用 SSH 转发的 127.0.0.1:17897 联网，依赖本机在线。缓存未命中时先检查模型列表，最多检查 72 次，间隔 240 秒，单次超时 60 秒。评审中途断网仍可能停机。

原训练 5 组中成功 1 次，4 次 KL 超限。原临时上限来自 SDE 1。根据 `flow_sde.transition_tokens`，固定 velocity 变化量时 KL 与 `|Δσ| × (1−σ)/σ` 成正比。对原 5 组日程，取各步相对第 1 步的最小比例的平方根缩放上限。SDE 1/2/3 的逐候选上限依次为 1.122e−6、1.784e−6、2.489e−6。平方根是探索性折中。按旧记录重算，5 组有 4 组过 KL 线，不能据此推断实际更新收益。0 个激活区的组中手部最高标准差仅 0.01654，保留 0.05 方差门，跳过没有手部或交互有效优势的组。续训合计容许 12 个跳过或回滚批次，超限停止。

复现时在原任务同级创建新的时间戳目录，放入本提交的 src、configs、scripts/audit/sdpose_prompt_geom_audit.py 和本实验 scripts 下的 pilot*.py、resume_49.py。将 conditions 链接到原任务同名目录，bin/agy 放已核验的原 CLI。使用下文的 Qwen21 环境、GPU 1 及可用的 SSH 网络环境，运行 `nohup python -u resume_49.py >train.log 2>&1 </dev/null & echo $! >train.pid`。脚本仅适用于这次指定的第 1 步续训，不能在已有输出目录重复运行。

原 `checkpoint-000001` 的 LoRA SHA256 为 `6bbc4270dcbf96d05c907728cdd2c31469c51a454b731b828698dec92f2d68e4`，training.pt SHA256 为 `13313766af781d98f2313ddc69b44a5e0b79aad2b99e89d5d370bfd28c367c87`。按旧签名恢复优化器、参考权重和 RNG，恢复时 LR 为 1e−5。未提交的 4 次回滚不计入续训。新签名仅允许改变训练门槛、跳过预算与缓存目录。按 4、15、30 步增量继续，沿用 37 对训练、32 对留出和原 ODE 检查。复制原响应库后只复用完整命中项，累计用量从 631474 tokens 算起。

## GPU 1 探索训练（上限 50 次有效更新）

启动时锁定训练 37 对与留出 32 对，各来自 31 个不同 note，跨集合图像 SHA 交集为 0。69 对全部通过 SDPose 几何复查。[冻结回归](output/gpu1-u50-20261214T170410Z/regression_full.json) 和 [KL 校准](output/gpu1-u50-20261214T170410Z/trust.json) 只记录开跑前检查。服务器快照实际执行的 `pilot_pool_v2.py`、`pilot_regression_full.py`、`pilot_queue_lf.sh` 分别对应本目录 scripts 下的 `pilot_pool.py`、`pilot_regression.py`、`pilot_queue.sh`。原 `pilot.log` 记录首次入口换行符故障，正式日志为 `train.log`。

服务器目录 `/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-u50-20261214T170410Z`。在该目录运行 `python3 pilot_status.py` 查看已提交步数，`tail -f train.log` 追踪训练和评测。下文第 1 至 6 节记录原单组实验，包含修复前的权重和问题。

本轮锁定 `e4c62877` 的组奖励代码，使用 Stage 2 Spatial 2 步 → Stage 4 SFT-B 5 步 → Stage 5 Joint 3 步的 DiT LoRA，父 SHA256 为 `fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0`。保持 rank/alpha 32、初始 LR 1e-5、每组 8 张、10 步采样、SDE 1/2/3 轮换。Hydrogen High 组评的期望分进入 SpatialFlow，整体、身份、姿态、服装、背景、人数占全局 GDPO 的 50/20/12/10/5/3%。仅使用 separated 的局部保护，未启用需要独立校准的 localized_body 成本。

- `pilot_regression.py` 读取 1344 review02 的冻结响应、候选画布和 SDPose 区域，重算奖励与梯度。C04 全局优势从 +1.2489 变为 −0.8004。C01/C05 的 extra_hand 与 C07 的洁净左手均恢复，激活区从 3 增至 5，4 张严重缺陷图的 428 个保护 token 中正向强化数为 0。详见 `regression_full.json`。
- `pilot_trust.py` 用 1351 单步试验的实际 LoRA 在 1344 的 8 条冻结轨迹上测偏移。1344 回放误差为 0，取这两组共 16 条记录的最大 KL 1.121616719501617e-6 作临时上限，超限回滚参数与 AdamW 状态，LR 减半。两组共享同一次权重变化，不能代表多次独立更新的偏移分布。
- `pilot_pool.py` 在小红书 RL 数据中筛选通过原 RL 门或 rl_std、face_sim ≥ 0.38、bg_sim ≥ 0.55、L1 ≤ 45 的样本。原图不超过 95 万像素，按源图原生画布补边。复核 Q4_K_M 文本及目标 SHA、v2.2 几何 PASS、双人检测、背景对齐，排除 1344 和 1351 来源。按 note_id 隔离，先从各留出来源取 1 对，再从相同留出来源补充不同目标图，至多 32 对。以 plan.json 记录的名单为准。训练池沿用仓内按批次确定性有放回抽样。
- `pilot_50.py` 以 5、15、30 次增量运行到 5、20、50 步。每步保存 checkpoint，全程合计最多替换 5 个无信号或回滚批次。前两个阶段各用留出前 4 对、种子 20261214、20 步 ODE 对照父权重。姿态 OKS、身份余弦、Source A 背景任一配对均值下降超过 0.03、缺少配对值或覆盖数减少即停止。0.03 为本轮临时停止线。最终用全部留出、两个种子 20261214/20261215 对照父权重、20 和 50 步。手部合理性是诊断项，不能据此声称畸形率改善。

复现时在上述服务器目录的同级新建带时间戳的目录，展开同版本 `src/`、`configs/` 和 `scripts/audit/sdpose_prompt_geom_audit.py`，将本实验 `scripts/pilot*` 放在新目录根。使用已登录 agy 的 SSH 会话，保持 SDPose 和 Qwen21 环境，按顺序执行以下命令。CLI 会将隔离工作区中的源图、骨架和候选图送至 Gemini 评审，须先确认本次数据与调用范围已获授权。

```bash
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PATH="$HOME/.local/bin:$HOME/nihaochen/envs/qwen21/bin:$PATH"
python pilot_regression.py &&
  { nohup python -u pilot_trust.py >trust.log 2>&1 </dev/null & echo $! >trust.pid
    nohup python -u pilot_pool.py >pool2.log 2>&1 </dev/null & echo $! >pool2.pid
    nohup bash pilot_queue.sh >train.log 2>&1 </dev/null & echo $! >train.pid
  }
```

队列等候 `trust.json` 和 `pool.json`，启动时写入 `plan.json`。以 `to-*/checkpoint-*/.commit.json` 核对训练步数，`completed-50.json` 表示末次双种子评测也已结束。意外退出保留独立目录和日志，不自动重发失败的评审请求。CLI 仅记录返回的 token 用量，订阅额度与费用以服务方为准。

## 1. 实验目的

将 `src/pose_control/qwen21_semantic_rl` 的逐候选语义奖励升级为 **Workspace-based Group Semantic Reward Agent + Expected Reward Compiler + SpatialFlow-GRPO**，并在 `sg` 服务器 **GPU 2** 上用 2026-12-14 全新 Q4_K_M v2.1 重写提示词（`author3_video_rl_vpair_1351_692ecf82`）跑通 1 组 8 候选的完整闭环：生成 → 隔离盲评工作区 → 真实 `agy` CLI（`gemini-4-hydrogen-xhigh`，思考强度 `xhigh`）组级评价 → 期望与排序编译 → 空间信用与全局 GDPO → CUDA SDE Replay → LoRA 梯度更新 → Checkpoint 重载与更新前后固定种子 ODE 评测。

> **模型选型说明**：2026-12-14 实测 `sg` 上 `agy models` 仅提供 Hydrogen 系列（`gemini-4-hydrogen-{low,medium,high,xhigh}`），不提供 `gemini-4-neon-high`。按用户显式指定，本实验配置锁定为 `gemini-4-hydrogen-xhigh` + `reasoning_effort: xhigh`（严禁静默回退到其他模型）。

---

## 2. 里面有什么

### 核心代码与配置
- `src/pose_control/qwen21_semantic_rl/judge/group_reward/`：完整 16 模块包（含新增 `comparison.py` 同源门槛对照、`repair.py` 冻结证据局部数值修复、`body_cost_sim.py` 只读可审计离线身体缺陷成本模拟）。
- `src/pose_control/qwen21_semantic_rl/score_rollout.py` & `calibration.py`：无训练独立评分入口 `score-rollout`（全磁盘 SHA256 与 `valid_rect` 绑定）及独立组级人工校准协议 `semantic_group_human_calibration_v1`（保留禁止沿用旧逐候选校准报告的硬门禁）。
- `configs/semantic_feedback_rl_group_reward.yaml`：独立实验 YAML（不覆盖原 `configs/semantic_feedback_rl.yaml`，`trust_limits: null` 不硬编码未校准 KL 阈值，第一阶段关闭 Correction SFT 与 Velocity Distillation，保留原有全局 GDPO 权重 `0.36/0.32/0.15/0.12/0.05`）。
- `tests/test_semantic_rl_group_reward.py` & `tests/test_semantic_rl_group_followup.py`：覆盖第 18 节全部 20 项测试、独立组级校准、Trust Gate 回滚、离线身体缺陷成本模拟与 PyTorch autograd 梯度方向回归。

### 本实验目录产物
- `scripts/run_single_sample_gpu2.sh`：在 GPU 2 上复现全流程的独立启动脚本（构建原生分辨率 `960×736` Catalog → `spatial-rl` 1 步更新 → `eval` 固定种子 `20261214` 更新前后对照）。
- `scripts/build_pair_review.py` & `scripts/pair_review.html`：冻结样本自包含原生分辨率 HTML 审查看板生成器（已用于生成 `reports/group_semantic_reward_pair1344_20261214.html`，不覆盖原 `1351` 看板）。
- `output/exp-20261214T141500/`：从 `sg` 拉回的完整轻量验收产物（不含大体积 `.pt`/`.safetensors` 权重，权重与 8 候选全量轨迹保留于远端 `/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/exp-20261214T141500/`）：
  - `input/selection_q4km.json`：锁定 Q4_K_M 重写提示词（407 词，SHA256 `e87e130c10627925853d2b672c57d02fb1c34bd1d50073be53fe52ccb2ef95e7`）与源/目标帧 SHA256。
  - `runs/spatial-rl-u1/run.json`、`update-000001.json`、`batch-0000/global_advantages.json`：CUDA Replay、梯度审计、更新后策略偏移审计及 Checkpoint 重载校验记录。
  - `runs/spatial-rl-u1/batch-0000/xhs_two_rl_vpair_1351_692ecf82_q4km/judge_workspace/{task.md,rubric.md,judge_prompt.md,manifest.json,schema.json}`：隔离工作区样例（不含任何私有映射或目标 GT）。
  - `.../private/{candidate_mapping.json,policy_binding.json}`：匿名编号 `C01`–`C08` 反向映射与策略绑定。
  - `.../judge_results/{response_raw.json,response_validated.json,expected_scores.json,rankings.json,evidence.json,reward.json,evaluation.md,metrics.json,events.jsonl,severe_defects.png}`：真实 Gemini 评价原始输出、校验结果、逐图中文评价报告、排序矩阵、连续 Reward 对照表、工具调用日志与严重缺陷 BBox 可视化。
  - `.../credit.json`、`.../advantage.png`：空间信用与区域 Advantage 热图。
  - `runs/eval-before-after/{eval.json,groups/xhs_two_rl_vpair_1351_692ecf82_q4km/preview.png}`：固定种子 `20261214`（20 步 ODE）更新前后对比图与指标。

---

## 3. 关键结论与实测数据（2026-12-14，GPU 2）

### 3.1 权重与输入锁定
- **父 LoRA 权重**：`/data/shangguanrz/pic-edit-experiments/RL/semantic-feedback-flow-rl/runs/stage5-joint-20261211T135911Z/checkpoint-000003/pytorch_lora_weights.safetensors`（SHA256 `fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0`，Stage 2 spatial `checkpoint-000002` → Stage 4 SFT-b → Stage 5 joint `checkpoint-000003`）。
- **基座清单**：Qwen-Image-2.1（`base_manifest_sha256: 12075ae6...`，Rank 32 / Alpha 32，可训练 LoRA 参数 `83,886,080`）。
- **画布与提示词**：原生分辨率 `960×736`（`2760` latent tokens）；全新 Q4_K_M v2.1 重写提示词（407 词）。

### 3.2 真实 Gemini 4 Hydrogen XHigh 组级评价实测
- **执行配置**：`model=gemini-4-hydrogen-xhigh`，`effort=xhigh`，`agy-1.5.30`（SHA256 `54665b3dac...`），开启 `--sandbox` + `--settings` 严格工作区白名单隔离与独立临时副本执行。
- **工具调用验收**：必读图片 `18/18` 全部核验读取，额外自主复查 `52` 个独立 ROI 文件，共 `75` 次 `read_file` 工具调用（0 越权、0 修改、0 stderr），单次成功会话耗时 `603.6s`（第 1 次因 `C03.p1:body` 严重缺陷上限触发自动重试，第 2 次 `validation_warnings=[]`、`ranking_conflicts=[]` 零告警通过）。
- **Token 用量**：`input_tokens=178,124`、`output_tokens=91,193`、`thinking_tokens=68,669`、`cache_read_tokens=2,725,781`、`total_tokens=269,317`。
- **组内区分度与真实视觉检出**：
  - 整体期望分跨度 `0.350`（`C06`）至 `2.600`（`C08`）：`C08=2.600` > `C03=2.050` > `C07=0.950` > `C04=0.800` > `C02=C05=0.750` > `C01=0.600` > `C06=0.350`。
  - 准确检出 `C06` 第三条多余腿部（`p1:body` `extra_leg`，期望 `0.250`，精确框 `[0, 645, 295, 835]`）、`C01` `p2:left_hand` 缺失第 5 指（期望 `0.850`）以及多张候选的顶部双腕融合手团。
  - `p1:face` 全部 8 候选质量接近且无明显缺陷，模型诚实给出全并列（`std=0.0`，未制造虚假梯度）。
- **E1 / E2 / E4 离线同源编译对照**：
  - `E1`（整组整数）：`6` 个激活区域、`41` 个非零优势条目；`p2:face` 整数标准差 `0.0827`（仅 1 张 3 分、其余 4 分产生突跳）。
  - `E2`（整组概率期望，本次训练启用）：`5` 个激活区域（四只手 + 双人交互）、`36` 个非零优势条目，`p2:face` 期望标准差平滑至 `0.0404`（低于 `std_floor=0.05` 自动门控屏蔽微弱噪声）。
  - `E4`（期望 + `0.2` 局部排序）：与 `E2` 保持一致的 `5` 个激活区域，受零方差与严重缺陷后置门禁保护不产生虚假正信用。

### 3.3 CUDA SDE Replay 与 LoRA 更新实测
- **有效样本与区域**：`8/8` 有效 Critique，`5` 个激活区域（`p1:left_hand`、`p1:right_hand`、`p2:left_hand`、`p2:right_hand`、`p1_p2:interaction`）。
- **Replay 一致性**：`first_replay_parity = 0.0`（远优于 `1e-4` 阈值）。
- **梯度与更新**：`region_loss = 0.102037`，`global_loss = 2.24e-8`，`gradient_norm = 6.409e-4`；梯度审计 `regional/hand = 6.195e-4`、`regional/interaction = 6.559e-5`、`global = 1.192e-4`，手部与交互梯度余弦相似度 `+0.1511`，手部与全局梯度余弦 `-0.0047`（无冲突）。
- **更新后策略审计（8/8 样本）**：`mean_kl = 4.60e-7`，`sequence_clip_fraction = 0`，`regional_clip_fraction = 0`，`token_clip_fraction = 0.00109`。
- **权重与重载校验**：冻结基座张量 `frozen_unchanged = true`；LoRA 摘要由 `986969c7...` 更新为 `2538d93f...`；`checkpoint-000001`（`commit_sha256: 9888eda9...`）保存并重载一致；峰值显存 `38.14 GB` allocated / `40.91 GB` reserved（GPU 2 RTX 6000D）。
- **更新前后固定种子 ODE 对照（`seed=20261214`, 20 步）**：`pose_oks` `0.9890 → 0.9903`（`+0.00124`），`background` `0.6018 → 0.6028`（`+0.00097`）。仅代表 1 步更新链路生效，不作为泛化收益结论。

### 3.4 第二组冻结盲评与深度 Reward 审计（Pair `1344`，`optimizer_steps=0`）
- **远端实验根**：`/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/pair-review-20261214T114607Z`（样本 `author3_video_rl_vpair_1344_6a7c69ac`，同父 LoRA SHA256 `fc81eeb1...`，原生导出 `720×960` / 内部画布 `736×960`，`valid_rect=[0,0,720,960]`，Seed `42–49`，10 步采样，SDE step 1，CUDA Replay 最大误差 `0.0`，生成与回放耗时 `299.7s`）。
- **CLI 执行与工作区审计（`review02`）**：`gemini-4-hydrogen-high`（`agy-1.5.30`，不重复传 `--effort high`，未注入失效本地代理 `127.0.0.1:7890`）；`review01` 2 次失败（`125.3s`，0 tokens，错误 `--effort is not supported for model "gemini-4-hydrogen-high"`）；修正后 `review02` 单次成功（`status=ok`，`8/8` 有效，`18/18` 必读图片，`0` 额外 ROI，`18` 次工具调用，`0` 数值修复，`validation_warnings=[]`，`ranking_conflicts=[]`，`421.5s`，`78,533` total tokens，`70,422` cache read tokens）。
- **两门槛 × 三口径激活对比（`1344` vs `1351`，注意两组素材、模型档位及 ROI 策略均不同，不可直接归因模型优劣）**：
  - `1344`（High, 0 ROI）：`0.05` 与 `0.03` 门槛下 `E1/E2/E4` 均为 **`3` 激活区域 / `24` 非零优势**（仅激活 `p1:left_hand`、`p2:right_hand`、`p1_p2:interaction`）。
  - `1351`（XHigh, 52 ROI）：`0.05` 下 `E1=6/41`、`E2=E4=5/36`；`0.03` 下 `E1=6/41`、`E2=E4=6/44`；`1344` total tokens 约为 `1351`（`269,317`）的 `29.2%`，cache read 约为 `1351`（`2,725,781`）的 `2.6%`。
- **关键信号诊断（为什么只激活 3 个区域 & 全局/局部错配）**：
  1. **`judge_box_missing` 丢弃洁净 4 分样本**：`1344` 中 Gemini 对无缺陷的 `4` 分区域返回 `bbox=null`，导致 `p1:face`（8/8）、`p2:face`（8/8）、`p1:right_hand`（6/8，仅余 `C02/C08` 2 有效，期望 std `0.0188 < 0.03`）与 `p2:left_hand` 最优项 `C07` 均被标记 `judge_box_missing`。
  2. **`bbox_outside_prior` 丢弃大腿第三手严重缺陷**：`C01`（seed 47, exp `0.80`, `extra_hand`）与 `C05`（seed 49, exp `0.85`, `extra_hand`）在抬起大腿上长出第三手，其紧框与 SDPose 拉伸的 `p2:left_hand` prior IoU 仅 `0.005` / `0.000`，被门控剔除；余下 5 张全为 3 分（期望 std `0.0122 < 0.03`），导致整组 `p2:left_hand` 失活。
  3. **严重缺腿/第三臂候选获正向全局优势（Kendall τ 仅 `+0.0714`）**：`C04`（排名第 7，左腿截断 `p2:body=0`）凭最高 `background=0.6187` 与偏高 `pose=0.9588` 反获全组最高 `global_adv=+1.2489`；`C05`（排名第 5，第三臂 `p2:body=1`）获 `global_adv=+0.4793` 且 3 个激活区全正（`+1.17~+1.28`）；`C01`（排名第 8 垫底，缺腿+第三臂）凭最高 `identity=0.7638` 仍获 `global_adv=+0.1218`；而无严重身体缺陷的 `C08`（排名第 4）因袖口污渍降服饰分（`0.75`）跌至 `global_adv=-2.0184`。
  4. **离线局部身体成本模拟（`simulate_localized_body_cost`，只读 SHA256 核验）**：当前 `separated` 协议下 `protected_token_counts=[0]*8`，`C04`（99 tokens）、`C01`（126 tokens）、`C05`（25 tokens）缺陷框内全部被正向全局优势反向强化（`grad_sum < 0`）；启用离线 `localized_body` 模拟后（`anatomy_weight=0.15`），严格 `ANATOMY_ERRORS` 模式立即将 `C05`（`extra_arm`）翻转为惩罚梯度（`+0.00938`，`reinf=0`），同时暴露 `C01/C04/C06` 因 Gemini 填报泛化 `missing_abnormal` 而非 `missing_leg` 被标为 `anatomy_unassessable` 的 schema 缺口；诊断映射下 4 张严重身体缺陷候选全部转为惩罚（`cost=0.0750`，`reinf=0`），4 张洁净身体保持 `anatomy_control`（`tok=0`）。
  5. **提示词几何可信度风险**：目标骨架（`target_pose.png`）中右人左右双腕均位于中心交握处（`l_wr norm=(499.3,675.1)`, `r_wr=(478.4,672.7)`），左腿水平向右伸展至 `l_ankle=(850.8,674.8)`，而离线缓存 Q4_K_M 提示词声称“右人左手扶住抬起的大腿”，缺少目标帧与目标骨架几何证据。部分候选同时出现抬腿处第三手/第三臂与左腿截断，此现象列为高优先级输入几何可信度风险（不直接断言因果，待后续对照实验核实）。
- **可视化交付**：自包含中文 HTML 看板 [`reports/group_semantic_reward_pair1344_20261214.html`](../../reports/group_semantic_reward_pair1344_20261214.html)（已通过真实浏览器交互与坐标投影核验，未覆盖 `1351` 看板）。

---

## 4. 验收状态分层清单

| 验收层级 | 状态 | 依据 |
| --- | --- | --- |
| **已实现** | ✅ 完成 | `judge/group_reward/` 全部 13 模块、`config.py` / `logprob_score.py` / `gemini_cli.py` / `spatial_rl.py` / `train_semantic_feedback_rl.py` 集成、独立配置 `configs/semantic_feedback_rl_group_reward.yaml` |
| **已通过单元测试** | ✅ 完成 | `tests/test_semantic_rl*.py` 全量 410/410 CPU 用例通过（2 CUDA skipped），含 `test_semantic_rl_group_followup.py` 12/12（覆盖 `score-rollout` 哈希绑定、Trust Gate 回滚、独立组级校准、离线身体成本模拟、autograd 梯度方向与零硬编码 KL 阈值） |
| **已通过真实 Gemini 评价** | ✅ 完成 | 真实 `agy` CLI（`gemini-4-hydrogen-xhigh`, `--effort xhigh`, `--sandbox` + 白名单）单会话读全 18 必读图 + 52 独立 ROI，零警告零冲突输出完整 8 候选期望分布与 9 维排序 |
| **已通过 CUDA 训练回路** | ✅ 完成 | GPU 2 真实 `960×736` Qwen-Image-2.1 8 候选 SDE Rollout → CUDA SDE Replay（`parity=0`）→ LoRA 梯度更新 → Post-update Audit → Checkpoint 重载与冻结基座核验 |
| **已验证生成质量收益** | ⏳ 尚未验证 | 本次仅运行 1 组 × 8 候选 × 1 次更新验证完整回路；需后续完成实验一（4 组固定图人工排序 Tau-b 校准）、实验二（3 顺序敏感性）、实验三（2×8×3 Smoke）及实验四（4×8×10 同预算消融）后评估 |

---

## 5. 当前限制与尚未解决的问题

1. **CLI 模型可用性**：`sg` 当前 `agy models` 仅开放 Hydrogen 系列（`gemini-4-hydrogen-{low,medium,high,xhigh}`），尚无 `gemini-4-neon-high`；代码已支持两者配置并禁止静默回退，待 CLI 开放 Neon 后可直接切换。
2. **单组评价耗时与成本**：`xhigh` 思考模式下模型会主动复查 50+ 个独立 ROI（共 75 次读图，~604s/次），且若首次响应触犯严重缺陷上限会触发重试（本次 2 次共 ~1362s）。后续多组训练可评估：(a) 将 `allow_roi_recheck` 设为仅在 `detail.png` 不清晰时触发或限定 ROI 复查上限；(b) 对比 `gemini-4-hydrogen-high` 与 `xhigh` 的精度/耗时比；(c) 利用多 Group 并发隔离工作区隐藏评价延迟。
3. **跨区域枚举提示可进一步前移**：`response_validator.py` 与 `reward_adapter.py` 已兼容手部/交互跨区域别名（`merged_hands` / `hand_blob`）及 `partially_visible + normal_occlusion`，但 `Attempt 1` 仍出现一次 `C03.p1:body` 对“明显/严重”上限判断偏差；后续可在 `rubric.md` 中对 `body` 姿态残留与解剖畸变的 `severity` 区分增加 1 行显式示例。
4. **未执行的多组消融与人工校准**：任务书第 17 节的实验一（4 组 32 图人工 Kendall Tau-b 标定及 E0/E3 独立对比）、实验二（original/reversed/random 3 顺序稳定性 + 同顺序重复方差）、实验三（2×8×3 更新）与实验四（4×8×10 同预算 RL 消融）尚未开展。
5. **非 SSH 无头凭证依赖**：在 `sg` 无解锁 GNOME Keyring 的环境下，`agy` 依赖 `SSH_CONNECTION` 自动选用文件凭证存储（`~/.gemini/antigravity-cli/antigravity-oauth-token-unified`）；`1344` 实测不额外注入已失效的 `127.0.0.1:7890` 代理后直连稳定完成，脱离 SSH 运行仍需验证服务凭证持久化。
6. **小规模训练前置条件尚未完全满足（客观结论：暂不具备直接开启小规模 RL 训练的条件）**：
   - 必须先补齐：(a) **独立组级人工校准**（按 `semantic_group_human_calibration_v1` 对多组样本完成人工标定并锁定 `localized_body` 门限，解决当前 `separated` 协议下严重缺腿/第三臂被正向全局优势反向强化的问题）；(b) **修复 `body` 异常标签与洁净 4 分 `bbox=null` 处理口径**（引导 Gemini 对缺肢使用 `missing_leg`/`missing_arm` 而非泛化 `missing_abnormal`，并评估 `bbox=null` 洁净区是否回退 SDPose prior 参与方差计算，避免 `p1:right_hand` 与 `p2:left_hand` 大量失活）；(c) **建立提示词-目标骨架几何一致性筛查**（过滤类似 `1344` 中与目标骨架手腕位置冲突的缓存提示词）；(d) **按真实多组回放数据标定 `trust_limits`**（不凭空硬编码 KL 阈值）。

---

## 6. 与上下游的关系

- **上游**：`configs/semantic_feedback_rl.yaml`（原逐候选基线）、`experiments/xiaohongshu-dual-single-sample-closed-loop-rollout/`（早期固定单组 CLI 盲评原型）、`/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/`（2026-12-14 Q4_K_M 重写提示词）。
- **下游**：可直接承接后续固定图人工校准（E0–E4）、顺序敏感性测试（`--order-mode original|reversed|random`）及多组同预算 SpatialFlow-GRPO RL 训练（`--evaluation-mode group_workspace --score-mode expected|expected_rank`）。
