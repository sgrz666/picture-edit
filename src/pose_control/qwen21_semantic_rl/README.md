# Semantic Feedback-guided Flow RL

这条实验线使用 Qwen-Image-2.1 原生多图条件。默认训练目标为 DiT LoRA，实验从 `configs/semantic_feedback_rl.yaml` 读取基座 manifest SHA、LoRA 配置、精度和采样参数。运行入口为 `scripts/train/train_semantic_feedback_rl.py`。

## 冻结提示词探索

[Prompt Bank、共享 V2 模板与配对验证](prompt_exploration/README.md) 说明双人多提示词的准备和恢复方式。默认关闭，仅在 `spatial-rl` 显式启用。按候选绑定 Condition，按原始任务统一评分与计算优势。

## 双人结构与局部质量复评

[`judge/strict.py`](judge/strict.py) 提供 `dual-anatomy-v2` 离线协议。结构检查只看候选和全宽下半身，脸、手与接触使用目标框和候选 SDPose 检测框的并集，保持性检查另用源图 A 和姿态图。四次输出都通过校验后才汇总。原始分、基于错误类别的限分、无法评估项分别记录。严重缺陷的最高整图分为 1，适合筛查，不直接用作 RL 排序奖励。历史回放读取原协议。新训练配置使用独立版本 `semantic-feedback-separated-v2`，在单次评分里逐人检查结构，并提供下半身和局部上下文。

同图复评、输入核验和结果查看见[单样本双人闭环实验](../../../experiments/xiaohongshu-dual-single-sample-closed-loop-rollout/README.md)。

## 多图 Rollout

在服务器 `qwen21` 环境中运行。直接 `rollout` 默认按源图宽高生成，源图和同尺寸的姿态图会在内部补齐至 32 的倍数。使用同一真实目录的 `source.png` 和 `pose.png` 时，读取已校验清单的有效区域。自行指定尺寸时一起传 `--height` 和 `--width`，单位为输出内容像素，姿态图须匹配内容或补边画布。Pose 条件图用项目的 `scripts/data/generate_sdpose_skeletons.py` 生成。

运行时校验基座 manifest 及其中每个文件的 SHA256。`check-env --skip-model` 可单独执行该检查。

```bash
PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python scripts/train/train_semantic_feedback_rl.py rollout \
  --source /data/path/source.png --pose /data/path/pose.png \
  --prompt 'Keep the person and background from image 1. Follow the pose in image 2.' \
  --steps 40 --group-size 8 --seed 42 \
  --output /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/rollout-example
```

`--ode` 运行全 Euler 采样，仅输出生成结果。常规 RL 和 Gemini 组评每张候选去噪 40 步，留出评测使用 40 步 ODE。默认 SDE 按组轮换索引 5、9、14，`--group-index` 决定本组使用的索引，第一步索引为 0。`--official-parity` 先用同 prompt、同 seed 和两张与官方参考尺寸一致的图运行 6 步 ODE 对齐门禁。`--save-all-steps` 可附存每一步的目标 latent。

每组有一份 `run.json` 和编号候选目录。候选的 `rollout.json` 绑定图像、轨迹、条件、策略和实际采样参数。`trajectory.pt` 保存目标终态，以及各 SDE 步的输入、实际采样动作和旧策略逐 token 对数密度。整个 SDE 组首次重放均通过配置的误差门限后才写入 `run.json`。

## Judge 配置

新任务默认使用服务器的 `~/.local/bin/agy`，模型为 `gemini-4-hydrogen-high`，推理强度为 `high`。启动时按本次核验的 agy 1.5.30 文件 SHA256 校验。每个 Rubric、每张候选、每次复评各开一个独立会话，按原任务共享一份 Rubric。模型名、读图记录、结构化结果或输入文件完整性校验失败时不切换供应商。主 YAML 默认串行，首评不完整时拦截更新。单独的历史 8 图盲评队列仍用于原快照复现。

CLI 使用已登录的订阅账号，不读取 DeepSeek 密钥。每次调用的图片副本与 Schema 保留在 `judge.cache_root/sessions` 下的独立目录，按外部服务的上传白名单检查。使用 CLI 返回的用量和离散分，不能提供 token logprobs 或人民币费用上界。DeepSeek 仅保留为显式历史后端，其预算账本不计量 CLI。升级 agy 后需重新核对版本、摘要和回执格式。更换评审模型需要重新做人工校准。

外部 Judge 接受绑定 SHA256 的图像，不限制上送类别，真人 RGB、合成图和骨架图均可。每组根据原图、目标姿态和指令锁定 Rubric 后，再按同一规则评价各候选。结果记录 `rubric_sha`、请求状态、用量、时延及各区域的分数来源。JSON 无效、图像校验失败或不在该次运行的 `judge.allowed_upload_classes` 列表内时标记 `invalid`，训练数据须跳过该结果。

设置 `judge.receipt_root` 后，每次付费 HTTP 交换的请求（图像只记 SHA256）和原始响应写入 `<receipt_root>/<key 前两位>/<key>-a<第几次>.json`。`judge.repeat_count` 大于 1 时，首轮评分中手、脸或交互区域整数分不高于 `judge.repeat_max_score` 的候选最多取 `judge.repeat_max_candidates` 张，各追加评分到该次数。每张候选在 `credit.json` 中记录 `critique_repeats` 和 `defect_stability`，后者标明各缺陷区域是否在每次有效评分中都不高于该阈值。

[Judge 双语模板](../../../research/semantic-feedback-flow-rl/judge_prompts.md) 与 [JSON Schema](../../../configs/semantic_feedback_rl_judge_schema.json) 定义提示词和结构约束。分数的 token 概率质量达到 90% 且成功对齐到该区域数字时采用概率期望分，其余有效评分使用离散值。遮挡等不可评分区域的分值为 `null`。

## 合成集校准

在服务器的隔离代码快照中运行。两个命令分别使用新的数据目录和报告目录。

```bash
PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python scripts/train/train_semantic_feedback_rl.py make-synthetic-data \
  --output /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage1-data-example --device cuda:0

PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python scripts/train/train_semantic_feedback_rl.py judge-test \
  --manifest /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage1-data-example/manifest.json \
  --output /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/stage1-score-example
```

默认每组生成六张 512×512 候选，6、8、20 步各两张。每张候选评分三次。运行从锁定的合成清单验证每张图的 SHA256，再创建共享 Rubric。检查 `judge_stage1.md`、`study.json` 及 `judgments.jsonl`。人工盲评材料在 `blind/`，编号映射单独保存于 `blind_key.json`。使用 `--mock` 可离线检查入口和报告。

双人手部交互校准可以使用 `make-synthetic-data --profile dual-contact --sources-per-scene 2 --candidates-per-group 3`。该配置先用 SDPose 验证两人可见手部的距离，再保存可用于 `judge-test` 的清单。

### 人工校准与人体异常框

在新版本 `judge-test` 生成的 `blind/ratings.csv` 副本中逐行盲评。可见、部分可见、异常缺失分别填 `visible`、`partial`、`missing_abnormal` 和 0–4 整数分，异常缺失最多 1 分。正常遮挡、不可见、分辨率不足分别填 `occluded_normal`、`not_visible`、`low_resolution`，分数留空。可评的身体行还要填 `body_error`，正常填 `none`，异常从 [ANATOMY_ERRORS](judge/schema.py) 选一项，`defect_bbox` 用整张候选图归一化到 0–1000 的 JSON 整数数组 `[左,上,右,下]`，只框异常部位。

`calibrate-judge --study <评分目录> --ratings <已填 CSV> --output <新报告.json>` 只读已有评分和盲评，不请求模型。只取首次评分，报告分部位配对数、加权 Kappa、MAE、严重分歧、可见性一致率、遮挡误判及身体异常检出精度、召回和命中框平均 IoU。无门槛只出报告。要审批专项奖励，另传事先确定的 `--limits <阈值.json>`，键为 `min_per_class`（正负例各自最低数量）、`precision`、`recall`、`mean_iou`（均在 (0,1]）。模拟结果、重复性未通过、缺行或可评身体样本被弃评均无法批准。

专项奖励要求把批准报告和命令输出的 SHA256 写入 `region.calibration_path`、`region.calibration_sha256`。启动时核对模型版本、请求与提示词、置信度及数据隔离。训练清单不得与校准清单相同，源图、姿态或目标文件的 SHA256 不能与盲评图片重叠。文件校验无法识别重新编码的同一人物，仍需按人物和视频分集。

### 人物对应和前景

在 `build-real-catalog` 的选择文件或条件组指定 `person_mapping`。双人交换位置写 `[["p1","p2"],["p2","p1"]]`，每对依次为源图编号和目标槽位，必须完整一一对应。两张图分别按人体框横向中心排序。未指定时沿用左右顺序，不根据自由文本猜测身份。指定后统一补充到任务指令、所有提示词和评分规则。身份参考按目标槽位重排，SDPose 匹配、区域蒙版与肢体左右仍用目标槽位。分组的源图和目标前景文件按各自哈希与画布尺寸校验，已尝试但未通过的分割不参与背景奖励，无分割记录时沿用人体框。

## DiffusionNFT 与 Spatial NFT 对照

[`edit_nft.py`](edit_nft.py) 支持 Qwen-Image-2.1 编辑条件下的 `global`、`spatial`、`joint`（Global + Spatial）三类 DiffusionNFT 更新，并配套 [`nft_schedule.py`](nft_schedule.py)（均匀/分层时间采样、线性与 `verl` 延迟 EMA Old 调度、噪声阶段区域权重）、[`nft_regions.py`](nft_regions.py)（逐人逐脸逐手独立优势、重叠冲突消歧、保护区隔离、覆盖率/无效/低方差诊断与严重错误正优势截断）、[`nft_scoring.py`](nft_scoring.py)（复用 [`spatial_rl.py`](spatial_rl.py) 的 `score_generated_group` 将 `GroupRewardJudge` 20 图真实 Gemini 组评与 SDPose/SCRFD/Source A 专业分接入 Global/Spatial/Joint 三路目标，含脱敏计费账本与历史 bank 只读回放）、[`nft_ablation.py`](nft_ablation.py)（第一阶段六组 A–F 单变量消融清单与独立 `1×8×4×1` 单组验收清单的规范化摘要重算、三方一致校验与原子批次断点续传）、[`nft_calibration.py`](nft_calibration.py)（训练侧逐时间位置速度 MSE 校准与占位阈值拦截）、[`nft_validation_gate.py`](nft_validation_gate.py)（20 对近景验证与 4 对历史回归分报及重启持久化的停机门禁，分离 `approved_checkpoint` 与 `last_checkpoint`）以及完整 Adam/Old/Reference/RNG 断点恢复（`save_checkpoint`/`load_checkpoint`）与零侵入 LoRA 梯度审计（`audit_gradients=True`）。该接口不改动历史 A–E 五组，默认不触发任何外部请求或正式训练。

受版本控制的统一入口为 [`scripts/train/run_diffusion_nft.py`](../../../scripts/train/run_diffusion_nft.py)，默认只执行只读 `preflight`（0 外发、0 采样、0 更新），另支持 `dry-run`（六组 A–F 预算与锁干跑）、`replay-bank`（历史 bank 只读复算校验）、`calibrate-limits`（训练侧逐位置速度偏移校准）、`single-group-accept`（需显式 `--allow-single-group-acceptance` 的隔离单组 D 组验收）与 `formal-run`（需显式授权与 `--test-double` 演练）。审计脚本仍保留 `scripts/audit/audit_qwen21_edit_nft.py`、`scripts/audit/audit_spatial_nft_times.py`、`scripts/audit/audit_nft_reward_calibration.py` 与 `scripts/audit/verify_nft_7b_gates56.py`。详情见[整图 DiffusionNFT 复现记录](../../../research/semantic-feedback-flow-rl/Qwen图像编辑DiffusionNFT复现.md)、[训练优化验收报告](../../../research/semantic-feedback-flow-rl/DiffusionNFT与SpatialNFT训练优化验收报告_20261226.md) 与 [双人 Gemini 组评接入整改验收报告](../../../research/semantic-feedback-flow-rl/双人Gemini组评接入NFT整改验收报告_20261226.md)。

### Gemini 组评接入后的复核与使用

在仓库根目录执行以下离线检查。前两条只读配置，最后一条用小模型和测试替身检查评分恢复、空间隔离、校准回滚与验证门禁。

```bash
python scripts/train/run_diffusion_nft.py preflight
python scripts/train/run_diffusion_nft.py dry-run
python -m pytest -q tests/test_nft_training_contracts.py tests/test_nft_rectification_gates.py tests/test_semantic_rl_edit_nft.py
```

默认输出 `TEMPLATE_ONLY`。检查实际清单需另传 `--manifest matrix.json --lock trusted.json`，独立保存的锁至少要有事前核定的 `matrix_sha256`。预检只核对清单和锁，实际权重在加载阶段核验。六组正式入口仍关闭。可用以下命令演练中断，第一条会在第八组主动报错。第二条复用前七组，再执行一次应显示新增模拟更新为零。每次新演练换一个空目录，旧版 JSON 账本不可混用。

```bash
python scripts/train/run_diffusion_nft.py formal-run --test-double --allow-formal-training --ledger outputs/nft-check-01/resume.sqlite --fail-on-prompt prompt_07
python scripts/train/run_diffusion_nft.py formal-run --test-double --allow-formal-training --ledger outputs/nft-check-01/resume.sqlite
```

SQLite 账本同时写入用量和已封存的候选组引用。只有确定未发出请求的失败才可自动重试。请求是否计费或优化器是否已提交无法确认时，先核对评分回执或 checkpoint。新 checkpoint 用 `policy_version` 标识更新后的 Current，采样版本另记在 `extra.rollout_policy_version`。旧版 EditNFT 权重保留作历史对照，不从旧版本号恢复新训练。

联合损失按方差筛选前的脸、手、交互区域和保护区划分整图范围。局部优势为零时仍保留原始区域。用上轮 D 组的 8 张候选离线复算，整图项覆盖的脸部 token 从 5,637/6,544 降至 0，第二人左手从 1,641/1,641 降至 0。局部训练 Mask 未变。该检查只验证损失范围，共享参数更新仍可能影响脸和手。

**新校准和单组验收需要另行安排。** 旧人工评分校准和缺失 SFT 的双臂验证不再通过。采集校准组与单组验收均先用 `single-group-accept --prepare-only` 配合对应参数生成清单。准备阶段会加载模型和评测器，不采样、不外发。实际组评需核对图片授权与预算，另用新输出目录、`--allow-single-group-acceptance` 和 `--lock` 指向已复核的准备清单。

1. 校准采集使用 `--calibration-sample --pair-id <训练对>`，每组 8 张、40 步 ODE，只评分。将各组 `bank_ref.json` 按顺序组成 JSON 数组。每批首个 seed 可不同，批内各组起始 seed 依次加 8。校准组不得用于验收更新、验证、回归或独立测试。
2. `calibrate-limits` 接收 `--config`、`--pool`、`--bank-list`、`--bank-list-sha256` 与新文件 `--output`。默认按 D 单组验收配方，暂要求至少 4 个独立训练对，每位置至少 32 个观测。正式 NFT 配方按 `--arm B` 至 `--arm F` 分别校准，每批 8 个训练对。校准提案测完 40 个位置即回滚，不保存训练权重。
3. 单组验收需 `--calibration <校准文件> --run-eval`。按[祖先清单](../../../configs/semantic_feedback_nft_lineage.json)检查 Stage 4 SFT → Stage 5 联合训练 → Step16 父权重。20 对验证与 4 对回归分别比较新权重和两个基线，评测器身份取自实际 worker。独立测试集不参与选点。

## 空间 RL

使用一份或多份已校验的合成目录清单，指定其中的条件组。每个候选的 Replay 只使用原始条件和当前 cohort 的旧策略版本。

```bash
PYTHONNOUSERSITE=1 ~/nihaochen/envs/qwen21/bin/python scripts/train/train_semantic_feedback_rl.py spatial-rl \
  --manifest /data/path/stage1-data/manifest.json --group-id single-004 \
  --manifest /data/path/stage1-contact-data/manifest.json --group-id dual-contact-002 \
  --output /data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/runs/spatial-smoke-example \
  --device cuda:0 --steps 40 --updates 2 --groups-per-update 2
```

运行保存每组的 `advantage.png`、`credit.json`、随机转移和候选图。顶层 `run.json` 记录首次回放误差、梯度、冻结权重校验、显存、账本和 Checkpoint SHA256。精确断点续训传入对应的 `--config` 和 `--resume`。导出旧组的优势图时，`advantage --group <batch-dir/group-id> --output <新 PNG 路径>` 读取原运行的 `config.json`。

### 同预算对照与诊断

新 YAML 默认 `region.credit_protocol=separated`，空间训练每次选 4 个不同条件组，每组 8 张，统一采样后回放 1 次。上面的两组示例显式覆盖组数。单样本闭环仍只用 1 组。全局保持使用姿态、身份、源图 A 背景、衣着、人数，权重依次为 0.36、0.32、0.12、0.15、0.05。整图分及整个人体分只参与诊断和质量门禁。手、脸与接触各自计算组内优势。正常遮挡或接触证据不足不参与比较。新配置 `region.visibility_policy=review` 将脸手的固定资格分与解剖证据分开记录。确认异常缺失按目标框计零。漏检和不可判在固定资格口径中记零，在解剖优势中排除，不生成惩罚掩码。无有效首评时停止该批更新。全局和局部均无有效优势时不执行优化器更新。

在 `spatial-rl` 上指定 `--profile` 和 `--init-lora`、`--init-sha`。各次运行需使用同一父权重、清单和组顺序、种子、更新次数及留出条件，输出目录各自独立。入口校验每次提交的父权重，跨运行的一致性需对照记录核实。

| 对照 | 参数值 | 更新信号 |
|---|---|---|
| 全局 Flow-GRPO | `global` | 先加权求和再计算组内优势 |
| 全局 GDPO 与手脸交互 | `global-gdpo` | 与空间融合使用相同全局 GDPO、区域分数、混合系数和面积权重，区域项使用全图概率比 |
| 独立区域 | `region-proxy` | 各有效区域 PPO 取均值，另加全局 GDPO |
| 空间融合 | `spatialflow` | 混合全局和区域优势，处理重叠并按面积加权，另加全局 GDPO |
| 空间融合与局部人体异常 | `spatialflow-body` | 额外使用经人工校准的异常框，只对可定位缺陷赋局部惩罚，正常人体只提供统计对照 |

未选对照时新 YAML 保留 `region_proxy`。空间融合默认从首步用 α = 0.5，`--warmup-steps N` 可改为按优化步数余弦预热。比较 `global-gdpo` 和 `spatialflow` 时，唯一更改的算法配置是 `rl.localize_rewards`。两者使用相同的严重缺陷门禁。历史结果按原快照读取，旧版签名的 `config.json` 保留原先的漏检计零逻辑。

`replay-*.json` 中 `raw_region_losses` 是独立 PPO 项，`region_losses` 是混合和加权后的各区域贡献，逐转移求和可还原 `region_loss`，尚未乘外层损失系数。`--gradient-diagnostics` 或 `rl.gradient_diagnostics: true` 额外记录 LoRA 梯度范数和两两余弦，零范数对应空值。`isolated/` 为单个全局奖励的独立探针，不参与更新。诊断需要额外反向求导和 CPU 内存，默认关闭。

### 姿态保持与局部类别消融

以下开关适用于 `spatial-rl`。未传时沿用原配置和旧签名。等预算对照建议一次只改一个变量，使用相同的 `--profile spatialflow`、父权重、清单、顺序、种子和留出评估。

| 开关 | 作用 |
|---|---|
| `--reward-profile preservation` | 只改全局权重。姿态 20%、身份 40%、衣着 20%、源图 A 背景 15%、人数 5% |
| `--pose-oks-target <达标值>` | 在 GDPO 标准化前把 OKS 截为 min(实测值, 达标值)。达标候选彼此同分，原值记入 `global_details.raw_pose_oks`。不指定时不开启，达标值要用独立评估确定 |
| `--area-beta 0` | 只改 SpatialFlow 面积指数。0 为等权，原版为 0.7。可用 0.25 测试温和的面积倾斜 |
| `--reward-profile balanced` | 使用上述全局权重，并把局部预算固定为手 40%、脸 20%、交互 25%、身体异常 15%。默认面积指数为 0，可另传 `--area-beta` |
| `--hand-attributes` | 启用五项手部属性协议。可以单独比较离散分和细分属性，`judge-test` 也支持该参数 |
| `--reviewed-updates` | SpatialFlow 下开启 Masked GDPO（最低有效数取 `region.min_valid`）、严重缺陷负优势保留、全组更新后审计及待复核批次拦截。Trust Region 回滚仍需另传已标定的 `--trust-limits` |

**局部预算**　在每个候选内，先将一类预算均分给该类有有效信号的人，再在各人内部按有效区域均分。若开启非零面积指数，面积只影响同人同类内各区域的相对权重。四只手均有效时各占 10%，仅剩一只有效手时它占 40%。缺失、证据不足或组内无方差的类别不把预算转给其他类。局部损失仍乘 `lambda_region`，这些百分比不代表最终参数梯度占比。

类别版保留归一化重叠掩码、区域概率比、混合优势和严重 token 保护，直接聚合各 ROI 的 PPO 项，不再跨类别重新平均重叠槽位的优势。因而它是单独的聚合变体。要隔离面积影响，使用原空间融合加 `--area-beta` 对照。查看 `credit.json` 的 `region_statistics.categories`、`region_weights`、`unused_weight` 和 `replay-*.json` 的逐转移贡献。

**局部人体成本**　普通 `spatialflow` 不使用身体 15%，其余三类最多使用 85%。仅 `--profile spatialflow-body --reward-profile balanced` 或等价配置使用直接成本。启动前必须通过与评分版本匹配的人工定位校准。确认并定位的异常框单独使用固定 −1 的裁剪策略项，不做相对标准化，不与全局优势混合。按目标人数分摊预算，双人中一人有局部异常时使用 7.5%，两人均有时使用 15%。没有可用异常框时成本为零。整组同样畸形仍保留局部信号，正常人没有正向补偿。记录见 `region_statistics.anatomy_cost` 和回放中的 `anatomy_cost`。旧版 `spatialflow-body` 仍可单独复现相对奖励。

**手部属性**　新协议 `semantic-feedback-hand-attributes-v3` 保留 0–4 整数严重度。手指数量与拓扑、掌腕连接、形态与融合、姿态与接触、局部纹理按 30%、25%、25%、15%、5% 加权。每个可判项目都要求整数分和可见证据。未知项为 null，其份额沿用整数分，不抬高其他项目权重。严重异常综合分至多 1，原始 0 分不提高。手整体不可判时不构造细分分数。手部严重度仍用于重复复核与门禁。每只手的可用属性数、原始和综合分档数见 `region_statistics.hand_attributes`。旧协议校准报告不能直接用于新协议。

### 严重缺陷、可见性与更新后复查

确认严重缺陷且有可靠定位时，在方差筛选前记录对应 token。先限制区域正优势，混合后再次限制。重叠位置在融合前排除正向贡献，独立全局正向项也排除这些 token，负向项保留原支持区域。方差过低时门禁仍有效。未校准的整人结构诊断不产生全身掩码。共享参数和 Reference KL 仍可能改变这个区域。查看 `credit.json` 的 `visibility_states` 与 `region_statistics`，以及回放记录中的 `post_mix_suppressed`、`protected_token_counts` 和正负方向的概率比。

检测器漏检进入组目录下的 `visibility_review.json`。独立复核时复制 `pending` 数组为新的 JSON 文件，逐项保留候选编号、区域、画布图像哈希，填写 `decision` 和非空的 `evidence`。判断可选 `visible`、`occluded_normal`、`missing_abnormal` 或 `insufficient_evidence`。使用 `review-visibility --group <组目录> --labels <复核数组.json> --output <新报告.json>` 核对完整性、策略和实际图像。只生成离线报告，不回写旧批次，不自动调用外部评分器。

`spatial-rl --post-update-samples 4` 对每组 8 张中的第 0、2、4、6 号候选复查，默认 0 关闭。使用首次回放缓存的旧策略均值和原轨迹，更新后按同一条件重新求值。在 `update-*.json` 的 `post_update` 查看每次转移的高斯 KL、token 概率比 5/50/95 分位数、超出 clip 区间的比例及有效区域的平均对数概率变化。KL 按 token 和通道取平均，区域统计按原掩码汇总，用于描述策略漂移。多轮回放均相对采样策略，不自动调节学习率。诊断会增加前向计算及 CPU 缓存。

### 去噪阶段干预

40 步采样时，`spatial-rl --sde-window` 要求 `cycle` 模式和单次回放。选 `early`、`middle`、`late`、`spread` 分别轮换 [5,9,14]、[18,22,27]、[31,35,39]、[9,22,35]。索引从 0 计，每组只选 1 步。按实际调度器剔除不满足 `0 ≤ next_sigma < sigma < 1` 的位置，窗口为空时停止。组内每个候选只回放 1 个随机转移。

对照时保持同一初始权重、条件及顺序、Prompt Bank、seed、更新次数和评分协议。逐候选检查 `credit.json` 的初始噪声 SHA256、种子和 `sde_intervention`，每组的 `sde_steps` 为实际采样位置。更换窗口必须使用新输出目录。未设置窗口时沿用原始调度。各阶段相对收益尚未验证，没有启用基于去噪阶段的区域权重。

### 独立消融与更新保护

在 `spatial-rl` 上按需单独启用下列参数，默认不改变损失混合或增加重采样预算。

- `--severe-mix preserve_negative` 仅适用于已开启复核的 SpatialFlow。严重区域改为 α min(区域优势,0) + (1−α) min(全局优势,0)，其他区域保持原公式。原有 `clip` 仍是基线。
- `--masked-min-valid 7` 示例要求至少 7 个有效观测。Masked GDPO 逐维只在有效项中归一化，缺失项贡献为零。记录有效下标、覆盖率及排除原因。身份项按可测人物聚合，正常遮挡、源身份不可用或检测失败单列，目标人物异常缺失需结合人数和评审证据才记零。缺失不一定随机，需要对照覆盖率和固定资格分。
- `--post-update-samples 8` 审计整组 8 张。仅监控时不回滚。另传 `--trust-limits <JSON文件>` 要求一次回放，自动审计全组。文件必须指定正数 `max_kl` 和 0 到 1 之间的 `lr_factor`，另可设 `max_ratio_fold` 和 `max_clip_fraction`。逐转移检查 KL、概率比和超界比例。越界时恢复可训练参数及 AdamW 状态，按因子降低学习率，写 `rejected.json`。审计异常恢复后终止。没有预设真实阈值。
- `--shuffle-pool` 从所列条件中按 seed 和批次索引无放回选取一批，跨批允许重复。使用 `--max-skipped-batches N` 限制无信号批次、待复核批次和被拒更新的替补总数，默认 0。替补使用新种子和新轨迹，不挑图混组。断点记录条件顺序、批号与已用次数。
- `--require-visibility-review` 拦截仍有待核区域的整批数据。独立标注只用于离线复核，不事后改写旧策略奖励。此开关、随机池、补采和回滚目前仅支持独立空间训练。

## Teacher 纠错

`correct` 对满足坏例选择条件的候选做一次纠错，可用 `--case-id` 指定候选。模式包括 `prompt_only`、`image_conditioned` 和实验性的 `mask_guided`。使用 `--teacher-lora` 和 `--teacher-sha` 锁定 Teacher，`--input` 依次接收合成清单、候选 Critique 和冻结 Rubric。

`correction-ablation` 对每个坏例固定 seed 和步数，比较原始提示词、通用质量提示词、指定部位、指定错误类型、完整修复提示词、加入失败图和使用其他样本反馈七种方式。局部蒙版引导另将编辑范围限制在失败图的目标区域。检查 `ablation.jsonl` 的逐项分数和门禁、`correction_comparison.png` 的对照图、`teacher_evidence.json` 的配对结论。日志中的 `method` 为中文名称，`arm` 保留历史标识用于校验。质量门和空间掩码均通过的完整提示词、加入失败图、局部蒙版修复样本才可写入 `corrections.jsonl`。单轮汇总的 `approved_arms` 只列 `training_eligible` 为真的方法，并核对提交的数据条数。

`segmented-review` 读取消融运行和上述输入三元组。它用已锁定的实例分割模型为两侧前景划定支持区，重新计算 Source A 背景门，并在新目录保留逐项证据。

## Correction SFT

`correction-sft --dataset <corrections.jsonl> --init-lora <父 LoRA> --init-sha <SHA256> --mode feedback_free --steps 5 --output <新目录>` 使用通过门禁且绑定 Y1 掩码的训练样本。模式 A 的选项为 `feedback_conditioned`，条件包括 Y0 和纠错提示。模式 B 的 `feedback_free` 条件为原图、姿态和原指令。

四种加权方式可用 `--weighting` 选择。默认 `region_balanced_v1` 在各有效区域内取均值，并保留错误区域外的全局监督。检查 `run.json` 的损失、梯度、数据与父权重摘要，以及重载 Checkpoint 后生成的 `smoke.png`。

独立纠错模型使用 `collect-corrector --dataset <已提交的 corrections.jsonl> --output <新语料.jsonl>`。可重复传入 `--dataset`，按源图、姿态、失败图和修复图的 SHA256 去重。再单独使用 `correction-sft --mode feedback_conditioned` 训练纠错 LoRA，需显式指定父权重、语料和新目录。收集语料不会训练或替换在线策略。单样本自动纠错至少需要两次可信低分，默认 `judge.repeat_count=1` 时不会仅凭一次判断产生训练对。

## Semantic Velocity Distillation

`distill` 读取同一份合格纠错数据，使用 `--init-lora` 和 `--init-sha` 锁定 Student，用 `--teacher-lora`、`--teacher-sha` 和 `--teacher-evidence` 锁定 Teacher 与对照证据。`--mode offline` 从加噪 Y1 选状态，`--mode on_policy` 从当前 Student 新采样的轨迹选状态。两路用相同的 latent、时间步和调度参数比较速度预测。

正式蒸馏使用有效配对证据，并由配置显式启用。小规模机制验证使用 `--mechanism-smoke`，其运行记录包含所用条件、轨迹来源、梯度与实际 Checkpoint。

每组 rollout 的候选目录另存 `masks.png` 与 `masks.pt`：前者并列 Judge 框与 SDPose 先验框、RGB 软掩膜、每个 latent token 的归属区域，后者保存量化的像素掩膜和 token 掩膜。`credit.json` 另记逐候选的区域优势。`update_spatial_policy` 传入 `diagnostics` 列表时，逐转移记录各区域的比值与损失。

## 语义纠错蒸馏 V2（SSCD，experimental）

V1 的 `distill --mode on_policy` 会在新轨迹上使用数据集已有的反馈，保留作历史对照。V2 只从清单读取 Source、目标姿态与原始指令。每次更新先用当前 Student 采样，再对本组最终图做 Gemini 盲评。Student 在训练与推理时都只看原始条件。只有冻结的 Hand Corrector 能看到本次失败图与纠错文本。

下面三个子命令都从 `scripts/train/train_semantic_feedback_rl.py` 进入。每步用新输出目录。评估和蒸馏会调用已配置的 Gemini 分组工作区及 SDPose 评测环境。

1. `hand-corrector --dataset <已提交纠错集> --init-lora <父LoRA> --init-sha <SHA> --steps <步数> --output <Teacher目录>` 只收通过独立门禁、有改善的可见手部。复用 feedback-conditioned SFT，在 `hand-corrector/` 存独立权重。根目录的 `corrector.json` 给出 `checkpoint.weights_sha256`，与 `hand-pairs.jsonl` 一起保留。
2. `teacher-eval-v2` 用未参与 Corrector 训练的条件评估。按相同 seed 和候选数比较 A0 原提示重采样、A1 通用增强、A5 父模型带反馈及专用 Corrector。每臂默认两张，先选通过质量门的候选，再按目标改善幅度选。另用原始 Student 的噪声与调度轨迹测试速度干预。检查 `teacher_evidence.json` 的 `summary.image_metrics`、配对胜率和实际图像。
3. `distill-v2` 要求配置中 `enable_velocity_distillation` 与 `enable_on_policy_distillation` 均为 true。训练和评估的 Source、Pose 组合必须互斥。传入原始评估文件和人工抽检 JSON。后者包含 `evidence_sha256`（评估文件的字节 SHA256）、布尔值 `approved`、实际抽检通过的 `approved_rollout_ids` 数组。抽检案例的 Corrector 与干预图均须通过质量门。V2 没有 smoke 绕过选项。

**正式证据门。** 三种方法都需要至少 64 个有可定位错误的不同 Source、Pose 内容 SHA 组合。相同条件取首个有效 seed 作为独立票，同时检查全部有效轨迹。两种统计下，每个对照均要求完整覆盖、改善胜率过半、中位差为正且过门率更高。另要求对应方法、掩码模式、gamma、时间窗口的干预图全部可比、过门率过半且中位改善为正。检查 `corrector_stable` 与 `intervention.stable` 可区分两种能力。计数只保证条件不同，不能推出人物或视频独立。多候选排序、严重度与配对改善使用 Gemini 的 `score_value`（无小数时用原分），保留离散解剖错误门及 `discrete_delta`。

以下是命令模板。两个阶段共享基座、Student 父权重、Teacher、评测器、采样配置与方法。可重复传入 `--manifest` 和 `--group-id`。

```bash
cli=scripts/train/train_semantic_feedback_rl.py
common=(--init-lora "$STUDENT" --init-sha "$STUDENT_SHA" --teacher-dir "$TEACHER_DIR" --teacher-sha "$TEACHER_SHA"
        --method residual --gamma 0.5 --sigma-window middle --sampler ode)
python "$cli" --config "$CFG" teacher-eval-v2 "${common[@]}" --manifest "$HELDOUT" --group-id "$VAL_ID" --output "$STUDY"
python "$cli" --config "$CFG" distill-v2 "${common[@]}" --manifest "$TRAIN" --group-id "$TRAIN_ID" --output "$RUN" \
  --teacher-evidence "$STUDY/teacher_evidence.json" --review "$HUMAN_REVIEW" --updates "$UPDATES"
```

**配对评分**。原始 8 张盲评只用于选择目标和生成反馈。修正或速度干预时，把本例 Y0 和待比较图一起匿名送评，使用同次评审的 Y0 分计算改善。原始反馈仍与轨迹绑定。评估和训练使用 `same_workspace_y0_v1` 签名，旧的分批评分不能用于放行。

**目标与时间步**。每次只选一种方法。所有查询共用 Student 的实际 latent、timestep 与 CFG 1.0。

| `--method` | 监督 |
|---|---|
| `feedback_aligned` | 错误区匹配 Corrector 速度，其余有效区域匹配初始 Student 速度。 |
| `transition` | 错误区与保持区分别匹配 Corrector 和冻结参考的转移。Euler 比较下一状态，SDE 使用采样器的均值和实际正方差计算解析 KL。 |
| `residual` | 同一 Corrector 和三张图，只改变反馈文本。以初始化 Student 为冻结参考，目标为 `v_ref + gamma * M * (v_feedback - v_neutral)`。错误区和保持区分别归一化，可信度和严重度只缩放纠错项。 |

`--sigma-window all` 先均匀选有可用状态的区间，再选步。按实际 sigma 从大到小以 2/3、1/3 为界，也可固定 `early`、`middle`、`late` 或按错误覆盖，例如 `--error-window fused_fingers late`。`--sampler sde` 在 `rl.sde_steps` 指定的所有步做随机转移，仅从这些步抽样。所选区间必须有有效转移。区间、gamma 和采样比例都待真实留出实验验证。

**数据与恢复**。默认每组 8 张，`--ratios 0.5 0.3 0.2` 对应已修复重度手部、普通纠错、正常保持。每组的 `buffer.json` 区分已验证、未修好、退化和正常样本。未修好与退化样本仅供分析。旧策略样本按 off-policy 处理，不能参加当前更新。KD 使用 Y0 轨迹及其掩码。训练组中可定位 Y1 的过门样本另存为已提交的 `corrections.jsonl`，可供 `correction-sft --mode feedback_free` 使用。恢复时追加 `--resume <checkpoint目录>`，使用新输出目录，`--updates` 为累计目标步数。

真实失败对默认 `pair_source=student`。可控退化对使用 `pair_source=local_deformation`，在同一已提交行的 `deformation` 中记录 `pose_backend=sdpose`、正确图 `image_sha256`、手框 `bbox=[x0,y0,x1,y1]`、关节点 `joint=[x,y,confidence]` 与像素位移 `offset=[dx,dy]`。`corrector.deform_hand` 对真实手部做局部连续形变，加载时按像素复算，仍需走相同质量门。

三种方法的 `--repair-weight` 与 `--keep-weight` 默认均为 1。前两种可以在评估与训练同时传 `--full-field` 复现原来的全场目标。正常样本始终只匹配冻结参考。每个 update 会记录分区 loss、梯度范数、KD 段 CUDA 事件耗时（毫秒）与总墙钟时间（秒）。`velocity-*.png` 按每个 token 的通道 RMS 绘制，记录中的 `max_rms` 对应灰度 255。残差模式保存目标相对冻结参考的速度差，其他训练模式保存目标与当前预测的差。干预图与 Y0 使用相同手框保存对照裁剪。

每个采样批次没有合格纠错时，默认再采最多 2 组（`--resamples`）。仍为空则记录 `attempt-*.json`，保持策略与优化器不变，重新取下一批。最多允许跳过 3 批（`--max-skips`），再失败以 `insufficient_corrections` 和退出码 2 结束。`sampling_cursor` 分开记录 groups、attempts、skipped，`updates` 只计真正执行的优化。恢复按 checkpoint 中的采样游标续取条件与 seed。Judge 失败、SHA 不匹配和数值异常仍会中止。

跨运行历史可用 `correction_buffer.historical_records([Path(run1), Path(run2)], statuses={"negative", "unrepaired"})` 读取。返回只读分析用的 off-policy 元数据，不能直接传给在线 loss。已通过的训练组可从 `group_corpus` 找到 SFT 语料，再按已提交数据协议加载。上游核对见[实现映射](../../../research/correction-distillation-v2/upstream_mapping.md)。

## 真实配对样本与单样本闭环

`build-real-catalog --selection <selection.json> --output <目录> --sdpose-python <SDPose 环境>` 把一对真实帧锁定为一个条件。`selection.json` 写明 `sample_id`、`prompt`、`upload_class`，以及 `source` 和 `target` 的路径、SHA256 与帧编号。

- `source.png` 保留 Source A 原像素，右边和下边按需补到 32 的倍数。
- `target.png` 默认使用 Source A 的原始有效宽高。同宽高比的不同尺寸目标帧会映射到源图内容尺寸，不兼容的宽高比直接报错。仅显式传入 `--max-tokens 1600` 等预算时使用旧的缩图策略。大图显存不足时不会自动降分辨率。
- `pose.png`：目标帧上两张 SDPose 人体渲染出的骨架，与目标画布同尺寸。
- 前景与背景：清单同时保存两侧的实例分割前景和 Source A 背景支持区；两帧须各检出两名合格人体。

如果使用旧清单，先检查 `canvas.target.resized_hw`。清单锁定后不会自动改变尺寸。要恢复原尺寸，请用原始图片在新目录执行 `build-real-catalog`，重新构建姿态、前景和背景支持，不能把旧生成图放大作为原尺寸结果。

导出的 `image.png`、`fixed/before.png`、`fixed/after_rl.png`、`corrected.png` 与评估图只保留有效内容。存在补边时另存 `*.canvas.png` 供训练、回放、评分及纠错使用。记录中的 `image` 是导出图，`canvas_image` 是可选的内部画布，纠错记录用 `export` 保存这两个字段，`generated` 仍绑定评分输入。框、掩码与采样轨迹的 RGB 哈希使用内部画布，叠加到导出图时先将框转成画布像素，再扣除 `valid_rect` 的左上偏移并裁到内容范围。`output_hw` 按高、宽排列。

`single-sample --catalog <条件目录> --sdpose-python <SDPose 环境的 Python> --output <目录> --rounds 3 [--init-lora <LoRA> --init-sha <SHA256>]` 在这一个条件上重复闭环。`eval_seed` 须在配置中显式给出，且不与任何 rollout 或纠错 seed 重合。每轮的阶段与产物如下。

| 阶段 | 内容 | 主要产物 |
|---|---|---|
| `rollout.attempt-NN` | 保存轮初策略的 `checkpoint-000000`；用 `eval_seed` 出一张无反馈图；G 张 on-policy rollout、Hydrogen High 评分与低分区重复评分；RGB 与 token 区域 mask、优势热力图；有有效信号时按配置的回放次数更新，预热步数跨轮累积 | `rollouts/`、`fixed/before.png`、`fixed/after_rl.png`、`replay_diagnostics.json`、`rollout.json` |
| `manifest.json` 等 | 桥接：核对每张 rollout 图的 SHA256、策略版本与条件一致后，写出带候选的条件清单、`judgments.jsonl` 和 `rubrics.jsonl` | `rollout.attempt-NN/bridge.json` |
| `correction.attempt-NN` | 选择重复评分中缺陷最稳定的候选，比较原始提示词重新生成、增加通用质量提示词、完整修复提示词、加入失败图、加入局部蒙版五种方式 | `ablation.jsonl`、`corrections.jsonl`、`teacher_evidence.json` |
| `sft.attempt-NN` | 有合格修正时，从本轮 RL 权重做无反馈 SFT | Checkpoint |
| `distill.attempt-NN` | 默认关闭。仅在显式启用且 Teacher 配对证据稳定时运行，on-policy 模式还需单独启用。证据不足直接跳过 | Checkpoint |
| `eval.attempt-NN` | 用 `eval_seed` 和 40 步依次渲染冻结基座、初始 LoRA、轮初策略、RL、RL+SFT、RL+SFT+蒸馏 | `eval.json`、`groups/<条件组>/` |

`rollout.json` 记录逐区域的候选数、均值、标准差、优势、损失与比值，各区域单独产生的 LoRA 梯度范数，每次转移的 Reference KL，更新的梯度范数、权重变化（按 attention 与图像 MLP 分组）和 Checkpoint SHA256。

阶段完成后写入 `<阶段>.stage.json`，重复运行同一命令会跳过已完成阶段。失败的阶段保留原目录并另开新编号，不覆盖已有产物。下一轮从最后一个通过门禁的策略开始：蒸馏有效时用蒸馏权重，否则用 SFT 权重；没有合格修正时用 RL 权重；无更新且无合格修正时沿用轮初策略。Judge 没有返回任何有效评分时整轮停止，并写入 `failure-rollout.attempt-NN.json`。

`eval` 的换种子结果只衡量同一条件。加入 `single-sample --holdout-catalog <独立条件目录>` 后单独写入 `holdout.attempt-NN`。入口检查组名、图片哈希和可用的视频、笔记、配对标识，恢复时校验目录清单与配置绑定。缺少身份标注时不能保证跨人物独立。单个留出条件无法验证整体泛化。

## 联合训练、队列和留出集

`joint` 支持 `--schedule alternating` 和 `summed`，按配置组合空间 RL、Correction SFT、速度蒸馏及参考 KL。运行记录含各项梯度范数和两两余弦。每次策略更新使用当前 LoRA 新生成的随机转移。输入按照启用的损失提供，包括 `--manifest`、`--group-id`、`--dataset` 和 SHA 锁定的 Teacher。

文件队列由 `queue-submit` 写入、`queue-run` 领取并处理。载荷为 JSON，`args` 放对应子命令的参数，`config` 可指定绝对路径。类型 `judge`、`teacher`、`dataset`、`rollout` 分别执行评分、纠错、合成数据和采样。带随机转移的 Rollout 需要在提交和领取时对齐策略版本。用 `queue-status` 查询结果，用 `queue-retry` 重新提交失败记录。

`eval --manifest <清单> --group-id <留出组> --init-lora <Student> --init-sha <SHA256> --steps 40 --seed <种子> --output <新目录>` 以原提示词和 Source、Pose 推理。添加 `--baseline-lora` 和 `--baseline-sha` 可与固定父权重进行同种子对照。查看输出的指标 JSON、图像和对比预览。

## 测试

本地 PowerShell 可运行定向测试。

```powershell
$tests = @(rg --files tests -g 'test_semantic_rl_*.py')
python -m pytest -q @tests
```

服务器可设置 `SEMANTIC_RL_TEST_DEVICE=cuda`，同时检查已安装 Diffusers 的实际 token 布局。
