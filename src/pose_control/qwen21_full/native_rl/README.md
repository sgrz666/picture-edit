# Native V6.2 / V7 在线 RL

从当前架构已提交的 Native SFT checkpoint 开始训练。入口按配置 schema 装配 V6.2 或 V7 Backend，V7 运行时仍按权重记录使用逐人物几何、Contact 和身份调制。每组候选共享同一任务的 Source、Prompt、人物绑定和 Canvas。默认每轮抽 4 个任务，每组生成 8 张图，每张图去噪 40 步。直接运行训练入口时，默认在索引 14（第 15 步）使用 Flow-SDE。区域 RL 和 V7 双人流水线按批轮换 5、9、14，通用双人流水线按批轮换 5、18、31。验证和独立 test 都用 40 步 ODE。Replay 以实际保存的 BF16 状态和动作重新计算 Native 特征和转移概率，首次 Replay 的 `|ratio - 1|` 上限为 `1e-4`。每轮最多回放两次，第二次起 PPO clipping 可产生约束。

训练范围由 `ParameterCatalog` 和所选 route 决定，包括启用的 Body、PoseLink 输出头，以及启用的双人 Interaction 输出头。学习率默认 `1e-5`，梯度裁剪 `1.0`，KL 系数 `0.001`。参考策略共享冻结的 Qwen 与 Native 编码器，单独保留 SFT 输出头；以相同状态、同方差的转移分布计算 KL。Native ODE 和 RL 的 velocity 走同一 V6.2 绑定入口，沿用 Qwen 原生 scheduler、VAE 和画布。

## 奖励与对照

- `--reward-profile legacy` 单人 Pose / ID / Background 为 `0.45 / 0.40 / 0.15`，双人 Pose / ID / Binding / Layout / Contact / Background 为 `0.27 / 0.23 / 0.18 / 0.13 / 0.09 / 0.10`。Pose 用 SDPose-Wholebody + YOLO11x，以 `geometry` 序映射 COCO17 计算 OKS，目标按置信度 `0.30` 固定可见点分母，候选漏点计零。双人 Pose 给较弱一人额外权重。Binding 比较正确与交叉的 ID 相似度，Contact 用已确认的 Part14 接触对和可见 COCO 关节代理。遮挡关系仍记为 `null`。
- 新双人运行使用 `0.7×逐人均分 + 0.3×最差人物分` 聚合 Pose、ID、Hands42、VLM 脸和 VLM 手。Hands42 先在各人物内对合格的手求均值。双人 `person_count` 在目标仅检出 2 人时要求候选有效人数恰为 2；当目标场景本身包含已确认的背景路人（`target_detections > 2`）时，要求两位目标人物均匹配且候选总人数处于 `[2, target_detections]`。人数项占非 VLM 权重的 5%，其余非 VLM 项同比缩放。身份交换按两人交叉脸分与对应脸分检查。
- 双人 `contact_status` 区分缺少证据、没有正接触标签、目标部位不可见和可评分的二维代理。未获资格的任务省略 Contact，该组优势融合按其余适用项计算。`--reward-profile dual-unlabeled` 明确移除 Contact 权重，非 VLM 其余比例为 Pose / Hands / ID / Binding / Layout / Background `20:15:15:15:5:5`，再留出上述人数份额。独立记录带接触标签子集的样本数和二维分。缺少生成侧深度或网格时保留相应的证据状态。
- `--reward-profile hands42` 把 SDPose 左右手各 21 点接入独立 Hands Reward。目标至少有 8 个有效手部关节时计入整图位置分。目标腕点有效、至少 7 个手指关节有效且手框对角线 ≥ 8 px 时，再按腕点对齐计算手指相对误差，以目标手框对角线归一化，Gaussian 的 σ 为 0.10。两项各占该手一半，手势不适用时用整图位置分。各只合格手等权，候选漏手、漏点或漏人计零。记录位置、手势和逐槽位 PCK。通用入口启用 SpatialReward 时默认用此 profile，其余情况默认用 `legacy`。
- ID 默认用 SCRFD + glintr100。Source 和目标都能按人体槽位绑定人脸时启用，候选漏脸计零。通用入口可指定 `--adaface-model` 与 `--adaface-rpe-extension`，仅在 rollout 使用 AdaFace-KPRPE，在固定 ODE 验证继续使用 glintr100。两个后端都按头部框一对一匹配，训练代码、模型、RPE 扩展与参考权重 SHA 进入训练签名。 [KP-RPE 论文](https://arxiv.org/abs/2403.14852) [仓库人脸识别对照](../../../../experiments/face-identity-reward-20261123/README.md)
- 背景默认用 `exp(-Masked L1 / 0.05)`，L1 归一到 `0..1`。单人、同源双人和独立双源统一以条件列表的第一张参考图 A 为背景源。双源的第二张图提供第二个人的外观，输出侧排除两个人。资格在 rollout 前固定。相同 Canvas 用像素恒等映射，同宽高比的内容框作等比重采样。排除 A 中所有已绑定的前景、目标各人前景和 16 px 边界，保留至少 10% 有效画布。A/B 背景差异不影响资格。无法对齐或缺少 mask 时记录原因。`--background-weight 0` 将该项从训练和 checkpoint 选点权重移除，评分日志继续报告背景指标。
- `--pose-only` 跑 Pose GRPO。`--aggregation sum` 先加权聚合全部适用的原始 Reward 再作组内标准化。`--aggregation gdpo` 使用 Flow-Factory v0.5.0 的逐项组归一化、权重和与采集批标准化。默认 `gdpo-guarded` 在标准化前抑制 std ≤ `0.001` 的奖励，并按当前适用的权重归一。整个批次无有效优势时跳过 optimizer。区域实验复用同一个 Flow-SDE、优势和更新内核。 [Flow-Factory v0.5.0](https://github.com/X-GenGroup/Flow-Factory/tree/ced2cd9b0465a2c9d733b9b8aed4d4351f950a22)

## SpatialReward-8B

`--spatial-model` 启用独立的 SpatialReward-8B 进程。通用和区域 RL 使用 `face-hand`，只评估 SDPose / SCRFD 定位的脸和手。源脸按 Native 人物槽位绑定，独立双源分别取对应的 Source A 或 B。源图是原图时，先把框还原到原始像素再裁剪。候选框限制在有效画布内，裁剪保持候选的原始像素。背景继续由 Source A 专用奖励评价。 [SpatialReward 论文](https://proceedings.mlr.press/v306/long26a.html) [官方模型](https://huggingface.co/SpatialReward/SpatialReward-8B)

- SC 比较对应源脸与候选脸，PQ 分别检查候选脸的五官结构和每只手的解剖。每个子分按 25 归一化，脸分等权融合 SC 和 PQ；当单分支不可评估时该分支计零并标记 `partial_unassessable`（双分支不可评估时标记 `unassessable`）。每个人的手分取 `0.5×均值 + 0.5×最低分`，再聚合逐人分数。独立的 `spatial_face` 与 `spatial_hand` 分别进入 GDPO，默认权重为 `0.10`、`0.15`，分别使用 SpatialReward 方差门。原融合分继续写到 VLM 明细用于诊断。严重区域缺陷将该区域的分数封顶为 `3/25`。
- 资格在 rollout 前从目标确定。脸需要对应源脸，且可用 `--spatial-min-face-px`（默认 `0`，小红书双人全身舞蹈实测推荐 `48 px`，覆盖 `65.6%` 训练任务并过滤 `<48 px` 远景糊脸；半身近景可用 `64 px`）避免 VLM 评分抖动（被过滤的小脸记入 `skipped_faces`，不影响 `glintr100`/AdaFace 身份奖励）；手需至少 8 个有效 SDPose 关节且手框对角线至少 `--spatial-min-hand-px`（默认 `24 px`，大规模建议 `36 px`），裁框锚定对应体腕并按 `min_aspect_ratio=0.75` 对称补足窄长手条避免截断腕部或出现过窄条带，被排除的小手计入 `skipped_hands`。候选手用至少 4 个有效关节定位，并记录跨人物手框重叠 IoU。可加 `--spatial-dual-scale-hand` 对每只手追加扩大至前臂的语境裁剪（`0.7×紧凑 + 0.3×前臂`，任一 `severe` 封顶 `0.12`），可加 `--spatial-interaction-crop` 对双人重叠/近手区新增 `0_1:interaction` 交互评价，可加 `--spatial-structure-audit` 以 65536 像素上限检查整图多肢体和错接（仅诊断）。
- 日志记录候选图 SHA、目标资格、原图／Canvas 裁剪框、SC/PQ 原始子分、严重程度、理由和模型返回的定位。模型定位以局部裁剪的 0～1000 坐标解释。单条 JSON 解析异常支持 `--spatial-parse-retries`（默认 `2`）次确定性单样本重试并计数；重试耗尽、错序、裁剪不符或应答缺失仍阻断该批更新。模型文件、Prompt、ROI 协议和环境都绑定到 run identity，旧训练按原快照续训。
- 启用后的默认权重是 `0.25`，其他奖励同比缩放。通用 `hands42` profile 的单人基础比例为 `30:20:25:15`（Body / Hands / ID / Background），双人为 `20:15:20:15:8:7:5`（Body / Hands / ID / Binding / Layout / Contact / Background）。`--spatial-weight 0` 保留评分用于观察。Guarded-GDPO 默认取 `max(0.005, --std-floor)` 作为 SpatialReward 的临时门槛，可用 `--spatial-std-floor` 固定校准值。日志记录每项的 std、实际阈值以及 `effective_weights`（配置权重、适用率、激活率、有效权重均值与占比）。 [GDPO](https://arxiv.org/abs/2601.05242)
- 通用入口的 ODE 门禁检查 Pose / ID、适用的 Hands 总分及局部手势分、双人检出率、最差人物分（`worst_person_pose/identity/hands`，默认容忍下降 `0.03`）、可选外观分（`appearance`），以及错误率上限（`id_swap_rate` / `identity_collapse_rate` / `person_count_error` 默认容忍上升 `0.02`，`spatial_severe_rate` / `structure_severe_rate` 默认容忍上升 `0.03`）。启用 SpatialReward 后还检查适用的 Background / Binding。评分进程默认 CPU、batch 2，可用 `--spatial-python`、`--spatial-device` 和 `--spatial-batch-size` 配置。

离线校准使用保存的图像。输入 manifest 的 `schema` 为 `native_rl_spatial_candidates_v1`，包含 `groups`。每组提供带 SHA 的 Native `condition`、`region_plan` 和有序 `candidates`。计划的 `target_rois` 从区域名（如 `0:face`、`1:right_hand`）映射到 Canvas 的 `[x0,y0,x1,y1]`，`source_faces` 为每个合格脸提供 `{source_index,box}`，其中 `box` 是源图 Canvas 坐标。独立双源记录 Native 的 `slot_sources`，如 `[1,0]`。每个候选提供 `{path,sha256,spatial_rois}`，其中 `spatial_rois` 是同名区域到候选 Canvas 框的映射。可从通用 `rollout.json` 或区域 `spatial.json` 提取这些记录。人工标注的校准样本用相同格式提供框及类别。

```bash
PY="$HOME/nihaochen/envs/qwen21/bin/python"
MODEL=/data/shangguanrz/models/rl/SpatialReward-8B
"$PY" scripts/eval/eval_native_spatialreward.py --model "$MODEL" --mode face-hand \
  --manifest "$MANIFEST" --repeats 3 --output "$RUN/spatial-face-hand.json"
```

正式训练前用正常手、多指、并指和自然遮挡的标注样本，核对严重程度和排序。离线以 `--repeats`、不同 `--batch-size` 检查评分稳定性。旧 `visual-linear`、`official`、`complementary` 可在离线入口显式指定作为整图历史对照。权重消融固定 face-hand 协议、SFT 父 SHA、评测器和预算。最终仍使用独立留出评审。

小红书区域入口 `experiments/xiaohongshu-region-sdpose-sft-rl/scripts/pipeline.py` 和共用区域 `scripts/run.py`、`scripts/rl.py` 接受相同的 `--spatial-*`、AdaFace 及 SDE 选项。默认沿用 `regional-legacy` 的权重，显式加 `--reward-profile hands42` 即使用通用单人比例。Body 继续用区域目标关键点评分，Hands 和 SpatialReward 复用共享实现。区域 AdaFace rollout 要求单人源图、目标图各有唯一可绑定人脸，候选漏检或多脸计零，留出评测照常用 glintr100。启动器可用 `--rl-python "$FACE/.venv/bin/python"` 单独指定 RL 解释器。已有区域实验按原快照复现，新对照使用新的实验根目录。

通用入口接入 AdaFace-KPRPE 时，使用已完成对照实验的 Python 环境和本地扩展。下列参数可添加到 `check-data`、`preflight`、`train` 或同配置 `resume`。

```bash
FACE=/data/shangguanrz/pic-edit-experiments/姿态估计/face
FACE_ARGS=(--adaface-model /data/shangguanrz/models/face/cvlface_adaface_vit_base_kprpe_webface4m
  --adaface-rpe-extension "$FACE/build/rpe/rpe_index_cpp.cpython-312-x86_64-linux-gnu.so")
"$FACE/.venv/bin/python" scripts/train/train_qwen21_native_v62_rl.py check-data --config "$CFG" "${FACE_ARGS[@]}"
```

## 运行

从仓库根目录执行，`CFG` 指向 Native V6.2 或 V7 SFT JSON。它要绑定完整 SFT `initialization` 及 SHA256、原视频或序列分组、Qwen model manifest 和冻结 latent cache。一个 run 使用一种条件 profile，可选 `single_2ref`、`dual_4ref` 或 `dual_source_5ref`。多 route 时用 `--route` 指定要继承的条件开关。`--models` 指定 AntelopeV2 的模型父目录。Qwen 用训练解释器，SDPose 通过 `--pose-python` 启动独立持久进程，默认使用项目的 SDPose 环境。每次进程启动加载一次模型，`--pose-device` 默认 `cpu`。Worker 异常会停止该批更新并写失败原因。

```bash
PY="$HOME/nihaochen/envs/qwen21/bin/python"
CFG=/absolute/path/to/native-v7-sft.json
RUN=/data/shangguanrz/pic-edit-experiments/native-rl-$(date -u +%Y%m%dT%H%M%SZ)

"$PY" scripts/train/train_qwen21_native_v62_rl.py check-data --config "$CFG" --groups-per-update 1
"$PY" scripts/train/train_qwen21_native_v62_rl.py preflight --config "$CFG" \
  --groups-per-update 1 --group-size 2 --steps 40 --eval-steps 40 --val-limit 1 --output "$RUN/preflight"
"$PY" scripts/train/train_qwen21_native_v62_rl.py train --config "$CFG" \
  --groups-per-update 1 --group-size 2 --steps 40 --eval-steps 40 --updates 1 --output "$RUN/pilot"
"$PY" scripts/train/train_qwen21_native_v62_rl.py preflight --config "$CFG" \
  --spatial-model /data/shangguanrz/models/rl/SpatialReward-8B --spatial-weight 0.25 \
  --groups-per-update 1 --group-size 4 --steps 40 --eval-steps 40 --val-limit 1 --output "$RUN/spatial-preflight"
```

正式训练需要 `experiment_mode=standard` 和按视频或序列隔离的 validation（同时拦截 train/val/test 间的 Source/Target RGB 泄漏，并在 `run.json` 输出跨集人脸相似度审计、各奖励资格覆盖率 `eligibility_coverage` 与跳过样本难度分布 `skipped_summary`，可用 `--min-identity/binding/hands/background/contact-coverage` 强制最低覆盖率）。扩大预算前在配置中准备独立的 `test` source，数据签名包含其 manifest，`test_tasks` 报告覆盖。训练与选点只用 train 和 validation 各自的结果。启动时打印 SFT 路径、SHA256、阶段和父链。通用 ODE 用独立的 `--eval-steps`，默认 40，配合同一 validation seed 生成 SFT 基线和 RL 候选。Replay 按目标 latent token 数分桶记录 KL 和 clipping，监控分辨率影响；可配 `--max-replay-kl`、`--max-replay-clip` 与 `--kl-stop-patience` 在 KL 或 clipping 饱和时提前终止该批 Replay 并在持续异常时停训，可配 `--sampling-mode stratified` 按接触/近手、遮挡与常规分层采样，可配 `--min-free-gib` 在磁盘空间不足前保存可续训 checkpoint 并暂停（不删任何图片或 checkpoint）。首轮 Global GRPO 可用 `--steps 40 --eval-steps 40 --sde-cycle 5 9 14`（并可与跨阶段 `5 18 31`、后段 `22 27 31` 对照）`--group-size 8 --groups-per-update 2 --validate-every 10`。可加 `--appearance-model <local-dinov2>`（默认 `--appearance-weight 0.08`）启用基于掩码/躯干对齐 DINOv2 的逐人物服饰与身体外观保持奖励（`0.7×均值 + 0.3×最差`）及双人外观互换审计。

以后做真实链路冒烟时，先核对验收过的 SFT 父权重与实验签名，按同配置完成 `preflight`，再用新输出目录运行 `train --updates 1` 到 `5`。检查实际 optimizer 更新、梯度、非零 Advantage、门禁、显存和续训。仅 `preflight` 时检查评分和 Replay 一致性。

### 双人约束与 RegionFM 消融

`--constraint-weight` 默认 0；可用 `--count-cost-weight` 与 `--swap-cost-weight` 分别控制人数错误与身份交换／坍缩（双人同脸）成本，并用 `--max-cost-advantage-abs` 限制扣分后的优势幅值，在 `rollout.json` 记录 `cost_diagnostics`（惩罚前后 Advantage 分布、触发率与均扣分）。高置信度人数成本过滤少于 4 个有效关节的噪点检出，并在目标双人框重度遮挡（`IoU >= --occlusion-iou`，默认 `0.55`）时抑制单人漏检误罚；身份交换与单槽坍缩成本均要求源双人脸区分度足够（`cos < 0.70`）且交叉增益达到 `--swap-margin`（默认 `0.20`）。不建议直接用 `constraint-weight=5` 做长周期训练，应从小权重起步并核对惩罚前后优势分布和梯度范数。

Native V7 通用入口的可选 `--region-fm-weight` 与 `--region-fm-manifest` 复用 `region_balanced_v1` 的区域 Flow Matching。manifest 的 schema 为 `native_rl_region_fm_v1`。每条 `pairs` 记录 `source`、`index`、`condition_sha256`、`target_rgb_sha256`，并确认 `source_a_appearance_ok` 与 `source_a_background_ok`（独立双源 `dual_source_5ref` 还必须确认 `source_b_appearance_ok`）。只接受配置中合格的训练对及有背景支持的区域侧车。支持 `--region-fm-pairs-per-update` 按轮内确定性乱序抽取多对微批累加（不增加峰值计算图显存），并在 `replay.json` 记录 `rl_grad_norm`、`region_fm_grad_norm`、梯度比例 `region_fm_grad_ratio`（$\rho$）与梯度余弦，可用 `--region-fm-max-grad-ratio` 限制 RegionFM 梯度相对 RL 的上限。单独对照 `--region-fm-weight 0` 与启用该项的结果。设计借鉴在采样状态以外加入数据分布正则的思路。 [DDRL](https://arxiv.org/abs/2512.04332)

### 独立视觉选点

通用入口把通过 ODE 门禁的 checkpoint 及其逐图报告写入 `summary.json` 的 `visual_review`，续训保留前段候选。即使专用指标综合分未高过 SFT，也可参与独立视觉评审。原有 `selected` 仍提供专用指标的自动选择结果。

```bash
"$PY" scripts/eval/select_native_rl_checkpoint.py prepare --run "$RUN/pilot" --output "$RUN/visual-review.json"
"$PY" scripts/eval/select_native_rl_checkpoint.py select --review "$RUN/visual-review.json" \
  --scores "$SCORES" --output "$RUN/visual-selection.json"
```

`$SCORES` 使用 `schema: native_rl_visual_scores_v1`，`review` 指向同一份评审清单的 `{path,sha256}`。`evaluator` 填 `{kind,protocol}`，`kind` 可用 `human_blind` 或 `editreward`，后者附带权重清单的 `model_manifest` 文件引用。盲评时只向评审展示固定条件和隐藏了 checkpoint 来源的图像。对 SFT 和所有入围模型，`candidates` 各填一条 `{id,scores}`，`scores` 按清单图像顺序记录 `{image_sha256,score}`，分数在 0～1。命令核对候选和 ODE 报告的 SHA，再比较独立视觉均分。最高分超过 SFT 至少要满足 `gain > --min-gain`，默认 `--min-gain 0`。独立选点写入新文件。

### 断点续训

Checkpoint 默认每 5 个有效更新保存一份，由 `--save-every` 修改。`update-*.commit.json` 绑定权重 SHA 与计数，checkpoint 内保存模型、AdamW 的 moments、采样和 RNG 状态、ODE 门禁状态及尚未回放完成的组。`resume` 使用原有 SFT 配置和相同训练参数，写入新目录。旧的仅权重快照继续用于推理或历史对照。

```bash
COMMON=(--config "$CFG" --groups-per-update 2 --group-size 2 --steps 40 --eval-steps 40 --updates 10)
"$PY" scripts/train/train_qwen21_native_v62_rl.py train "${COMMON[@]}" \
  --stop-after-updates 5 --output "$RUN/first"
CKPT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"]["path"])' "$RUN/first/summary.json")
"$PY" scripts/train/train_qwen21_native_v62_rl.py resume "${COMMON[@]}" \
  --checkpoint "$CKPT" --output "$RUN/resumed"
```

背景默认复用 Native Source A / target 前景和 Canvas 的绑定。可选 `--background-index` 补充 Source A 前景，索引用 `schema: native_rl_background_index_v1`，`entries` 按 `source_id → pair_id` 存每条记录。记录含 `source_rgb`、`target_rgb` 和 `source_mask` 的 SHA256 文件引用，`source_mask` 使用 Source A 原图坐标，并与原 Native mask 取并集。若显式给出 `background_alignment`，`method`（`identity` 或 `content_resize`）、`canvas_id` 及 Source/target SHA 必须与 Native 绑定一致。

`--updates`（也可写 `--optimizer-updates`）按实际 `optimizer.step()` 计数，旧版命令的预算需按新语义重算。`rollout_batches` 包括零优势批，`generated_images` 统计训练候选，`replayed_transitions` 统计参与成功更新的转移。`--max-rollout-batches` 默认是更新预算的 5 倍，用于限制无有效优势时的生成成本。

`run.json` 记录模型、数据、人物、评估器 SHA 和固定资格。`rollout-*/rollout.json` 记录候选分数、PCK、ID 缺失、Swap、接触适用率、优势和样本图。`rollout-*/replay.json` 有 ratio、clip fraction、KL、梯度范数和显存。需要离线审计单步状态时加 `--keep-replay`。固定 ODE 图和逐样本指标在 `ode-*/` 与对应 JSON。

两条入口都记录 `reward_diagnostics`。组内 `correlations` 是原始分的 Pearson 系数，常数项记为 `null`。`cancellation` 在最终标准化前按候选计算，用 1 减去融合向量的 L1 除以各加权分量 L1 之和，向量都先减去组内均值。没有有效分量时记为 `null`。`fused_rms` 和 `component_rms_sum` 同时报告信号大小。`low_variance` 按分项记录适用组数、低于或等于门槛的组数和比率。区域入口把同一结构写进逐批 `reward-diagnostics.json`，包括零优势批。诊断只观测当前融合，权重保持固定。

`SDPoseWorker` 与 `SpatialWorker` 子进程默认注入 `PYTHONNOUSERSITE=1`，防止宿主机 `~/.local` 用户包污染环境；主进程进度输出捕获 `BrokenPipeError`，避免 SSH 或管道断开导致已完成的训练步在写 `summary.json` 前异常中止。

### 大规模双人自动化流水线

跨段大规模双人 RL 统一使用 `scripts/train/run_native_v7_dual_rl_pipeline.py` 编排 `prepare → check-data → preflight → train（断流自动跨段 resume 至独立 output/segment-XXX）→ eval-test`：

```bash
nohup env PYTHONNOUSERSITE=1 "$HOME/nihaochen/envs/qwen21/bin/python" -u \
  scripts/train/run_native_v7_dual_rl_pipeline.py run \
  --exp-root /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/<exp_name> \
  --sft-config /abs/path/to/S3-ready.json \
  --sft-checkpoint /abs/path/to/committed_sft.pt --sft-sha256 <sha256> \
  --policy-gpu 2 --reward-gpu 0 --updates 100 --groups-per-update 2 --group-size 8 \
  --background-weight 0.14 --spatial-weight 0.25 \
  --spatial-min-hand-px 36 --spatial-min-face-px 48 \
  > /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/<exp_name>/logs/launcher.log 2>&1 < /dev/null &

# 随时查询状态（锁文件进程存活、当前段、最新 commit / replay / ODE 门禁）
env PYTHONNOUSERSITE=1 "$HOME/nihaochen/envs/qwen21/bin/python" \
  scripts/train/run_native_v7_dual_rl_pipeline.py status \
  --exp-root /data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/<exp_name>
```

流水线启动前强制校验 SFT `.commit.json` 与 `--sft-sha256`、检查双卡空闲显存、持独占文件锁 `pipeline.lock`、直接重定向日志到文件不经 `tee`，并在训练终态后自动在独立 `test` 集上完成 SFT vs RL 量化对比与 4 列拼图。

## 自动验证

```bash
NATIVE_RL_TEST_DEVICE=cuda "$PY" -m pytest -q tests/test_native_v62_rl.py tests/test_native_rl_resume.py
```

Qwen 集成测试使用小型真实 transformer 和 scheduler，验证 ODE、BF16 Replay、冻结参数和 KL。断点测试使用真实共享训练循环和小型合成策略，比对连续更新 10 次与更新 5 次后（Replay 组中间）暂停再恢复后的权重、AdamW、采样顺序和计数。真实任务的效果对照使用对应 SFT 基线及独立留出集。

## Native V9.1.1 双人在线 RL（生产级重构）

Native V9.1 / V9.1.1 通过统一 Backend 协议（`native_rl/backend_protocol.py` + `native_v91/training/backend.py` 的 `NativeBackendV91`）接入共享 `NativeRollout`、`Replay`、`Policy` 与 `Reference` 数学内核：

- **统一入口**：`scripts/train/train_qwen21_native_rl.py` 与跨段自动化编排 `scripts/train/run_native_dual_rl_pipeline.py`（自动适配 `--arch` 为 `native_full_v91`，支持 V6.2 / V7 / V9.1 / V9.1.1）。
- **三种条件模式**：完整支持 `single_2ref`、`dual_4ref` 与 `dual_source_5ref`；强制启用 `Body`、`PoseLink`、`Interaction`、`ContactHand` V3、`NativeFaceIDAdapter`（Identity-Only）、`DenoiseControlCoordinatorV91` 与 Unified Native Attention Capture，并剔除 `target_rgb`。
- **分模块策略 Profile（`native_rl/policy_profiles.py` + `ParameterCatalogV91`）**：支持 `geometry-only`、`hand-only`、`faceid-only`、`local-only`、`joint-heads`（大规模默认）与 `joint-heads-gated`。初始建议学习率：`body`/`poselink`/`interaction` `5e-6`，`hand`/`faceid` `1e-5`，gate `1e-6`（SDE 预设：`early=(5,9,14)`、`distributed=(5,18,31)`、`detail=(22,27,31)`）。每次更新执行冻结权重审计并记录分模块梯度、更新幅度与 `kl`/`max_ratio_error`。
- **Reward Profile 与 SpatialReward 模式（`face-id-hand`）**：`v911_dual` 配比为 `pose 20%`、`hands 15%`、`identity 20%`、`binding 10%`、`spatial_hand 15%`、`spatial_face 10%`、`layout 5%`、`background 5%`，独立 `person_count`/`identity_swap`/`identity_collapse` Cost 约束；SpatialReward-8B 在 `face-id-hand` 模式下仅评 Face ID SC 与 Hand 解剖/畸形 PQ。
- **扩展回归验证**：运行 `tests/test_native_v91_rl_*.py` 与既有 V6.2/V7/V8/V9/V9.1/V9.1.1 套件（共 130 项）。正式大规模训练（E4）前须先产出并严格校验双人 FaceID SFT 已训练父 checkpoint（禁止直接用 `completed_updates=0` 的 init 权重启动正式长训）。
