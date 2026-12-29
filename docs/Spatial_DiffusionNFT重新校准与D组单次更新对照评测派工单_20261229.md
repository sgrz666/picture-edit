# Spatial DiffusionNFT 重新校准、D 组单次更新与对照评测派工单

**本轮只回答两个问题。** 新奖励规则在真实 Qwen-Image-2.1 上能否产生一次可回读的手部更新？同一条件下，更新后的手指畸形是否减少，身份、姿态和背景有没有退步？

> 执行 Agent 按 01–04 顺序完成。校准用 4 个训练条件，第 5 个条件只做一次 D 组更新。更新获接受后，用本次新权重、实际父权重和 SFT 跑完 20 对近景与 4 对回归，交付匿名逐手盲评和证据目录。指挥负责复审和是否扩训的决定。禁止 U02、正式六组训练、发布权重和独立 test 出图。失败时保留原始证据，不换题、换 seed 或放宽阈值。

本单承接 [05 离线复审](Spatial_DiffusionNFT奖励与区域保护修复离线验收报告_20261229.md#8-05-指挥复审后补修人数判定05a-与-05b-离线验收)。按 [仓库约定](../AGENTS.md)、[配对与 RL 规范](PAIR_DATA_AND_RL_SPEC.md) 和 [SDPose 规范](SDPOSE_POSE_EVAL_SPEC.md) 执行。下文以 [训练入口](../scripts/train/run_diffusion_nft.py) 和 [D 组单次更新配方](../src/pose_control/qwen21_semantic_rl/nft_ablation.py#L416) 为准。

| 阶段 | 新生成量 | Gemini 视觉组评 | 可保留的更新 |
|---|---:|---:|---:|
| 训练侧速度校准 | 4 × 8 = 32 张 | 4 组 | 0，四次试算全部回滚 |
| D 组隔离更新 U01 | 1 × 8 = 8 张 | 1 组 | 最多 1 次 Adam |
| 三组固定条件评测 | 24 × 3 = 72 张 | 0 | 0 |
| 逐手盲评 | 复用上述 72 张 | 0 | 0 |

**外发范围**　启动真实评分前确认用户授权覆盖下表 5 组和现有账号预算。每组仅按 `group-face-hand-v1` 提交源图 A、目标骨架、8 张候选整图、8 张细节图、脸和手各一张对照板，要求读齐 20/20。GT、留出图、私有映射不外发。视觉组评共 5 次，协议内数值修复另记。合并各进程用量，守住已授权额度与配置上限，遇到账单不明、配额不足或权限拒绝即停。禁止切换账号、另购额度或重复提交已计费组。

## 01　冻结输入和版本

先在本地 `git fetch origin main` 并核对提交。执行基线 `5dcdfee38fe69d1ff94cbfcd03b2aa517b7f5254`，核查后续相关改动。服务器主仓派工时为 `205f756a`。从核准的 Git 提交导出干净代码快照，用 `scp` 投递到本次新目录，校验 SHA 和依赖，从快照根运行。历史目录只读。先核对可用 GPU、磁盘和现有进程。不要覆盖其他任务或改共享环境。

**启动前回报**　写明快照 SHA、GPU、环境、配置、父权重路径与 SHA256、训练阶段、上游初始化和评测器版本。核对同一分支是否有更新且通过验收的父权重。若与下列锁定值冲突，把差异交指挥复审，禁止静默换父。全轮固定同一父 SHA。以下为派工时在 `sg` 实读的值，开跑前重新计算。

| 角色 | 定位 | SHA256 |
|---|---|---|
| Qwen-Image-2.1 基座清单 | [模板](../configs/semantic_feedback_rl_face_hand.yaml) 的 `base_sha256_file` | `12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139` |
| Stage 2 Spatial 第 2 步 | `$RL/semantic-feedback-flow-rl/runs/stage2-spatial-20261211T124345Z/checkpoint-000002` 下的 LoRA | `cae146aebe6b9e040c2a2fc700d8b34a26e22234863b1a4de6f325667c326d5f` |
| Stage 4 SFT-B 第 5 步 | [祖先清单](../configs/semantic_feedback_nft_lineage.json) 的 `sft.path` | `090c7c4d44fe3c849f7354fb72204fce33ec1080ee653b6a0c65ea5ab00695d3` |
| Stage 5 Joint 第 3 步 | 同清单的 `joint.path` | `fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0` |
| 语义 RL Step 16，训练父权重 | `$H/to-16/checkpoint-000016/pytorch_lora_weights.safetensors` | `010651a26fc60bd0e6dcd4b95dbf883b45a5177800273f8816b8d595344ff388` |

Stage 2 从 seed 42 初始化。沿 `.commit.json` 核对上表各次初始化，Step 16 的直接父为 Step 15。Step 16 提交摘要为 `cce995f8ed324ce2a27c380000e5f159ce7e73cfb9a96f782deff7a35ae9004f`，加载后的张量摘要为 `5fb12afc7a63b3b8f882b3a6b1c4ecf5900d7eac0b370f08294b024f8dd1ccfd`。本轮只训练 DiT LoRA，历史隔离 U01 和 Native V7/Bilibili20k 权重均未接入。调用 [verify_base_manifest](../src/pose_control/qwen21_semantic_rl/runtime.py#L28) 逐文件校验基座。

**本轮预选样本**　只依据目标几何和既有使用记录选样。五对都属于 train、双人近景、两张可测脸、四个手部区域。校准涵盖手掌尺度差异和一组近距离交互。U01 另选带交互框的一对，交互框不保证存在可评分的接触。

| 用途 | pair_id | 首个 seed，连续取 8 个 | manifest 文件 SHA 前 12 位 |
|---|---|---:|---|
| 校准 1 | `pair_379_680ce28c` | 2026122900 | `9e71fe745b07` |
| 校准 2 | `author7_pair_014_6a1555d9` | 2026122908 | `90e2a13b376d` |
| 校准 3，交互 | `author4_pair_661_645a2c01` | 2026122916 | `78973bb9b096` |
| 校准 4，大手近景 | `author5_pair_112_66854af8` | 2026122924 | `f2216171f7da` |
| D 组 U01，交互 | `author4_pair_368_643a71f7` | 2026122932 | `4450c3fbbef4` |

按下方 `pool.json` 的完整 `manifest_sha` 验证训练与验证文件。核对 `splits.lock.json`、note、帧、RGB SHA 和历史调参记录。派工时五对未见于旧五臂主运行的 bank 索引、上轮两对校准及任务 715。五对共 10 个不同源图与目标图文件摘要，和两套留出图无交叉。未验证作者或人物身份完全互斥。独立 test 只用 ID 与已有摘要做排除检查，不读取图像、评分或选点。

### 命令准备

在 `sg` 新建 `/data/shangguanrz/pic-edit-experiments/RL/双人空间奖励重新校准与D组单次更新对照-<UTC时间戳>/`，以绝对路径导出 `RUN`，创建 `input/`、`logs/`、`report/` 和 README。输出子目录由各命令首次创建。实验专用脚本保留在该实验的 `scripts/`。下列 Bash 片段分阶段运行，日志单独写在 `logs/`。不要把整篇命令一次性执行。

```bash
set -euo pipefail
test -n "$RUN"
RL=/data/shangguanrz/pic-edit-experiments/RL
H="$RL/group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z"
POOL="$RL/人脸手部空间强化学习五组消融-20261220/phase1-data-20261221T0350Z/pool.json"
export CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21
PY="$CUDA_HOME/bin/python"
SP=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
AGY="$H/bin/agy"
AH=54665b3dac7445b08a0c2807e6db12de03ff5872e3d3adb59f8a0a8b1ead9c78
CFG="$RUN/input/联合D组.json"
LIN=configs/semantic_feedback_nft_lineage.json
CLI=("$PY" -B scripts/train/run_diffusion_nft.py)
CORE=(--config "$CFG" --pool "$POOL" --lineage "$LIN" --agy-version agy-1.5.30 --agy-sha256 "$AH")
ONE=(single-group-accept "${CORE[@]}" --agy-bin "$AGY" --sdpose-python "$SP")
IDS=(pair_379_680ce28c author7_pair_014_6a1555d9 author4_pair_661_645a2c01 author5_pair_112_66854af8)
DID=author4_pair_368_643a71f7
printf '%s  %s\n' "$AH" "$AGY" \
  2073635bb6d33e8155e4e7dc89708d0493cc7416c2c9eea44b174f3e4ff79ea2 "$POOL" \
  f7cf57536d6e81a7f21a801deba7f5053660505616d671e84d99c07d944d71d4 "$(dirname "$POOL")/splits.lock.json" | sha256sum -c -
```

**显式生成实验配置。** 服务器默认 `~/.local/bin/agy` 的 SHA 与本轮不符，固定使用上面的 `$AGY`。原模板两个修复开关均为 `legacy`。在快照根运行以下代码，绑定新路径并实算评分签名。保留模板原件。离线报告用全零 CLI 摘要举例，不能拿来锁真实评分。

```bash
"$PY" -B - "$CFG" "$RUN" "$AH" <<'PY'
import json, sys, yaml
from pathlib import Path
from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.nft_scoring import scorer_signature
dest, root, cli_sha = sys.argv[1:]
cfg = yaml.safe_load(Path("configs/semantic_feedback_rl_face_hand.yaml").read_text(encoding="utf-8"))
cfg["region"].update(count_dispute_policy="duplicate_box_review_v2", reservation_policy="pre_eligibility_union_v1")
cfg["output_root"] = root
cfg["judge"]["cache_root"] = str(Path(root) / "评分缓存")
with open(dest, "x", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)
c = load_config(dest)
s = scorer_signature(c, "joint", "agy-1.5.30", cli_sha)
if s["schema"] != "gemini_nft_scorer_v4" or s["signature_sha256"] != "2efd581d1f587b5281490182639799f2eb37bab57a23fa07a720ed6a0784f6fe":
    raise RuntimeError("评分签名不匹配")
print(c.signature(), s["signature_sha256"])
PY
"${CLI[@]}" preflight --config "$CFG"
"${CLI[@]}" dry-run --config "$CFG" --arm D
```

默认预检只显示 `TEMPLATE_ONLY`。干跑外发、真实采样和更新均为 0。重跑 [离线报告第 7 节](Spatial_DiffusionNFT奖励与区域保护修复离线验收报告_20261229.md#7-可复跑验收命令) 的本地回归和历史审计，另核对服务器 CUDA 相关测试及环境。固定 `gemini-helium-high@agy-1.5.30`、沙箱、`expected`、排名权重 0。评测用 SDPose-Wholebody + YOLO11x、geometry 134、置信度 ≥ 0.30、SCRFD 与 glintr100。固定目标资格和有效画布，原图只补齐至 32 的倍数，不缩放。所有采样均为 40 步 ODE。

## 02　重新校准

先生成四份采集计划。`--prepare-only` 会加载模型和评测器，不采样、不外发。逐份核对 `collection_plan.json` 的组 ID、seed、条件摘要、评分签名、`validation_lock` 和初始 Old 策略版本 `c6a003aeddc42c26be8ffd7bf59a911fa1ae5821f6ba97a452f6526dd6d5ea24`。五次运行共用一份验证规则和评测器身份。

```bash
for i in 0 1 2 3; do
  n=$((i+1))
  "${CLI[@]}" "${ONE[@]}" --calibration-sample --prepare-only \
    --pair-id "${IDS[i]}" --seed "$((2026122900+8*i))" --output "$RUN/校准计划$n"
done
```

核准上述计划后，逐组采集。下面以第 1 组为例，每次验收当前组再把 `i` 改为 1、2、3。若中断，先核对已提交的 bank 和账单，只处理未完成且确认未计费的组。

```bash
i=0
n=$((i+1))
"${CLI[@]}" "${ONE[@]}" --calibration-sample --allow-single-group-acceptance \
  --pair-id "${IDS[i]}" --seed "$((2026122900+8*i))" \
  --lock "$RUN/校准计划$n/collection_plan.json" --output "$RUN/校准采集$n"
```

每组核对 `bank_ref.json`、`bank.commit.json`、`nft_receipt.json` 和判分原答。要求 8 个 seed 与匿名编号、轨迹、画布图及有效区图 SHA 逐一对应。确认 `purpose=calibration`，8 条 ODE 轨迹均来自锁定的 Old，读图 20/20，零提交更新。检查组内有可用局部信号。评测器异常或签名冲突时停批，不能补零分。

**四组齐备后，按顺序合成 JSON 数组。** [校准入口](../scripts/train/run_diffusion_nft.py#L287) 读取文件字节 SHA。此处省略 `--arm`，传 `--arm D` 会切换到正式 8 条件配方，单组验收无法使用其结果。

```bash
BANKS="$RUN/input/四组校准记录.json"
CAL="$RUN/逐位置速度校准.json"
"$PY" -B - "$RUN" "$BANKS" "${IDS[@]}" <<'PY'
import json, sys
from pathlib import Path
from src.pose_control.qwen21_semantic_rl.rollout_bank import verify
root, dest, *ids = sys.argv[1:]
refs = []
for n, gid in enumerate(ids, 1):
    ref = json.loads((Path(root) / f"校准采集{n}" / "bank_ref.json").read_bytes())
    committed = verify(Path(ref["path"]), ref["sha256"])
    binding = committed["binding"]
    plan = json.loads((Path(root) / f"校准计划{n}" / "collection_plan.json").read_bytes())
    if not (gid == ref["group_id"] == binding["group_id"] == plan["group_id"]
            and binding["purpose"] == "calibration" and binding["sde"] == []
            and binding["seed"] == plan["seed"] == 2026122900 + (n-1)*8
            and binding["policy"] == plan["policy"] and binding["condition"] == plan["condition"]
            and binding["scoring_sha256"] == plan["scorer"]["signature_sha256"]):
        raise RuntimeError(gid)
    refs.append(ref)
if len(refs) != 4 or len({r["sha256"] for r in refs}) != 4:
    raise RuntimeError("校准组不完整或重复")
with open(dest, "x", encoding="utf-8") as f:
    json.dump(refs, f, ensure_ascii=False, indent=2)
PY
BANK_SHA=$(sha256sum "$BANKS" | cut -d' ' -f1)
"${CLI[@]}" calibrate-limits "${CORE[@]}" --bank-list "$BANKS" --bank-list-sha256 "$BANK_SHA" \
  --exclude-pair-id "$DID" --p95-multiplier 3 --max-multiplier 2 --output "$CAL"
```

**校准通过条件**　[速度校准](../src/pose_control/qwen21_semantic_rl/nft_calibration.py) 必须为 `nft_velocity_calibration_v2`、`train_only`、`verified_gemini_ode_banks`。每个条件从同一父权重试算后回滚，确认父张量摘要不变、Adam 状态清空、提交更新数为 0。位置 0–39 每处恰有 32 个实测值，共 1,280 个。逐位置核算 `max(3 × P95, 2 × max_observed, 1e-6)`，拒绝占位常量、非有限值和缺测。记录文件 SHA 和内部 `calibration_sha256`，两者分列。保留每组耗时、显存、评分账单和校准摘要。禁止复用 12 月 26 日的 v1 校准。

## 03　D 组真实更新一次

[预检和实际运行](../scripts/train/run_diffusion_nft.py#L463) 用两个新目录。固定 `joint`、Rank 32、BF16、Adam、学习率 `1e-5`、β 和 clip 均为 1、参考权重 `1e-4`、整图占比 0.35。每张候选取 4 个不同的内部位置，分层采样，阶段权重 `uniform`。D 保持 `anomaly_guard=False`，新版人数规则仍截断待复核候选的正整图优势。保留原始人数分及负优势。

```bash
UPDATE=("${ONE[@]}" --pair-id "$DID" --seed 2026122932 --calibration "$CAL" --run-eval)
"${CLI[@]}" "${UPDATE[@]}" --prepare-only --output "$RUN/D组预检"
LOCK="$RUN/D组预检/acceptance_manifest.json"
```

核对 `$LOCK` 中 D 组 `1×8×4×1`、父权重、训练对、`scoring.reward_protocol`、校准摘要和 `production_eligible=false`。比对预检与四组校准的 `validation_gate_lock.json`。留出清单按池中顺序，以仓库 `sha256_json` 对各套 manifest 文件 SHA 数组计算摘要。20 对近景应为 `e496537b1d2a0873d2cc485decb02dbd8096d7ca324d534ffa1911833ed43cde`，4 对回归应为 `3eebb2d7a1f5cd4a3298ab314df16baf16d59c3f4a84ca7bb0795de42a35b994`。归档锁文件及摘要，实际运行重新构建并比对。条件和预算通过后只执行一次。

```bash
OUT="$RUN/D组单次更新与三组评测"
"${CLI[@]}" "${UPDATE[@]}" --allow-single-group-acceptance --lock "$LOCK" --output "$OUT"
```

- **更新证据**　检查 `task4_train_step_report.json`、`acceptance.sqlite`、评分回执和梯度明细。应有一次组评、8 条新轨迹、32 次反传、一次 Adam 提议。全组 8 张各审计 1 个预选位置，实际覆盖 8/32。逐张列出位置、速度 MSE、上限和是否通过。不得写成 32 个位置全检。
- **手部是否学到信号**　列出四个手位的可测数、拓扑分是否有效、正负优势、实际权重、梯度范数和冲突区域。分开报告脸、手、交互、整图及参考项。抽查候选人数判定与保留区。没有争议或没有接触证据就写未触发。若手部梯度为零，单列为手部验证未通过，即使总体更新被接受也不宣称有效。
- **权重证据**　通过要求 `accepted=true`、`step=1`、损失有限、`gradient_norm` 和 `delta_l2` 有限且大于 0、参考摘要不变、新 LoRA 摘要不同、`readback_bit_exact=true`。记录 `checkpoint_u01_isolated` 绝对路径、文件 SHA、张量摘要与提交摘要。被拒绝时核实回滚和零提交，保留证据后结束，不追加更新。
- **中断处理**　若已生成有效 U01 但评测中断，先核对账本、提交标记和三方权重。只用原锁与本次 U01 在新目录补评，复用 [run_eval_arms](../src/pose_control/qwen21_semantic_rl/evaluation.py#L308) 与 [evaluate_combined_gate](../src/pose_control/qwen21_semantic_rl/nft_validation_gate.py)。不重跑更新，不覆盖已有目录。提交状态不明时先对账。

## 04　对照评测和独立逐手盲评

**量化评测随上条命令自动执行。** 使用 `eval_validation_20/eval.json` 和 `eval_regression_4/eval.json`，分别核对 60 张和 12 张新图。每对按实际文件 SHA 核实 `parent`、`sft`、`arm_d_u01`，第三组必须是本轮保存的新权重。训练的 8 张候选属于更新前的 Old，不能用来代表 U01。

固定 `eval_seed=20261214`。同对三组共用源图、实际目标骨架、原提示词、初始噪声 SHA、条件 SHA 和 40 步 ODE 时间表。背景只比较 Source A 的可靠区域。生成和评分都不读取目标 B 的 RGB 作参考，目标骨架用于生成，目标几何用于姿态评分。评测关闭训练评委。源图和目标各自保留原像素，损失排除 padding，交付图按有效区裁回。

对近景和回归分别计算 U01 减父权重、U01 减 SFT 的逐对差值，给出共同可测数、均值、胜平负和最差案例。四项比较都要通过 [原有门禁](../src/pose_control/qwen21_semantic_rl/nft_validation_gate.py#L21)。核查覆盖率、共同可测数、相对基线覆盖不减少，不能只看均值。

| 各项均为越高越好 | 20 对近景，最大均值降幅 / 最少共同可测 | 4 对回归，最大均值降幅 / 最少共同可测 |
|---|---|---|
| glintr100 身份余弦、Source A 背景 | 0.03 / 16 | 0.04 / 3 |
| Pose OKS、Hands42 位置、相对腕点手势 | 0.03 / 18 | 0.04 / 4 |
| 人数正确率 | 0.05 / 20 | 0.05 / 4 |

**盲评单独做。** 由没看过组名、训练分和评测结果的独立审阅者判图。只交匿名材料，逐对随机打乱三组顺序，私钥和 SHA 对照表分开保管。先冻结评分文件及 SHA，再解盲。若尚无独立评分，交付匿名包、空评分表和待评数量，结论写“盲评未完成”。不把已有 Gemini 训练分或执行者自评当成独立盲评。

1. 按目标侧 [build_anchors](../src/pose_control/qwen21_semantic_rl/study_pose.py#L128) 冻结手位，按目标从左至右编号、按人物自身分左右手。派工时近景 72 手位、回归 15 手位，三组共 261 条待标记录，含不可判行。和池里的 `measurable_hands`、Hands42 指标各自统计。交互框近景 5 对、回归 1 对，另看双手联合裁图。
2. 每个匿名编号先看整图，再看同尺度原像素手部裁图。记录整图 SHA、裁图 SHA、坐标、可见性和依据。按画布坐标取框，裁回有效区时校正偏移。漏检回看整图和目标位置，区分真实缺手、检测漏报、正常遮挡、分辨率不足。无接触证据记不适用。
3. 手指融合、增缺指、掌腕断裂分别记缺陷。结构分从 0 到 4 依次为崩坏、严重、明显、轻微、自然。另记指缝粘连、手势偏差及接触穿插。主观察量为相同可判手位中严重结构缺陷（≤1 分）的新增、消失与净变化，逐对汇总，并列出不可判和漏检变化。确认异常缺失计 0，正常遮挡不强打分。若可判覆盖下降，不能把缺陷数下降解释成改善。

**交给指挥**　提供可复跑命令、输入与产物 SHA 清单、四份校准 bank 引用、逐位置统计、训练和评测回执、`gate_state.json`、盲评原表与解盲汇总、费用及失败清单。可视化先按源图 A、目标 GT 原图 B、实际目标骨架、三组生成结果排列，标出任务和候选编号，注明 GT 仅展示。默认预览缺 GT，另做完整对照，再放手部局部图。图片和权重保留在服务器，Git 只交代码、README 与脱敏报告。

**到此停止。** 分别报告更新是否接受、四项防退步检查是否通过、盲评是否支持改善。区分 `last_checkpoint` 和 `approved_checkpoint`，隔离权重始终为 `production_eligible=false`。一次更新、一个评测 seed 只提供初步证据，本轮也没有同条件旧规则更新对照。指挥复核后再决定是否扩大实验。
