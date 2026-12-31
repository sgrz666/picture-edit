# Spatial DiffusionNFT 逐手盲评补修与 D 组五步试验派工单

**当前只执行 01–03。** 用现有 72 张图完成独立验收。零新增采样、零外部评分、零优化器更新。第 04 节是待复审的试验设计，本单不授权开跑、改训练配方或发布权重。原 U01 保持 `production_eligible=false`。

| 交给谁 | 工作 | 停在哪里 |
|---|---|---|
| 执行 Agent A | 01 补修验收工具，复核匿名包，准备评阅材料 | 交付测试和匿名目录。没有独立评分时明确写“盲评未完成”，不读真实映射 |
| 独立评阅 Agent B | 02 按[匿名评阅说明](双人手部匿名评阅说明_20270101.md)逐图判定 | 交两张完成表和 SHA256，不解盲。**只给 B 说明和匿名材料，不发本派工单或本轮对话** |
| 执行 Agent A | 03 收到 B 的冻结结果后校验、解盲、做配对分析 | 交报告给指挥复审，不进入下一次更新 |

[上轮派工单](Spatial_DiffusionNFT重新校准与D组单次更新对照评测派工单_20261229.md)和[执行报告](Spatial_DiffusionNFT重新校准与D组单次更新对照评测验收报告_20261231.md)保留原样。复审确认 Step16 到 U01 的 448 个 LoRA 张量都有变化，四项量化门禁通过。近景 46 个双方都标为 `measured` 的手位，结构分 1 升、44 平、1 降。一次更新能证明手部信号进入了优化器，尚不能判断严重畸形是否减少。

## 01　A 先修评分校验和解盲

### 只读输入和文件位置

按 [AGENTS.md](../AGENTS.md) 和 [RL 规范](PAIR_DATA_AND_RL_SPEC.md) 核对最新主线。服务器 `sg` 上运行以下只读检查。上轮执行报告对应 `858edfd7`，原始解盲脚本只在服务器实验目录中。

```bash
set -euo pipefail
RL=/data/shangguanrz/pic-edit-experiments/RL
RUN="$RL/双人空间奖励重新校准与D组单次更新对照-20261229T1432Z"
PACK="$RUN/report/blind_hand_review"
EVAL="$RUN/D组单次更新与三组评测"
printf '%s  %s\n' \
  55e8709969a842f5934f225d6864337bdfc4200de8f69959b598f54318b65a1b "$RUN/scripts/unblind_and_summarize.py" \
  f45b5a6600720f3105338a1a71f960e5f3733af883093ad68d9fa2e42c7b6677 "$PACK/manifest_blind.json" \
  c072c196e8cb885d13f5370c04bfba545329b6e9a927080628c6983dbb1f47cf "$EVAL/eval_validation_20/eval.json" \
  63ecd42e432e7bb7a037b34e8e7e7171102ecf487bbf26a3c0e8943e65d0a644 "$EVAL/eval_regression_4/eval.json" | sha256sum -c -
```

先读 `$RUN/scripts/{unblind_and_summarize,stage04_audit_and_blind_pack}.py`。原脚本第 47–70 行只查已提交行的可见性，空数组也能生成汇总。同一手位重复提交会以后值覆盖前值，且脚本未汇总交互表。保留旧脚本作回归样本。新工具的接口见下文。将可复用的新入口放在 `scripts/eval/score_spatial_nft_blind_review.py`，配套 `tests/test_spatial_nft_blind_review.py` 和 [评测入口说明](../scripts/eval/README.md)。

下方命令将在 `$RUN` 下新建 `逐手盲评复核-<UTC时间戳>/`，记为 `WORK`。留存 README、命令、版本、SHA 和日志。只把匿名材料放进 `$WORK/reviewer/`。新文件用独占创建，失败换新目录。不要重跑旧打包器、打乱候选、覆盖原表，或把图片、密钥、原始评分表提交到 Git。

### 先写失败用例，再实现四个子命令

以下为**待实现接口**。先用假映射做测试，真实映射只允许在 03 的最后一步读取。

1. **`audit`**　按上方固定摘要验证输入，后续子命令每次重验各自用到的输入。复核 manifest 中四个 CSV/JSON 模板的文件 SHA、字段和逐行对应关系。以 `row_id` 和 `(split, group_id, region_id, anonymous_id)` 双重检查唯一性和全集相等。每个手位或交互区都要有 `CAND_A/B/C` 各一行。每任务三张匿名整图的 SHA 集合必须等于该任务三张评测图的 SHA 集合。逐图验 72 张整图、261 张手图、18 张交互图及裁框范围，抽查裁图像素与原图对应区域一致。核对 [build_anchors](../src/pose_control/qwen21_semantic_rl/study_pose.py#L128) 以及画布到有效区的偏移。
2. **`prepare`**　先按第 02 节列复核队列，再给 B 保留原匿名图片、两张原始空 CSV 和评阅说明，另按任务提供 24 张实际条件骨架。用 `eval.json` 的 `pose` 和三方 `sampler.condition.references` 核对路径及 SHA，复用原图，不新估计。只输出匿名相对路径及骨架对应表，剔除组别、分数、绝对路径、对照板、GT 和真实映射。交付前检查匿名目录及元数据。A 单独保留审核记录。
3. **`freeze`**　不接受映射参数。对照原模板检查两张作答表，支持 CSV 和 JSON。拒绝空表、缺行、增行、重复行、未知列、篡改标识或图片绑定。按[评阅说明](双人手部匿名评阅说明_20270101.md)校验枚举、0–4 整数、`na`、可见性与缺失原因、交互适用性及证据。禁止把空白转成 0 或 `false`。不可判行保留，全部不可判的集合只能报告证据不足。与 B 独立提交的两个 SHA 比对，记录模板、评分表、评阅说明、工具版本和审核结果，写出 `freeze.json` 及其 SHA。
4. **`summarize`**　先比对冻结回执的外部固定 SHA，再验两个评分文件及模板。全部通过后才加载映射，核对预先固定的映射 SHA、24 个任务、每对三臂一一对应关系，以及 `files` 中的整图和画布 SHA 与相应评测记录。用通过校验的同一份内容做统计。任一项失败返回非零，不能落盘成功汇总。

### 验收测试

| 模拟输入 | 必须得到的结果 |
|---|---|
| 空数组、删掉整个三联、重复一行替换另一行、把图换到别的任务、改框或图片字节 | 全部拒绝。仅核对总行数无法通过测试 |
| `visible` 没分、确认缺手给 2、正常遮挡给 0、无接触却判穿插、未知布尔值、缺证据 | 全部拒绝。真实缺手给 0、正常遮挡给 `na` 通过 |
| 冻结后改表、换回执、改映射、同一组别映射两次、输出已存在 | 全部拒绝。检查前置失败时没有读取映射，历史产物不变 |
| 同一批合法行重新排序、CSV 与等价 JSON | 指标一致。原始字节变化需要独立冻结 |
| 假数据三手位，基线 `[1,3,1]`、候选 `[3,1,na]` | 共同可判 2，新增 1、消失 1、净变化 0，可判数 3→2，提示覆盖下降 |
| 只有三臂各一行的假样本，再重复提交基线并把 1 改成 3 | 旧脚本能把净变化从 −1 改成 0。新脚本拒绝重复行 |

先在仓库根跑测试。用 `scp` 将核准的工具和依赖投递到 `sg` 新目录，校验摘要和 Python 语法。后续命令在已核准的代码根目录运行，沿用前面的 Bash 变量。

```bash
python -B -m pytest -p no:cacheprovider -q tests/test_spatial_nft_blind_review.py
WORK="$RUN/逐手盲评复核-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$WORK"
TOOL=scripts/eval/score_spatial_nft_blind_review.py
python -B "$TOOL" audit --pack "$PACK" --eval-root "$EVAL" --out "$WORK/audit.json"
python -B "$TOOL" prepare --pack "$PACK" --eval-root "$EVAL" --out "$WORK/reviewer"
```

交付测试结果、真实包完整性清单和给 B 的匿名目录。真实空模板只能通过材料检查，必须无法通过评分冻结。未收到 B 的回执时，A 到这里停。

## 02　B 独立逐手评阅

由未读过本轮结果和本单的独立评阅者按[匿名说明](双人手部匿名评阅说明_20270101.md)完成。共 87 个目标手位 × 3 = 261 行，另有 6 个交互区域 × 3 = 18 行。近景与回归各有 72、15 个手位，交互区域各有 5、1 个。审阅时只看 01 交付的匿名目录。评阅者交回两张表及独立计算的 SHA256，禁止用执行者自评或已有训练分补空缺。

A 在交接前为每个匿名候选提供平等的检查条件。按同任务各目标手框 `交集面积 / 较小框面积 ≥ 0.70` 列复核队列，先按任务和手位去重。实测 11 对任务触发，其中同一人左右手 2 对、跨人 9 对。另有 7 行使用目标框回退、18 张手部裁图短边不足 32 像素。把触发位置连同相邻手位的三个候选一起列给 B，不提供哪组更差的提示。阈值只用于提示回看整图，不能据此合并手位、认定融合或删除样本。

## 03　A 冻结、解盲和复算

先把 B 的原表放入 `$WORK/returned/`。下列变量 `HAND_SHA`、`INTER_SHA` 来自 B 的交付记录。冻结后单独记录回执摘要 `FREEZE_SHA` 并锁定，再运行最后一条命令。真实映射使用[上轮报告记录的摘要](Spatial_DiffusionNFT重新校准与D组单次更新对照评测验收报告_20261231.md#L161)。

```bash
python -B "$TOOL" freeze --pack "$PACK" --hand "$WORK/returned/hands.csv" \
  --interaction "$WORK/returned/interactions.csv" --hand-sha256 "$HAND_SHA" \
  --interaction-sha256 "$INTER_SHA" --out "$WORK/freeze.json"
sha256sum "$WORK/freeze.json"
```

```bash
python -B "$TOOL" summarize --pack "$PACK" --eval-root "$EVAL" \
  --freeze "$WORK/freeze.json" --freeze-sha256 "$FREEZE_SHA" \
  --key "$RUN/report/blind_hand_review_private_key/blind_key.json" \
  --key-sha256 804c378d5fd6ebfff596fb34b2518828a879bf483243b2de722847333e9703af \
  --out "$WORK/summary.json"
```

- **主结果**　按 20 对近景、4 对回归分开，分别比较 U01 与 Step16、U01 与 SFT。以同任务同手位的共同可判行统计严重缺陷（结构分 ≤1）的新增、消失和净变化（新增减消失）。列出各自可判数、共同分母、单边不可判、覆盖变化、逐任务明细及严重率。零分母写不可判。覆盖下降时不能把缺陷数减少解释为改善。
- **避免重复计数**　另报每个任务是否有严重缺陷，以及按同一物理缺陷合并的敏感性分析，原始手位表不变。列出融合、增缺指、掌腕断裂、指缝、手势、异常缺手、检测漏报和正常遮挡。交互表单列接触覆盖与共同适用的穿插变化，无接触不计成功。不要将 261 行当作 261 个独立样本。
- **定位分歧**　打开 `author5_pair_181_65c5eb6a` 的整图和骨架，核查 P2 两个手框是否指向同一只手。P2 左腕三组得分均为 0，Step16 左手框完全落在右手框内。另看 `author5_pair_098_66c9e944` 的 P2 右手。两例是近景 46 个共同实测手位中唯二发生结构分变化的手位，181 的结构分下降发生在 **P1 右手**，与 P2 漏检分开写。保留全量门禁，排除单例仅作敏感性分析。
- **交付**　附冻结摘要、完整结果与日志位置、失败清单和可复跑命令。按源图 A、目标 GT B、实际骨架、三组结果排列，标任务和候选编号，局部裁图随后。GT 仅展示。分别写明量化门禁、盲评方向、是否有足够证据。一次更新呈中性也可以提请小试，若发现明确伤害或标注歧义足以改变结论，先复查原因。完成后停下等待指挥复审。

## 04　待审批的五步 D 组试验，本轮不实施

**沿用原单步配置，观察连续更新。** 另开一条从同一 Step16 出发的五步试验，用新试验内部的第 1 步与第 5 步比较，判断多看四个条件后的变化。原 U01 只作历史参考。这样能观察同一训练轨迹的变化，无法区分步数和新增样本各自的贡献。

### 为什么不能直接续 U01

[当前单组入口](../scripts/train/run_diffusion_nft.py#L497)写死 `updates=1`，[训练器](../src/pose_control/qwen21_semantic_rl/edit_nft.py#L536)会拒绝超预算更新，[恢复逻辑](../src/pose_control/qwen21_semantic_rl/edit_nft.py#L332)和[校准](../src/pose_control/qwen21_semantic_rl/nft_calibration.py#L226)都绑定完整配方。[正式六组入口](../scripts/train/run_diffusion_nft.py#L891)目前只允许模拟。禁止篡改 U01 签名、只换 LoRA 冒充续训，或串跑五次单组验收。

后续若批准，先做独立 D 组入口、断点一致性和预算测试。使用 `EditRecipe.pilot("joint", updates=5, prompts=1)`，固定每组 8 候选、每张 4 个分层位置、40 步 ODE、原图补齐、Rank 32、BF16、Adam、学习率 `1e-5`、整图占比 0.35、参考权重 `1e-4`。保持新版人数和区域保护、评分签名 `2efd581d1f58…`、`anomaly_guard=False`。不同时切换评委、加大学习率或增加手部权重。

- **父权重和校准**　按[上轮血缘表](Spatial_DiffusionNFT重新校准与D组单次更新对照评测验收报告_20261231.md#L25)重新核对父权重、上游和磁盘 SHA。以 Step16 `010651a26fc60bd0e6dcd4b95dbf883b45a5177800273f8816b8d595344ff388` 作为同父对照。优先复用已验签的 4 个 `purpose=calibration` 的原始 bank，在新配方下重新试算并回滚，保存 40 × 32 个原始测量值和新上限摘要。校准组与训练组分开，禁止改写旧校准 JSON 或重复送评。现有 [calibrate-limits](../scripts/train/run_diffusion_nft.py#L305) 需另加五步单条件模式，默认和正式 D 配方都不匹配。
- **连续更新**　每步用当步 Old 采新组，冻结 Reference 始终为 Step16。复用 [run_nft_batch](../src/pose_control/qwen21_semantic_rl/nft_ablation.py#L953)，传固定根 seed `2027010100`，只让入口按步偏移一次。每步保留 Adam、Current、Old、Reference、RNG、账本及回读摘要，验证中断恢复和不中断结果一致。逐步报告拓扑通道是否激活、正负优势、实际权重及手部梯度。纹理或手形梯度不能代替拓扑证据。无手部梯度、非有限值、提议被拒、评分器异常、账单不明或超预算立即停查。
- **预选训练顺序**　来自[上轮同一训练池](Spatial_DiffusionNFT重新校准与D组单次更新对照评测派工单_20261229.md#L55)。按目标几何选样，已核对 5 份 manifest 和 15 个源图、目标图、骨架文件摘要。与上轮 5 对及两套留出清单无文件摘要交叉，独立 test 只比已有元数据。未证明人物身份互斥。交互框只表示候选区域，有无接触仍需逐图判断。

| 步 | 训练 ID | 首个 seed | 池中可测手数 | 用途 | manifest SHA 前 12 位 |
|---|---|---:|---:|---|---|
| 1 | `author4_pair_808_6426fda6` | 2027010100 | 4 | 四手分开 | `125a44335351` |
| 2 | `pair_046_6a9ba735` | 2027010108 | 2 | 共同握伞 | `7b749f4445cb` |
| 3 | `author5_pair_188_6831a9f5` | 2027010116 | 4 | 四手分开 | `4e6e1fb4f7ad` |
| 4 | `author6_pair_226_6871ee96` | 2027010124 | 2 | 牵手与遮挡 | `3103ee09318e` |
| 5 | `author5_pair_115_65f57d79` | 2027010132 | 3 | 较大手部 | `a5cc8cae520f` |

**预算与停止规则**　预先锁定第 1、5 步各跑一次 24 对 × 3 臂的[量化门禁](../src/pose_control/qwen21_semantic_rl/nft_validation_gate.py#L238)，各自比较当步权重、Step16 和 SFT。固定 `eval_seed=20261214`、40 步、同噪声、SDPose-Wholebody + YOLO11x、glintr100 和 Source A 背景。任一比较未过即停，单独记录末次和获批权重。两轮全跑共 40 张训练候选、144 张评测图、160 次反传、40 个位置审计、最多 5 次更新。拟限 5 次视觉请求，失败也计次，禁自动重投。需另行确认外发范围、额度和开跑授权。

两次门禁都过后，用同期 SFT、Step16、新试验第 1 步和第 5 步另建四组匿名包。先检查两次 SFT 和 Step16 基线的图像 SHA 是否分别一致，有漂移先查原因。四组要单独锁定模板和映射，不能套用本轮三组校验。事先锁定主比较为第 5 步对 Step16，检查第 5 步对第 1 步是否同向。近景严重缺陷净减少、可判覆盖未降、按任务汇总方向一致、回归无新增严重损害时，才建议追加种子复验。持平则先核查有效拓扑信号和缺陷样本覆盖，退步则定位首次出问题的更新。单 seed 不作上线结论。
