# Glimmer × HAD 手部结构缺陷识别

## 当前实验采用 HAD 官方逐手轻重标签（2027-01-02）

按[最新执行计划](../../docs/superpowers/plans/2027-01-02-glimmer-had-original.md)使用原始 `annotation[].level`，无需另做人工复标。已从隔离后的训练池和开发池分别选出 960 和 120 个手位，每个集合轻重各半。[原标清单摘要](output/官方手部异常等级复验-20270102/原标清单摘要.json)记录 sg 的 JSONL 路径、SHA 和来源分布。按 `image` 和 `bbox` 从原图裁出 448 × 448 局部，核对 `crop_pixels_sha256`。已有清单不含正常类，不用于估算正常手误报。

[第二关候选复验](output/官方手部异常等级复验-20270102/候选与原标核查.json)覆盖原 120 个裁片和分组隔离。[处理器与评测反例](output/官方手部异常等级复验-20270102/处理器与反例测试.json)记录 M/S 模板和旧验收误放行。下文记录旧版人工标注实验。旧命令不能直接用于新任务。当前尚未运行 HAD 训练，使用范围按新计划独立核实。

## 第二关进度与交付（2027-01-02）

**第二关线下准备已完成，人工定标仍为 0，训练门禁保持关闭，未启动任何 GPU 模型训练，未读取封存测试答案。** 对应任务书见[第二关执行任务书](../../docs/superpowers/plans/2027-01-02-glimmer-had-review.md)。

sg 快照目录：`/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20270102T082707Z-第二关逐手盲审/`（保留两个历史第一关快照不动）。非敏感汇总表已同步至本仓库 [output/stage2_20270102T082707Z/](output/stage2_20270102T082707Z/)；图片、HTML 盲审页、原始答卷及私密来源映射均留在 sg。

### 1. 可交互两步盲审页与回收工具

- **训练集第一批（60 手，复用第一关第二版 120 张匿名图）**：
  - 盲审页：`sg:/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20270102T082707Z-第二关逐手盲审/review/index.html`（SHA256 `f3217c821f2f689bc85296aeb7514f74b78a58700c5d77733e1674fb2d1006d4`，外链 0、隐藏字段泄漏 0）
  - 空白表：`review/blank.jsonl`（SHA256 `61dddc57728797a6a2ffd492a2dc487074461aed766404048a4f6020bd215474`）；原始答卷库 `audit/responses.jsonl` 当前为空（0 条）。
  - 资料管理员按三种来源各抽 4 张组成 12 张试填校准组（覆盖双手接触、握物与失焦/越界线索，页面完全隐藏来源与抽样条件），其余 48 张为正式盲审组。
- **开发集第一批（60 手，全部采自 `audit/dev_eligible.jsonl`）**：
  - 盲审页：`sg:/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20270102T082707Z-第二关逐手盲审/review_dev/index.html`（SHA256 `4f0a9968b973eb19137cea7b6232eceb90fafa0e0f69dab91d48b04a5749be35`，外链 0、隐藏字段泄漏 0）
  - 空白表：`review_dev/blank.jsonl`（SHA256 `95b6f4cd701390e16c2d87d1e6d1700893e4c33bf3784667d2ae4be107d6b4c9`）；原始答卷库 `audit/dev_responses.jsonl` 当前为空（0 条）。
- **页面与回收规则**（`scripts/blind_review.py`）：
  1. 第一步仅展示 448 × 448 无标记裁片，评审点击目标手像素坐标或选“目标不唯一”并锁定后，才揭示黄框整图。
  2. 点错、两手无法区分或框偏移强制进入返工并禁止记为 D；`rebox` 子命令重框生成新 `crop_sha256`、写入 `audit/rebox_history.jsonl` 并使旧裁片答卷自动失效。
  3. 仅在裁片可见范围内判 A/B/C/D，记录遮挡、失焦、可见邻手与独立画质；判 C 强制填写位置、可见矛盾与排除遮挡三项；支持浏览器 `localStorage` 断点续填与 JSONL 导入/导出。
  4. `ingest` 子命令拒绝 AI 标识评审 ID、未复核或单人 C 类进入确认清单；C 类需双人独立确认，分歧暂标 `review` 进入 `rejections.jsonl`。当前两批人工已审均为 0，`train.jsonl`、`dev.jsonl` 与 `rejections.jsonl` 均为空（缺口：训练与开发各缺 A 24 / B 6 / C 24 / D 6 及困难正常手 ≥12）。

### 2. 候选池锁定、开发集补采与偏差/排重审计

- **池锁定（`splits.lock.json`，SHA256 `54bbaecd51680b822f8254474becaeaa2d15a93b86ccf971282c80e8162d8e7d`）**：已核验第一关第二版三份固定输入及 `population.jsonl` 的 SHA256。隔离 493 组训练 dHash 冲突组后，可用训练池 **3,982 组 / 19,960 图**（含 ≥80 px 异常手框 935 组、48–79 px 小手 1,976 组）；可用开发池 **474 组 / 2,431 图**（≥80 px 异常手框 110 组、48–79 px 小手 225 组）；封存测试仅锁组与整图摘要 **1,241 组 / 4,180 图**（≥80 px 229 组、48–79 px 435 组）。三池间提示词组、原图 SHA256 及整图 64-bit dHash (≤4) 重叠均为 0。
- **开发集第一批 60 手采样（`scripts/replenish_pool.py sample`）**：固定种子 `20270101`，在 GPU 2 (`GPU-0201739f-3526-3e03-20da-8dc3872b56ec`) 上仅用项目 SDPose-Wholebody + YOLO11x（`score_threshold=0.30`、geometry 134 槽位）扫描 469 张开发池图，成对采样 30 对共 **60 只手**（原标 severe 20、mild 10、未标手 30；生成器 1:1 匹配为 DALL-E 2 1 对、DALL-E 3 9 对、Midjourney 13 对、SDXL 7 对；定位方式为 SDPose 未标提议 30、SDPose 命中 HAD 锚框 27、搜索区待人工补框 3）。
- **邻手偏差对照（未标手完整 1.8× 裁窗均严格避让 HAD 异常手框）**：
  - 训练集第一批 60 手（[review_counts.json](output/stage2_20270102T082707Z/review_counts.json)）：原标 severe/mild 裁片含其他 HAD 手框 13/30（8+5），未标手 0/30；越界 ≥20% 共 11/60；SDPose 缓存覆盖 40/60（其中 20 张为第一关第二版视觉替换手，单/多手待人工盲审记录 `visible_neighbor_hand`）。
  - 开发集第一批 60 手（[dev_review_counts.json](output/stage2_20270102T082707Z/dev_review_counts.json)）：优先单手异常例后，原标 severe/mild 裁片含其他 HAD 手框降至 **1/30**（severe 1/20、mild 0/10），未标手保持 **0/30**；按全量 60/60 SDPose 统计，severe 单/多手为 14/6、mild 为 3/7、未标手为 16/14（含 14 例无 HAD 异常框交叠的邻手接触反例）；越界 ≥20% 共 15/60。
- **全量整图 + 裁片排重（[dedup_audit.json](output/stage2_20270102T082707Z/dedup_audit.json)，SHA256 `3ffa94a105c9d7ab707cf7453b0ea70f2fe909da21d4ef9d4da565620fa07f31`）**：核验全部 120 张已生成 448×448 裁片（训练 60 + 开发 60）及 4,180 张封存测试整图，`hand_id`、提示词组、原图 SHA256、裁片文件/像素 SHA256 碰撞均为 **0**；整图与裁片 dHash (≤4) 近邻及对封存测试整图近邻均为 **0**。HAD 缺乏可靠人物 ID 且封存集尚无裁片，已照实登记未核范围。

### 3. BF16 联合 LoRA 训练入口、评分与离线测试

- **新增脚本**：`scripts/had_stage2_common.py`、`scripts/blind_review.py`、`scripts/replenish_pool.py`、`scripts/train_had.py`、`scripts/eval_had.py`、`scripts/sample_vram_had.py`。
- **训练门禁与授权（[usage.json](output/stage2_20270102T082707Z/usage.json)，SHA256 `4abbd7e402431f28b09459e271ec583d808578f32cb9d2bc9f984a14836a0028`）**：复核 HAD 目录 README（SHA256 `427a29f2...`）、作者仓库 `wangkaihong/HADM`（commit `d09f66758e169a9271efadf6233c7bb912eb1a9e`，无 LICENSE 文件）及仓库既有文档，**训练用途授权标为 `unverified`，`training_gate` 保持 `closed`**。实测 `train_had.py --validate-only` 对关闭的 `usage.json` 和空白 `train.jsonl` 均明确报错阻断。
- **离线 CPU 测试结果**：
  - 本机（Windows CPU，22 项中运行 20 项，2 项依赖 sg 本地模型权重跳过）：**20 passed, 0 failed**。
  - sg `qwen21` 纯 CPU（`CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 RUN_REAL_GLIMMER_CPU_TESTS=1`）：**22/22 全部通过（0 跳过、0 失败）**，包括真实 Glimmer 1.5 30B 处理器分字核验（482 token、256 图像 token、5 JSON 监督 token 逐条回解精确一致、479 token 无答案字母前缀、A/B/C/D 对应 token ID 45/46/47/48）及小模型 BF16 联合 LoRA 梯度累积与独立子进程断点重放逐位一致核验。

```bash
# 在 sg 纯 CPU 复跑全部 22 项测试（无需 GPU）
S2="/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20270102T082707Z-第二关逐手盲审"
P="/home/shangguanrz/nihaochen/envs/qwen21/bin/python"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RUN_REAL_GLIMMER_CPU_TESTS=1 \
  "$P" -B -m unittest discover -s "$S2/tests" -v
```

```bash
# 人工标注导出后回收示例（训练/开发流程相同）
P="/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"
"$P" -B "$S2/scripts/blind_review.py" ingest \
  --candidates "$S2/train_candidates.jsonl" \
  --original-labels "$S2/audit/train_original_labels.jsonl" \
  --responses-store "$S2/audit/responses.jsonl" \
  --incoming /path/to/exported_R1.jsonl /path/to/exported_R2.jsonl \
  --output-confirmed "$S2/train.jsonl" \
  --output-rejections "$S2/rejections.jsonl" \
  --output-counts "$S2/review_counts.json" \
  --split train \
  --population /data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20261231T170806Z/inventory/population.jsonl
```

---

## 第一关的目的

从 HAD 训练池抽取第一批单手候选，检查整图定位和 448 × 448 裁片是否指向同一只手。人工复核通过后，才扩大样本并确定结构标签。分关验收和上轮原始 BF16 联合 LoRA 实测分别见[任务书](../../docs/superpowers/plans/2027-01-01-glimmer-had-hand-sft.md)和[单卡显存实验](../Glimmer手部缺陷识别INT8联合微调可行性验证-20261231/README.md)。

## 盲审与审计

**第二版已通过定位候选验收，尚未完成人工定标。** 见[复验结果和第二关任务书](../../docs/superpowers/plans/2027-01-02-glimmer-had-review.md)。原标异常的 30 张裁片里有 13 张还与其他异常手框相交。下一步对所有来源先做一次无标记裁片的目标辨认，再按下方流程看整图。监工的逐手意见只供解盲后核对。

第二版请在 sg 打开 `/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20270102T072520Z-第二版盲审/第一关_手部定位盲审/review/index.html`，保留页面旁的 `images/`。新版顺序已打乱。监工复查旧序号时，用 `audit/changes.csv` 找新编号。盲审记录完成后，再打开 `audit/ai_localization.csv` 对照 AI 标注的目标手、可见依据和优先复核项。

第二版保留 25 个原裁片，重框 6 个，补框 9 个，同层替换 20 个。旧序号 3、19、30、45 全部替换。60 个候选仍按 HAD 来源分为原标 severe 20、mild 10 和未标手 30。按生成器配成 30 对，DALL-E 2、DALL-E 3、Midjourney 和 SDXL 分别为 2、6、13 和 9 对。按 448 像素裁片对应的完整原图裁窗检查，未标手裁窗与其他 HAD 异常手框有交叠的样本从 17 个降到 0 个。遮挡、手套和失焦仍可能限制结构判断。逐手记录中的人工结构标签留空，训练继续等审核和授权。

开发集与封存测试集的 85 对 dHash 近邻已逐对查看。5 对疑似同场景变体，12 对构图相似但证据不足，另外 68 对可见差异明显。第二版暂隔离所有涉及的 43 个开发集提示词组，共 407 张图。开发候选剩 474 组、2,431 张，当前 dHash 阈值下跨开发和测试的命中为 0。封存测试保留 4,180 张。逐对观察、隔离和剩余清单分别见 `audit/dev_test_pairs.jsonl`、`audit/dev_held.jsonl` 和 `audit/dev_eligible.jsonl`。

首版 sg 盲审快照保存在 `/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20261231T172745Z-按可配对手框分层/`。下文保留首版的产物说明和复算方法。

- 评审打开 `第一关_手部定位盲审/review/index.html`。先查黄框是否圈中指定手，再核对无标记裁片。用匿名编号记录错手、遮挡、手腕裁切和需重画的框。页面应与同目录的 `images/` 一起使用。[逐手盲评表](../../docs/单手视觉质量盲评表_20261226.md)
- 监工用 `第一关_手部定位盲审/candidates.jsonl` 核对提示词组、原图和裁片哈希及框坐标。原来的 HAD 等级、局部异常框、生成器和定位方式只在 `第一关_手部定位盲审/audit/original_labels.jsonl`。`manual_boxes_pending.jsonl` 对应待复核编号，补框优先看 `had_anchor_search_region_needs_manual_box`。
- `第一关_手部定位盲审/source.json` 记录 ZIP 实测 SHA256、数据来源和使用范围。`split_audit.json` 给出数量、尺度、排重和定位方法。候选排除见 `audit/candidate_exclusions.jsonl`。主划分清单和排除记录在同族的 `20261231T170806Z/inventory/`。`verification.json` 记录回读结果。

## 数据与边界

盲审页有 60 个候选，原标 severe 20 个、mild 10 个、未标手 30 个。按生成器配成 30 对，其中 DALL-E 2 为 2 对、DALL-E 3 为 6 对、Midjourney 为 13 对、SDXL 为 9 对。51 个定位框来自 SDPose，另有 9 个候选只给出待人工补框的搜索区。

两份主划分共 37,554 张图通过文件配对、Pillow 完整性和尺寸检查。原始训练集有 42,754 个局部异常手框，其中 3,619 个短边至少 80 px。训练池清单排除 5,754 张提示词与封存测试重复的图。另外两张原图的 SHA256 完全相同，清单只保留 `mj_00006337.png`。排除后训练池有 24,781 张图、2,458 个短边至少 80 px 的异常框。

手框由项目已有 SDPose-Wholebody + YOLO11x 提议。遇到定位漏检或两只手都可能与原框重叠时，用 HAD 原框扩出的搜索区供人工补框。先定位短边至少 80 px 且与局部手部异常框无交叠的未标手，再与同生成器、相近尺寸的原标候选一对一匹配。两张原图宽高各自之比介于 1/1.35 至 1.35，手框短边之比介于 0.60 至 1.67。

首版的 19 个未标手来自三个生成器，第二轮找到 DALL-E 2 未标手后保留了定位缓存。正式盲审页的候选按上述试选结果安排搜索顺序，再补齐缺额。样本分布受配对规则影响，不能用于估计实际缺陷率。提示词中与手部动作有关的词只用于安排搜索顺序。较少可定位指尖和另一只手邻近是复核线索，握持、并指和遮挡仍需看图确认。原标 severe/mild 和未标手都没有人工结构结论。

本批候选只取自训练池。候选生成前按提示词、原图 SHA256 和整图感知哈希检查跨集泄漏。与开发集或封存测试集存在感知近重复的整组训练提示词暂时隔离，等待人工复核。HAD 缺少可靠的人物、任务和候选组独立 ID。开发集和封存测试集还没有裁片，裁片排重只覆盖本批候选。

HAD 当前仅用于 sg 上的筛选与离线评测，训练授权尚待确认。后续试跑和正式训练按用户指定使用物理 GPU 2，当前 UUID 为 GPU-0201739f-3526-3e03-20da-8dc3872b56ec。开跑前重新核对 UUID、空闲显存和 NVML 采样。第一关只用这张卡做姿态推理。

## 复算

复算第二版时，在 sg 从带时间戳的快照目录运行。输入表 `edits.csv` 带旧编号、补框坐标和 AI 可见依据，三份监工输入的 SHA256 写入结果的 `split_audit.json`。新输出目录必须尚不存在，程序会核对 120 张图片、30 张未标手的完整裁窗及配对关系，并写 `verification.json`。

```bash
cd "/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20270102T072520Z-第二版盲审"
P=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
"$P" -B scripts/refine_localization.py \
  --prior "/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20261231T172745Z-按可配对手框分层/第一关_手部定位盲审" \
  --edits edits.csv --inspection *_定位复核.csv \
  --statistics *T174444Z.json --neighbors *_dev.json \
  --output "复算-$(date -u +%Y%m%dT%H%M%SZ)"
```

本机用 Pillow 环境运行离线测试。

```powershell
python -B -m unittest discover -s 'experiments/Glimmer用HAD识别手部结构缺陷-20270101/tests' -v
```

在 sg 回读复核快照。再次复核时生成带 UTC 时间戳的新结果。

```bash
R=/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20261231T172745Z-按可配对手框分层
P=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
"$P" -B "$R/scripts/verify_review.py" \
  --review "$R/第一关_手部定位盲审" --output "$R/verification-$(date -u +%Y%m%dT%H%M%SZ).json"
```

复建候选时先核对 sg 的 Git 和输出目录，用 scp 把三个脚本放入新的时间戳目录。下列命令假定 `R` 指向新的时间戳目录，`GPU_UUID` 已核对。复现本快照时，`BASE` 与 `REPEAT` 指向同族的两次先导运行。

```bash
"$P" -m py_compile "$R/scripts/"*.py
BASE="$(dirname "$R")/20261231T170806Z"
REPEAT="$(dirname "$R")/20261231T172259Z-未标手匹配复跑"
CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21 CUDA_VISIBLE_DEVICES="$GPU_UUID" \
  "$P" -B "$R/scripts/review.py" --inventory "$BASE/inventory" \
  --output "$R/第一关_手部定位盲审" --device-uuid "$GPU_UUID" \
  --prior-pose-cache "$REPEAT/第一关_手部定位盲审/audit/pose_proposals.jsonl" \
  --prior-review-labels "$BASE/第一关_手部定位盲审/audit/original_labels.jsonl"
"$P" -B "$R/scripts/verify_review.py" \
  --review "$R/第一关_手部定位盲审" --output "$R/verification.json"
```

若要重新扫描 37,554 个原图与标注，用 `prepare_had.py --output "$R/inventory" --verify-archive-sha`。候选复建的 `--inventory` 可绑定该新清单。
