# Glimmer × HAD 手部结构缺陷识别

## 第一关的目的

从 HAD 训练池抽取第一批单手候选，检查整图定位和 448 × 448 裁片是否指向同一只手。人工复核通过后，才扩大样本并确定结构标签。分关验收和上轮原始 BF16 联合 LoRA 实测分别见[任务书](../../docs/superpowers/plans/2027-01-01-glimmer-had-hand-sft.md)和[单卡显存实验](../Glimmer手部缺陷识别INT8联合微调可行性验证-20261231/README.md)。

## 盲审与审计

sg 盲审快照保存在 `/data/shangguanrz/pic-edit-experiments/RL/Glimmer用HAD识别手部结构缺陷-20270101/20261231T172745Z-按可配对手框分层/`。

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
