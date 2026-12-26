# HandCraft 双人生成图与单手裁图畸形检测对照

## 实验目的

在冻结的 Qwen 双人生成图上比较 HandCraft 对整图、V3 原始单手裁图及 1.5 倍上下文裁图的检测表现。后续看指缝异常能否被分出较高置信度，以及正常并指、握持和遮挡有多少告警。本轮到部署、数据预检和少量冒烟为止。16 图先导等审查通过后再启动。

## 输入与来源

服务器实验目录为 `/data/shangguanrz/pic-edit-experiments/RL/HandCraft双人生成图与单手裁图畸形检测对照-20261226/`。输入来自同一实验族的 [V3 离线实验](../双人纯视觉质量评分与指缝奖励V3离线实验-20261224/README.md)。保留原整图、PNG 裁片和匿名手位。GT、目标骨架留作展示，检测器只读生成图或其裁片。

V3 盲标 SHA256 为 `3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4`。以下是按任务重新计数的标签分布。正例只涵盖窄缝粘连和明显融合。

| 集合 | 整图 | 窄缝粘连 | 明显融合 | 自然分离 | 正常并指 | 不可判 |
|---|---:|---:|---:|---:|---:|---:|
| 全部 | 80 | 18 | 4 | 108 | 64 | 126 |
| 先导 `Task_002`、`Task_007` | 16 | 5 | 3 | 37 | 5 | 14 |
| 排除先导 | 64 | 13 | 1 | 71 | 59 | 112 |
| 再排除历史重叠 `Task_009` | 56 | 8 | 1 | 68 | 43 | 104 |

模型来源固定到提交 `2d8a52f1745632336be363ec39d4b1f823a7a7ae`，官方 LFS 记录为 136,682,110 字节，SHA256 为 `8fa7a64d136d9b9356a72ed2238fa4744833cb1dc6078fc395e39c2d664372e2`。检测模块读出 `xyxy`、`conf`、`cls`，编号 `0` 是正常手，`1` 是畸形手。 [官方权重](https://huggingface.co/spaces/zhenyueqin/handcraft/blob/2d8a52f1745632336be363ec39d4b1f823a7a7ae/model/yolo.pt) · [检测模块](https://huggingface.co/spaces/zhenyueqin/handcraft/blob/2d8a52f1745632336be363ec39d4b1f823a7a7ae/component/bbox.py) · [论文](https://arxiv.org/html/2411.04332v3)

## 核验结果

- 80 张生成整图的 PNG SHA256 与 V3 manifest 和上游原图一致。320 个手位的裁片也通过 PNG SHA256、RGB 像素 SHA256、原图裁回一致性和坐标检查。160 个裁框追到 V2 manifest，91 个追到历史 rollout 对照板，69 个追到历史归一化坐标。
- 10 组 `person_mapping` 均为空。`p1/p2` 和左右手沿用 V3 盲标与上游裁框的槽位，审计没有独立确认真实人物身份或解剖侧别。
- 同一整图内有 125 对原手框相交，其中 29 对 IoU ≥ 0.5。以原框中心扩大 1.5 倍，37 个框需要按画布截取。先导时需要复核裁图中的其他手，并单列整图未匹配预测框。
- 展示素材核到 10 组目标骨架和 8 组目标 GT B。V3 私有映射中 `Task_008`、`Task_009` 缺少可用的 GT B 路径，后续图版须按任务标注缺图。

### 检测器冒烟

使用 `Task_006/C03` 和 `Task_007/C01`，每张图各测整图、`p1:right_hand` 原裁片和扩大裁片。6 个输入分别走官方默认入口、同入口 `conf=0.01` 和 BGR 通道对照，共 18 次推理。`sg` 的 NVIDIA 驱动与 NVML 库版本不一致，因此用独立 CPU venv。PyTorch 版本为 `2.0.1+cpu`，Ultralytics 版本为 `8.0.180`，`qwen21` 环境未改动。

- checkpoint 类别名为 `0=standard hand` 和 `1=non-standard hand`，与官方代码一致。官方默认 `conf=0.25`，`imgsz=640`，NMS IoU 为 0.70，最多 300 框，按类抑制，FP32。单图 letterbox 按 stride 32 补齐。在 6 个输入上，从 `conf=0.01` 的结果按 `conf>0.25` 筛选，类别、置信度和坐标均与默认推理完全一致。
- Space 把 Gradio 的 RGB 数组直接交给 Ultralytics。Ultralytics 的数组入口会反转通道。保持官方传法时，低门槛共留下 11 个正常框和 1 个畸形框。先转 BGR 时留下 18 个正常框和 1 个畸形框，6 个输入的预测明细均有变化。先导的通道口径待审查，冒烟不提供优劣排名。 [Space 入口](https://huggingface.co/spaces/zhenyueqin/handcraft/blob/2d8a52f1745632336be363ec39d4b1f823a7a7ae/main.py) · [Ultralytics 预处理](https://github.com/ultralytics/ultralytics/blob/v8.0.180/ultralytics/engine/predictor.py#L99-L114)
- 对 36 个 NMS 后检测框独立逆算 letterbox 坐标，最大差约 `0.000046 px`。两例 C 组实际触边，裁片预测均按截取后原点映回整图。例如 `Task_007/C01` 的扩大框从 `[-26,-78,440,388]` 截取为 `[0,0,440,388]`。记录保留所有预测框，同一框尚未与目标手位做正式匹配。

## 查看与复核

`data/input_manifest.json` 对应逐张图与逐手位的核验记录，含坐标、哈希和盲标。`output/input_audit_summary.json` 汇总计数。`data/model.lock.json` 记录权重和生效参数。`output/node1_smoke_predictions.jsonl` 保留模型框和两次坐标变换。直接打开 `report/node1_coordinate_check.png` 可查看两个例子的输入和默认阈值画框。完整清单、原始框和图片均同步到本地并保留在服务器，Git 收录代码、锁文件和轻量摘要。

在 `sg` 重新核验输入时，为复核结果指定一个新目录。脚本以独占创建模式写结果。

```bash
base=/data/shangguanrz/pic-edit-experiments/RL
experiment="$base/HandCraft双人生成图与单手裁图畸形检测对照-20261226"
v3="$base/双人纯视觉质量评分与指缝奖励V3离线实验-20261224"
model=/data/shangguanrz/pic-edit-models/手脸异常评测/HandCraft/2d8a52f1745632336be363ec39d4b1f823a7a7ae
review=$(mktemp -d "$experiment/output/复核.XXXXXXXX")
"$model/venv/bin/python" "$experiment/scripts/audit_v3.py" \
  --v3-root "$v3" --output "$review/input_manifest.json" --summary "$review/input_audit_summary.json"
"$model/venv/bin/python" "$experiment/scripts/smoke_detector.py" \
  --weights "$model/yolo.pt" --input-manifest "$review/input_manifest.json" \
  --package-lock "$experiment/data/requirements-cpu.lock.txt" --model-lock "$review/model.lock.json" \
  --predictions "$review/node1_smoke_predictions.jsonl" --preview "$review/node1_coordinate_check.png" \
  --settings-dir "$review/ultralytics-settings"
```

## 与其他实验的关系

[手脸畸形检测离线对照](../双人手脸畸形检测与身份保持离线对照-20261225/README.md) 用的是同一份 V3 盲标，可在后续比较相同误报率下的指缝召回。V3 的正常标签只描述指缝情况，缺指等其他解剖异常须另行核查。部署和冒烟只验证检测链路，暂时没有可用于判断 Hand Reward 的性能指标。
