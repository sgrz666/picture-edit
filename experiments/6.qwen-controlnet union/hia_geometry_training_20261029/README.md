# HIA 几何补全与 Native V5 训练接口

目的：给已发布的 HIA 全量 V2 补齐人体 SMPL-X、3D DWPose、Depth、Normal、相机与可见性条件，并接入现用 `native_full_v5` 训练契约。源数据与已有划分保留；新产物写入 `/data/shangguanrz/pic-edit-datasets/HIA_geometry_v1_20261029`。

## 规模与现状

2026-10-29 从实际清单逐行统计，非 README 历史数字。HIA 全量处理了 25,000 个视频、评估 740,457 帧，主集为自动门禁筛选结果。双方筛选标准不同，下表按各自发布清单比较：

| 数据口径 | 视频片段/sequence | 唯一帧 | pairs |
|---|---:|---:|---:|
| HIA full main | 7,167 | 22,276 | 52,743 |
| HIA full strict | 3,162 | 8,322 | 17,995 |
| TikTok usable | 286 | 6,909 | 13,812 |
| TikTok strict | 285 | 5,440 | 10,850 |

HIA main 对 TikTok usable：帧数 3.22 倍，pairs 3.82 倍。双方 strict：帧数 1.53 倍，pairs 1.66 倍；真正参与 strict 配对的独立 target 为 6,551 对 5,435 帧。片段数不等于人物数，TikTok strict 的 285 个 sequence 对应 26 个原视频 group。

| HIA main | train | val | test |
|---|---:|---:|---:|
| 帧 | 17,728 | 2,261 | 2,287 |
| pairs | 41,902 | 5,526 | 5,315 |
| 视频片段 | 5,736 | 715 | 716 |

来源为 `/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/release`，视频与确认重复组互斥，同人物可跨集合，沿用用户确定的评估口径。原发布只有 RGB、2D DWPose 与区域监督标记；新几何根单独保存，不覆盖它。

仍需完成：整批几何与 Native V5 装配/数据预检；冻结 VAE/文本缓存、梯度验收及训练预算；扩展后独立抽样视觉质检。旧 16 层 audit 沿用 1,320 帧小集，展示 index 为 `human_confirmed=false`，不能当成全部 22,276 帧人工验收。当前报告的 RGB 全路径有效、2D pose 全部 134×2；RGB 只做了分 split 抽样解码，未宣称逐张视觉或几何精度验收。

## 里面有什么

- `scripts/hia_inventory.py`：只读统计 HIA/TikTok 的清单、有效路径、配对及手部布局；证据在 `report/data_comparison.json`、`report/hand_mapping_inventory.json`。
- `scripts/hia_geometry.py`：常驻 YOLO + SMPLest-X，batch 4；每帧生成参数、相机、134 点 XYZ/XY、投影骨架、float32 depth、depth 可视化、normal、mesh mask 和 part map。官方检测漏检时，显式使用原 HIA 已记录的主人物框，并保留 evidence。失败独立记录，新 attempt 保留旧媒体。
- `scripts/hia_training.py`：按帧复用资产，生成真正由 Native V5 消费的 body/local/reference/detail/supervision sidecars、manifest 和 group 索引。test 不加入训练/验证 sources，原无效手关闭手部条件和区域辅助监督，full-image velocity 保持原策略。209 帧原手块反向按各帧声明重排。无 ArcFace/DINO 提取时显式 unavailable，不伪造特征。
- `scripts/hia_status.py`：核对当前 pipeline 指纹、发布清单、完整九模态引用与可选全量 SHA；旧指纹的帧算待处理。
- `scripts/run_hia_pipeline.py`、`run_full.sh`：后台串联几何 → 完整性检查 → Native V5 装配 → 真数据预检；不创建 optimizer，不启动长训练。
- `scripts/hia_preview.py`、`geometry_smoke_6.png`：原图、3D 骨架投影、Depth、Normal、Parts 的六帧检查面板。
- `tests/`：相机、SHA/恢复、视频划分、原始/解剖学手侧映射及 Native 有效性契约测试。

Depth/Normal 仅来自人体 SMPL-X，不含背景或衣物真实表面；`depth_metric.npy` 是 SMPL-X 模型尺度下的 camera Z，不是标定场景测量深度。Normal 复用 TikTok renderer，基为右/上/朝相机；深度展示按前景 1%/99% 分位数归一化，数值深度另外保存。3D 点 visibility 只表示正深度和在画布内，不代表通过自遮挡检验。

RGB 和几何保留原生尺寸。Native V5 全局训练缓存默认等比 long side 512 并 padding，相机同步变换，不拉伸或裁人；`--canvas-long-side 0` 才是 native_pad，会显著增大 25 通道 heatmap 缓存。

## 运行、验证和使用

远端代码位于 `/home/shangguanrz/project/pic-edit/experiments/6.qwen-controlnet union/hia_geometry_training_20261029`；几何输出为 `/data/shangguanrz/pic-edit-datasets/HIA_geometry_v1_20261029`，全量 Native V5 输出为 `/data/shangguanrz/pic-edit-datasets/HIA_native_v5_20261029`。

当前作业 `jobs/20261029T151254Z_df4ba96b/state.json` 已启动，仍在处理，不代表全量补全完成。前一作业为加载最终验收脚本而中断；已完成帧通过 SHA 检查后复用。全量结束后的 `geometry_coverage.json`、`training_preparation.json` 和 `data_preflight.json` 才是本轮覆盖与接口验收证据。

```bash
ssh sg
EXP='/home/shangguanrz/project/pic-edit/experiments/6.qwen-controlnet union/hia_geometry_training_20261029'
DATA=/data/shangguanrz/pic-edit-datasets/HIA_geometry_v1_20261029
PY=/home/shangguanrz/project/pic-edit/add/envs/smplestx_bw/bin/python

# 进度和当前作业（complete+cached 为本轮已处理成功数）
cat "$DATA/progress.json"
cat "$DATA/jobs/20261029T151254Z_df4ba96b/state.json"

# 文件、来源、当前代码指纹和实际 SHA 全量检查；geometry_complete=false 表示仍未齐
"$PY" "$EXP/scripts/hia_status.py" \
  --release /data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/release \
  --geometry "$DATA" --verify-hashes

# 当前作业退出后，可重跑恢复；会校验已完成帧，保留所有旧 attempt
bash "$EXP/run_full.sh"
```

三 split 各一对真实样本已经完成最终同签名估计、typed asset 装配、`NativeV5Trainer.preflight_data` 和真实 consumer audit（均 passed=true）。本地最终证据为 `report/training_smoke_prepare_final2.json`、`report/training_smoke_data_preflight_final2.json`、`report/training_smoke_consumer_audit_final2.json`。consumer audit 真读 NativeV5Dataset，覆盖单侧无效手、双手有效、双手无效；原 Native local loss 的定向残差测试得到 global velocity=0.25、hand velocity=0、total=0.25，证明无效手辅助项关闭且全图项保留。该结果仅证明有界接口可运行，`training_ready=false`，不等于完整数据集或梯度验收。后续全量配置由作业写入 `training_preparation.json` 的 `config.path`。

本地完整测试：`python -m pytest experiments/hia_geometry_training_20261029/tests -q`，实测 25 passed、1 skipped；跳过的是本地缺远端 Native 模块的真实 loss 用例，该消费链已在 sg 的上述 audit 中单独运行通过。远端不安装 pytest 也可复验：

```bash
QPY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
SMOKE=/data/shangguanrz/pic-edit-datasets/HIA_native_v5_smoke_20261029
MAN="$SMOKE/manifests/20261029T152116575637Z"
# 报告采用新文件名，避免覆盖既有验收证据
"$QPY" "$EXP/scripts/hia_training.py" audit-consumers \
  --manifest "$MAN/train.jsonl" --manifest "$MAN/val.jsonl" --manifest "$MAN/test.jsonl" \
  --report "$SMOKE/report/consumer_audit_repeat.json"
"$QPY" "$EXP/scripts/hia_training.py" preflight \
  --config "$MAN/S0_prepare.json" --report "$SMOKE/report/data_preflight_repeat.json"
```

冻结缓存和训练继续使用正式入口 `scripts/train/train_qwen21_native_full_v5.py` 的 `prepare-cache`、`preflight --level grad`、`train`。配置中默认训练预算未绑定；本工具不代填预算或自动优化器更新。

上游是 `experiments/hia_dataset_v2_20261026` 的 RGB 筛选与视频配对；下游复用 `src/pose_control/qwen21_full/native_v5/training`，不将 `union-adapter/fulladapter` 的旧代码快照作为新训练入口。
