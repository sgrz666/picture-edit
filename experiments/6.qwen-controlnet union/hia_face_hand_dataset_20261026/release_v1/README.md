# HIA 脸手清晰数据集 V1

## 实验目的

从 HIA-RAW 选出面部与双手动作可辨、无明显运动拖影的真实视频帧，供人物姿态与局部动作编辑使用。2026-10-26，用户确认采用**完整视频隔离**：同人物的不同视频可以跨 train/val/test，评估目标是新视频中的动作。视频 SHA、RGB SHA 与确认近重复检查继续执行。

正式目录：`sg:/data/shangguanrz/pic-edit-datasets/HIA_face_hand_v1_20261026/video_split_v1`。该目录的 `READY.json` 已通过结构、源像素与近重复检查；训练读取本目录清单。

## 里面有什么、怎样使用

| 集合 | 原生 RGB 帧 | 源视频 | 视频组 | 动作对 |
|---|---:|---:|---:|---:|
| train | 70 | 24 | 24 | 57 |
| val | 12 | 4 | 3 | 2 |
| test | 14 | 3 | 3 | 22 |
| 合计 | 96 | 31 | 30 | 81 |

视频组按 24/3/3 划分。val 中两个高度近重复视频归同组，因此包含4个源视频。帧数随视频组大小分布。

- `manifests/train.jsonl`、`val.jsonl`、`test.jsonl`：逐帧入口，记录 RGB/pose 绝对路径、原尺寸、源 ZIP/member、0-based frame_idx、时间戳、视频/图片/像素 SHA256、质量与复核证据。
- `pairs_train.jsonl`、`pairs_val.jsonl`、`pairs_test.jsonl`：同视频、同估计镜头的参考A/目标B，字段为 `source_rgb_path`、`target_rgb_path`、`source_pose_path`、`target_pose_path`。每对保存身体/左右手块/脸的动作距离与准入原因。
- `poses/<clip>/<frame>.json`：原生像素坐标的 DWPose134；布局为 body18 + foot6 + face68 + hand21 + hand21。`candidate`、`confidence` 保留原始输出；SimCC响应可大于1，属于原始响应值。
- `keypoint_valid_mask`：raw response >=0.3 且在原图内的点；`confidence_for_training` 对无效点置0。训练和动作距离使用该有效口径。原坐标及分数完整保留，原始pose路径另存 `raw_pose_path`。
- `quality_review.json`：307张候选的 Codex 原生ROI视觉复核，`human_confirmed=false`；正式96帧均为pass。
- `summary.json`、`split_registry.json`、`selection_audit.json`：数量、归组与筛选记录。
- `source_verification.json`：96帧/31视频逐源重解码通过；`near_duplicate_verification.json`：全部96张导出图的检查；`READY.json` 绑定各证据文件 SHA256。
- [preview.png](preview.png)：train/val/test各两张样例，展示原图缩略图及原生脸/手裁剪；缩放只用于显示。

在 `ssh sg` 后验证清单与图片：

```bash
HIA_PY=/home/shangguanrz/miniconda3/envs/deepgen/bin/python
HIA_CODE="/home/shangguanrz/project/pic-edit/experiments/6.qwen-controlnet union/hia_face_hand_dataset_20261026/scripts"
HIA_RELEASE=/data/shangguanrz/pic-edit-datasets/HIA_face_hand_v1_20261026/video_split_v1
"$HIA_PY" "$HIA_CODE/hia_build.py" verify --out "$HIA_RELEASE"
```

返回 `passed: true`、`errors: []` 即通过。需要重新核对源视频像素时，给输出报告选择未使用的新文件名：

```bash
"$HIA_PY" "$HIA_CODE/hia_audit.py" --release "$HIA_RELEASE" \
  --out "$HIA_RELEASE/source_recheck_v1.json" --workers 8
```

读取一个训练对：

```python
import json
from pathlib import Path
from PIL import Image

root = Path('/data/shangguanrz/pic-edit-datasets/HIA_face_hand_v1_20261026/video_split_v1')
with (root / 'pairs_train.jsonl').open() as handle:
    pair = json.loads(next(handle))
source = Image.open(pair['source_rgb_path']).convert('RGB')
target = Image.open(pair['target_rgb_path']).convert('RGB')
pose = json.loads(Path(pair['target_pose_path']).read_text())
xy = pose['candidate']                    # 134 x 2，原图像素坐标
valid = pose['keypoint_valid_mask']        # 134，逐点有效性
scores = pose['confidence_for_training']   # 无效点为0的原始响应
assert len(xy) == len(valid) == len(scores) == 134
```

## 关键结论与检查范围

原库已清点25,000个视频。本版以每卷100段、共2500段分层样本为主，连同性能试跑采用 `full_scan_v4` 中2880个视频的记录。粗筛1 FPS、最多8帧；23个清晰来源4 FPS加密。三个池去重得到307张候选，视觉复核为98通过、164拒绝、45存疑；排除校准视频的2帧后，正式保留96帧。

24张通过视觉复核的图中，模型有102个body/foot点越过下边界；脸和双手的110个可信点均在图内。出画点由显式mask屏蔽，原始坐标与响应不改。PNG与声明源帧的OpenCV BGR uint8像素字节哈希逐帧一致，时间戳容差为0.0001秒。

全部96张图参与导出后近重复检查：12对pHash/RGB均值候选再以128×128 RGB的MAE<=5、NCC>=0.995核对，跨集合确认近重复为0。视频/图片哈希与分组交叉检查为0冲突。每个集合均有可用动作对，固定准入为body>=0.06或任侧hand>=0.10或face>=0.06，时间间隔>=0.3秒，无效点不参与距离。

复核来源为Codex视觉模型；源视频的妆容和画面风格保留。本版交付原生RGB、2D pose及动作对；SMPL-X、depth、normal和模型训练缓存尚未生成。人脸近邻审计保存在 `identity_audit.json`，视频协议允许同人物跨集合，`cross_identity_independence_verified=false`。

本地代码回归测试168项及29项子测试通过，远端Python语法与真实数据验收通过。所有原始视频/图片保持原位。

## 与其他实验的关系

上游是 `/data/shangguanrz/pic-edit-datasets/HIA-RAW`，借鉴 CHAMP_pilot_20261024 的抽帧、wholebody134与动作配对思路；CHAMP10条原视频的冻结归属保留。正式31个HIA源视频SHA256与CHAMP10条原MP4重新比对，匹配数为0。

后续几何预计算与训练数据准备以本版manifest/pairs为入口。`breadth_expansion_v1`、`dense_focus_004418_v1` 为单独保留的补样候选，未进入本版。其他失败或诊断目录没有本版的发布标记。

代码位于 `/home/shangguanrz/project/pic-edit/experiments/6.qwen-controlnet union/hia_face_hand_dataset_20261026/scripts`；来源清点、阈值配置、逐轮选择清单和代码快照保存在父目录 `provenance/`。`.metadata_staging` 保存元数据原子发布的写入留痕。
