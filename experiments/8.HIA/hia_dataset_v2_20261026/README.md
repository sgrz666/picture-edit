# HIA 规模化脸手数据集 V2 (`hia_dataset_v2_20261026`)

## 1. 实验目的

解决 `HIA_face_hand_v1_20261026` 因「脸 + 双手同时 `laplacian_var >= 60` + 逐张人工质检」导致最终仅剩 96 帧 / 31 视频 / 81 pairs 的规模瓶颈，同时通过多尺度频域与独立 MediaPipe 置信度门禁拦截运动模糊与严重手部重影（残影双指/条带拖影）：

- **主集 (`main_pass`)**：人脸清晰（SCRFD 5 点眼口特征区）且所有画面内可见手清晰无重影；出画手 (`out_of_frame`) 与躯干/衣物遮挡手 (`occluded`) 显式标记并在 `loss_mask` 与 `effective_confidence` 中关闭该侧手部监督；任何可见糊手/重影手 (`visible_blurry`) 或未知状态 (`unknown`) 整帧拒绝。
- **严格子集 (`strict/`)**：主集中双手均由独立 MediaPipe 21 点确认清晰且原始尺寸 `>= 48x24 px` 的帧与动作配对。

## 2. 目录结构与用法

- [`source/hia_source.py`](source/hia_source.py)：只读扫描 `HIA-RAW/videos/*.zip`（25 个分片共 25,000 视频），通过 Linux `memfd_create` 内存解码，不落盘临时 MP4。
- [`configs/hia_v2_anti_ghosting_v1.json`](configs/hia_v2_anti_ghosting_v1.json)：冻结的去手部重影与局部清晰度门禁（`gate_id: hia_visible_v2_antighost_2`，`min_laplacian_var=32.0`、`min_gradient_mean=1.65`、`min_normalized_laplacian=0.090`、`min_hf_ratio=0.0080`、`min_multiscale_ratio=5.40`、`min_short_side_px=18`、`max_aspect_ratio=3.5`、`min_handedness_score=0.78`）。
- [`scripts/v2_models.py`](scripts/v2_models.py)：常驻 ONNX Runtime `CUDAExecutionProvider` 运行 YOLOX-L、DWPose-LL-384 与 SCRFD-10G。
- [`scripts/v2_hands.py`](scripts/v2_hands.py)：结合前臂外推框 `expected_hand_box` 与 DWPose 手部 21 点框 `dwpose_hand_box` 调用独立 MediaPipe HandLandmarker，并提供半身出画证据 `_out_of_frame_evidence` 与躯干遮挡证据 `_torso_occlusion`。
- [`scripts/v2_quality.py`](scripts/v2_quality.py)：计算骨胶囊 + 掌心掩码内的原生像素梯度、归一化拉普拉斯、`hf_ratio` 与多尺度衰减比 `multiscale_ratio`，输出区域级 `loss_mask` 与分层标签 `audit_stratum`。
- [`scripts/v2_pipeline.py`](scripts/v2_pipeline.py)：流式解码 + GPU 推理 + 多线程手部质检与原子落盘（支持断点续跑与分片增量扩充）。
- [`scripts/v2_review.py`](scripts/v2_review.py)、[`scripts/v2_duplicates.py`](scripts/v2_duplicates.py)、[`scripts/v2_finalize.py`](scripts/v2_finalize.py)：盲审接触表生成、64-bit DCT `phash64` 五段倒排跨视频近重复检测、视频级 `train/val/test` 切分、有界动作配对及 `verify_v2` 全量哈希复核。
- [`scripts/render_showcase_strips.py`](scripts/render_showcase_strips.py)????????????????????????? SMPL-X 3D ????? 134 ??? 3D DWPose?nvdiffrast ?????? Depth ????? Normal ?????????? 8 ??????????
- [`scripts/v2_auto_scale.py`](scripts/v2_auto_scale.py)：**全自动端到端全量 25,000 视频流水线编排器**，串联 Stage 1（提取+门禁）-> Stage 2（pHash 近重复检测）-> Stage 3（视频划分与动作配对）-> Stage 4（全量哈希复核与契约校验），具备磁盘安全检查与断点续跑机制。
- [`run_full_scale.sh`](run_full_scale.sh)：一键启动脚本（支持前台执行与 nohup 后台守护）。
- [`configs/quality_gate_audit_v2.json`](configs/quality_gate_audit_v2.json)：16 个分层全部批准的质量门禁审计规则基线。
- [`tests/`](tests/)：93 项契约与回归测试（`pytest -v tests/`）。

## 3. 关键结论与实测数据

远端数据根目录：`sg:/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_20261026/`

1. **手部去重影校准 (`calibration_v1` → `calibration_v3`)**：
   - `calibration_v1`（未校准初始门 `min_laplacian_var=5.0`）在 50 个视频（298 帧）中漏放了 `001636_000295`、`015576_000063`、`013388_000153/203` 等高对比背景下的严重手部拖影帧（背景边缘拉高 `intensity_var`，导致原始 `laplacian_var` 虚高至 `20~176`，但 `normalized_laplacian < 0.085`、`multiscale_ratio < 5.3`）。
   - `calibration_v3` 采用 [`configs/hia_v2_anti_ghosting_v1.json`](configs/hia_v2_anti_ghosting_v1.json) 并将抽帧密度提升至 `sample_fps=4.0, max_frames=36`，在相同 50 个视频上解码评估 **1,356 帧**（耗时 74.7s，约 18.2 FPS），筛出 `main_pass=53` 帧、`strict=20` 帧，盲审图册 `qc/calibration_blind_v3` 确认此前全部重影手均被拦截为 `visible_blurry`（共拦截 619 帧模糊/重影手）。
2. **跨 25 分片主池扩充 (`dense_pool_v1`) 与正式发布 (`release_v2`)**：
   - 跨全部 25 个分片均匀抽取 **1,500 个视频**（每分片 60 个视频，`sample_fps=4.0, max_frames=36`），共解码评估 **45,016 帧**。
   - 相比 V1（96 帧 / 31 视频 / 81 pairs），`release_v2` 规模提升 **13.75 倍（帧数）** 与 **34.5 倍（训练配对数）**，且通过 `verify_v2(check_hashes=True)` 零误差校验：

| 指标 | V1 (`HIA_face_hand_v1_20261026`) | V2 主集 (`release_v2`) | V2 严格子集 (`release_v2/strict`) |
|---|---:|---:|---:|
| 扫描视频数 / 评估帧数 | 2,880 / 19,837 | **1,500 / 45,016** | **1,500 / 45,016** |
| 入选独立视频数 (`train / val / test`) | 31 (`22 / 2 / 7`) | **465 (`372 / 47 / 46`)** | **208 (`163 / 21 / 24`)** |
| 入选总帧数 (`train / val / test`) | 96 (`68 / 9 / 19`) | **1,320 (`1,085 / 132 / 103`)** | **534 (`444 / 44 / 46`)** |
| 动作配对 Pairs (`train / val / test`) | 81 (`52 / 9 / 20`) | **2,795 (`2,287 / 318 / 190`)** | **1,061 (`919 / 76 / 66`)** |
| `verify_v2(check_hashes=True)` | — | **`passed: True, errors: []`** | **`passed: True, errors: []`** |

## 4. 与其他实验的关系

- **上游**：原始数据集 `sg:/data/shangguanrz/pic-edit-datasets/HIA-RAW`；定位并解决了 `sg:/data/shangguanrz/pic-edit-datasets/HIA_face_hand_v1_20261026` 的过严误杀与人工瓶颈。
- **下游**：为 Qwen-Image-2.1 身体/手部/面部联合控制适配器（`6.qwen-controlnet union` 及后续实验）提供带区域 `loss_mask` 与 `effective_confidence` 的原生分辨率 RGB + 134 点 2D Pose + MediaPipe 21 点手部关键点训练与评测集。
