# HIA 脸手清晰数据集构建

从 sg:/data/shangguanrz/pic-edit-datasets/HIA-RAW 选取单人、脸和双手可评估且清晰的动作帧。正式V1已生成，采用用户确认的完整视频隔离口径，同人物的不同视频可跨集合，用于评估新动作。

正式入口为 `sg:/data/shangguanrz/pic-edit-datasets/HIA_face_hand_v1_20261026/video_split_v1`：train 70帧/57对、val 12帧/2对、test 14帧/22对，共96帧、31视频、81对。结构、全帧源像素回验、全导出帧近重复检查均通过，READY.json已生成。

使用与验证见 [正式版说明](release_v1/README.md)，可看 [六帧原生ROI预览](release_v1/preview.png)。scripts/保存私有构建、复核、分组、源回验及发布模块，tests/覆盖来源、ROI、有效点mask、分组和动作距离；168项测试及29项子测试通过。inspection/保存逐帧模型视觉复核证据，release_v1/保存正式版报告的本地副本。

本版采用full_scan_v4的2880个视频记录，307候选中98张视觉pass，排除校准视频2帧后为96张。原始RGB与关键点保留；出画身体/脚点显式mask，脸手清晰标准保持。交付含2D pose，SMPL-X/depth/normal尚未生成。

上游为HIA-RAW；借鉴CHAMP_pilot_20261024的无损抽帧、DWPose和配对流程，保留CHAMP源视频冻结归属。后续几何与训练缓存以正式manifest/pairs为入口。完整方案在 docs/superpowers/specs/2026-10-26-hia-face-hand-dataset-design.md。
