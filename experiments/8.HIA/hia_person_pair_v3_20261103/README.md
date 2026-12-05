# hia_person_pair_v3_20261103 —— HIA 双人配对数据集 V3 构建流水线

## 实验目的

在 HIA v2 主集之上构建 V3 版双人姿态配对训练集：以「膝盖以上完整画面、单手可训练、无可见糊手、脸 presence-only」为帧级门，重判 v2 主集并密集抽帧补新；经去重（像素 SHA 直连 + pHash 候选原图确认）、同视频跨 shot 双向配对、8 源上限后发布 summary / registry / audit。

## 里面有什么

- `scripts/v3_run.py` / `v3_pipeline.py`：入口编排与密集抽帧（全候选评估 → 运动自适应选帧 → 第二遍解码只落选中帧）。
- `scripts/v3_frame_quality.py` / `v3_quality.py` / `v3_body.py`：帧级判定门（脸 presence-only、单手 trainable、无糊手、膝盖以上）。
- `scripts/v3_hands.py` / `v3_hand_audit.py`：独立原生手部定位（检测失败不推断无手）与盲审材料。
- `scripts/v3_models.py`：常驻 YOLOX / DWPose / SCRFD 检测模型（强制 CUDA，不静默回退 CPU）。
- `scripts/v3_motion.py`：运动幅度分数与自适应选帧。
- `scripts/v3_duplicates.py`：流式去重审核。
- `scripts/v3_migrate.py`：按 V3 门重判 v2 主集，硬链接合格帧。
- `scripts/v3_finalize.py` / `v3_verify.py` / `v3_review.py`：视频级 split、跨 shot 双向配对、发布校验与接触表（选中帧画膝盖/手点，拒检帧回解码显示糊手/身体原因）。
- `scripts/run_after_extract.sh`：抽帧后置步骤。
- `configs/`：质量门审计配置（`quality_gate_audit_v3.json`）与严格门配置（`hia_v3_kneeup_hand_strict_v1.json`）。
- `report/audit/`、`report/contact_sheets/`：审计报告与选中帧接触表。
- `tests/test_v3_contracts.py`：契约测试。
- `logs/`、`source/`：运行日志与输入源。

## 与其他实验的关系

上游是 `8.HIA/hia_dataset_v2_20261026/`（V2 数据集流水线；V3 门重判其 main_pass 帧）。产物服务双人交互姿态训练线（Hi4D / 双人交互族实验）。

> 2026-11-21 由 `experiments/` 根目录归入本族（此前游离于各族之外且无 README）。
