# HIA 几何拒检帧诊断与修复 (`hia_geometry_repair_20261031`)

## 1. 实验目的

全量几何作业 `HIA_geometry_v1_20261029/jobs/20261029T151254Z_df4ba96b` 结束时留有 13 个拒检帧(原因全部为 `smplestx_subject_disagrees_with_hia_primary`,即 YOLOv8x 最大人体框与发布版 primary 框 IoU < 0.3)。本实验在不触碰冻结几何根(签名 `3e21b2c1`,24 个文件锁定)的前提下,查清 13 帧的真实性质并完成几何账目闭合。

## 2. 里面有什么

- `scripts/hia_failure_diagnosis.py`:只读诊断。对 13 帧复现冻结检测策略(YOLOv8x conf=0.5、classes=0、最大框 IoU<0.3 门禁),以 BGR uint8 正确输入重跑检测,渲染「RGB | 标注框」诊断图并统计 IoU/primary 覆盖率/同 clip 兄弟帧完成度。输出到远端 `HIA_geometry_v1_20261029/repair_review_20261031/`(diagnosis.json + diag/*.png + contact_sheet.png)。
- `scripts/hia_geometry_frozen_reference.py`:冻结版 `hia_geometry.py` 的原样副本,留作对照。
- `scripts/hia_geometry.py`:修复副本。与冻结版仅两处记录在案的偏离:(1) YOLO 输入改为 BGR uint8(上游 SMPLest-X 官方 `main/inference.py` 与冻结版均把 `load_img` 的 RGB float32 直接喂给 ultralytics,后者按 BGR 约定再翻转通道,边界样本检测被系统性削弱);(2) 新增 `--adjudicated-primary-frame-id`,对目检确认主体无歧义而检测碎裂/漏检的帧,改用受质量门约束的发布 primary 框拟合并在 `estimator.box_selection` 留痕。独立签名 `df6f8f5c069ad027`,独立输出根、锁、frame index 与失败账本。
- `scripts/build_report_assets.py`:生成合并覆盖账目(merged_coverage_20261031.json)、修复帧对照图、六联图与规模演进图。
- `input/failure_diag/`、`input/report_assets/`、`input/showcase/`、`input/qc/`:从远端拉回的诊断与报告素材。
- `report/`(待补):Word 报告由 `reports/hia_dataset_status_20261031/` 生成,产物在 `reports/` 下。

## 3. 关键结论(实测数字)

- 13 帧判定:**6 帧通道序误杀**(BGR 修正后最大框 IoU 0.780–0.989,本应直接过 0.3 门禁)、**2 帧无检出**(002830 特殊服装、006303 翻拍屏,走已冻结的 `--fallback-hia-primary` 路径)、**4 帧检测碎裂/主体漏检**(005692×2 裙摆碎裂 IoU≈0.15、023549×3 台上主体未检出而检出全为台下观众 IoU≈0.01,判定 primary 拟合)、**1 帧排除**(017323_000023,primary 框被 LED 大屏翻拍人脸污染,修复反而引入错误几何)。
- 修复执行:12 帧一次成功、0 失败、耗时 52 秒;box_selection 分布 = 5×`official_yolov8_largest` + 2×`hia_primary_after_official_no_detection` + 5×`hia_primary_repair_adjudicated_after_official_disagreement`;每帧九类产物齐全并带 SHA256。
- 账目闭合:期望 22,276 = 冻结完成 22,263 + 修复 12 + 排除 1,待处理 0(见 `repair_review_20261031/report_assets/merged_coverage_20261031.json`)。
- 连带影响:typed cache 中 missing_geometry train=32 对由 11 个失败帧引起;12 个修复帧的 pairs 可在全量装配后回填,排除帧的 pairs 永久剔除。

## 4. 与其他实验的关系

- **上游**:`HIA_processed_v2_full_20261027/release`(全量发布)与 `HIA_geometry_v1_20261029`(冻结几何,零改动);诊断依据来自 `hia_geometry_training_20261029` 的 failures.jsonl。
- **下游**:`HIA_native_v5_20261029` typed cache 装配(`hia_training.py prepare`)——修复根可在全量装配后以合并视图 resume 回填 pairs;Word 报告 `reports/hia_dataset_status_20261031/HIA脸手数据集构建状态报告_20261031.docx`。
- **远端对应物**:脚本同步于 `sg:~/project/pic-edit/experiments/hia_geometry_repair_20261031/scripts/`,产物在 `/data/shangguanrz/pic-edit-datasets/HIA_geometry_repair_v1_20261031/` 与 `.../HIA_geometry_v1_20261029/repair_review_20261031/`。

## Sapiens 手部修复补充（2026-11-03）

[`sapiens-hand-repair-20261103/README.md`](sapiens-hand-repair-20261103/README.md) 记录用户指定的六帧遮挡失败复现、局部手臂修复和独立验证。实验修正双手接近即删一侧、前伸手误判背手、隐藏损失扭曲躯干及 `flat_hand_mean` 约定不一致的问题；结果在 `/data/shangguanrz/pic-edit-experiments/hia-hand-repair-20261103/repair_v3_final_1614/`。18 条回归测试和六帧参数重建检查通过；身体误差并非六帧全部下降，详见逐帧对照。上游数据根在本轮期间被外部更名为 `pic-edit-datasets-test`，复现使用显式路径映射及 SHA256 校验。

