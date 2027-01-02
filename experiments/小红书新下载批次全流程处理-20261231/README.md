# 小红书新下载批次全流程处理-20261231

## 1. 实验目的

把 2026-12-25 至 12-29 新下载的 7 批小红书单人图文，按 SDPose-Wholebody + YOLO11x 唯一骨架标准跑完「冻结清单 → 特征提取 → 配对挖掘 → 两轮目检 → 白名单暂存 → SDPose 条件骨架与 SMPL-X 3D 几何 → 四项正式库只读 Dry-Run 合并审计」，交付可直接授权入库的净新增对与带时间戳快照。全程不改动四个正式库、不删移任何原图/视频；GPU 2 在几何阶段按用户要求停用，全部几何任务落在 GPU 0/1。

## 2. 里面有什么

- `scripts/`：本实验自包含的全部入口与单测。`build_inventory.py`（7 批清单冻结）、`extract_features.py` + `mine_pairs.py` + `build_review_sheets.py`（三卡 SDPose 特征、双人/单人配对挖掘、审图页构建）、`v12c_review_helper.py`（V12c 双人两轮目检）、`note_review_helper.py`（新批次笔记级 R1 展开 + 640px A|B R2 高清复核汇总）、`stage_and_audit.py`（白名单暂存、几何索引、只读 Dry-Run 合并审计）、`run_geo_shard.sh`（单人三阶段几何分片执行器）。单测 `test_inventory.py` 6/6、`test_pipeline.py` 11/11、`test_stage_and_audit.py` 7/7、`test_note_review_helper.py` 5/5，共 29/29 PASS（在 `sg` 的 SDPose venv 下运行）。
- `report/`：脱敏汇总 JSON，含 `mined_full_summary.json`、`review_note_r1_summary.json`、`review_note_r2_index.json`、`review_final_summary.json`、`staged_single_pairs_summary.json`、`staged_single_geometry_summary.json`、`index_single_geometry_summary.json`、`dryrun_merge_report_pre_geometry.json` 与 `dryrun_merge_report_final.json`。不含签名 URL、token 或原图。
- 服务器主目录 `sg:/data/shangguanrz/小红书新下载批次全流程处理_20261231/`：
  - `data/manifest_full.json`（`input_sha = 3bdf89d78c7f84d1d1dfbf72015ae0cad8450aac4db4894fb177cdeba27a8c4f`，SHA256 `ddd71ac6...`）：7 批冻结清单，1,093 篇 / 9,525 张原图，0 异常，与四库 0 重叠。
  - `data/cache/f133ce5de798667b176ac427470767293ac3c73cc92c81d508d684f083a70e18/` + `output/features_full_w6/done-{0..5}.json`：SDPose-Wholebody + YOLO11x 全量特征，`ok_single = 6,478`、`ok_dual = 359`。
  - `output/mined_full/review_queue.json`（SHA256 `f9a6d995e6c89926d4af57375df1928a3f0415a11b9add9c37d68ff4ee7b6473`）：单人 3,401 候选（SFT 2,018 / RL 严格 2,864 / 并集 3,401，534 篇 / 2,493 帧），双人 37 候选（SFT 14 / RL 37），与四库 0 重叠。
  - `output/v12c_review/final/`：历史 V12c 双人 343 对两轮目检终判 253 good / 90 bad / 0 review；批准 RL 253 对（153 帧）、SFT 69 对（72 帧）。
  - `output/review_note_r1/`：138 页单人笔记总览页 + 2 页双人 A|B 页（2,540 张图 SHA256 全过）；`single_r1_note_verdicts.jsonl`（534 篇：430 good / 62 mixed / 42 bad）、`dual_r1_verdicts.jsonl`（37 对：4 good / 7 review / 26 bad）、`r1_pair_verdicts.jsonl`（展开 3,438 对：2,645 good / 439 bad / 354 review，自动护栏触发 295 对）。
  - `output/review_note_r2/`：354 对 / 89 页 640px 2×2 A|B 高清页（`r2_scope = review_only`），`r2_verdicts.jsonl` 二元终判 321 good / 33 bad。
  - `output/review_final/`：终版 `approved_single_sft.json`（1,764 对 / 1,422 帧 / 342 篇）、`approved_single_rl.json`（2,955 对 / 2,229 帧 / 483 篇）、`approved_dual_sft.json`（3 对 / 3 帧）、`approved_dual_rl.json`（11 对 / 11 帧）、`final_verdicts.jsonl`（2,966 good / 472 bad，0 review）。
  - `output/staged_single/`：标准 `xhs_rl_v1` 帧表/配对表（`source_tag = xhs_new_20261231`）、`geometry_manifest.json` 与 `geometry/`；`geometry/skeleton/sdpose_2d` 2229 帧 134 槽条件骨架，`geometry/{smplx,depth,normal,records}` 2219 帧 `sdpose_opt` 资产；`pairs/pairs_index_geometry.jsonl` 与 `pairs/strict_metrics.jsonl`。
  - `output/merge_dryrun_final/`：四项正式库只读 Dry-Run 报告 `dryrun_merge_report.json` 与带时间戳快照 `formal_snapshot_20270102_*.json`。

## 3. 关键结论

- **下载与挖掘**：1,093 篇 / 9,525 张原图（跳视频 59、失败/其他 911，均为抓取端已记录状态），四库重叠 0；单人候选 3,401 对、双人 37 对，全部经 SDPose 特征提取与门禁筛出。
- **两轮目检**：R1 笔记级 534/534 全覆盖（430 good / 62 mixed / 42 bad），展开后 2,645 对直接通过、439 对直接判坏、354 对进 R2；R2 高清 354 对终判 321 good / 33 bad（拒因主要是中文摆拍教学文字叠层、相框/白边/时间戳、连拍姿态重复）；最终 2,966 good / 472 bad / 0 review。
- **单人几何**：2229 帧条件骨架 100% 完成；2219/2229 帧完成 SDPose 引导 SMPL-X 优化与 depth/normal/smplx/records 渲染，10 帧因 `person_not_detected_at_official_threshold` 记为合法缺口；双端几何完整对 2,930/2,955（25 对因缺帧剔除）。按 `bg_sim ≥ 0.83、l1_bg ≤ 26、person_col_sim ≥ 0.52、face_sim ≥ 0.38`，strict SFT 就绪 1,826 对。
- **Dry-Run 合并审计（只读正式库）**：4 条投影路径全部 `frame_sha_overlap = 0`、`frame_id_collision = 0`、`pair_id_collision = 0`、`reversed_pair_overlap = 0`、`holdout_affected_pair_count = 0`、四库笔记重叠 0、锁状态全空、正式库审计前后未变，`ready_for_authorized_merge = true`。净新增：`xiaohongshu(single-rl)` +2,229 帧 / +2,955 对（SFT 1,764，RL-only 1,191，带几何 2,930）；`xiaohongshu(single-sft)` +1,422 帧 / +1,764 对（带几何 1,749）；`xiaohongshu(two)` +72 帧 / +69 对；`xiaohognshu(two-rl)` +153 帧 / +253 对（SFT 69，RL-only 184）。**正式写入尚未执行，等待用户授权。**
- **核心 SHA/代码版本**：`note_review_helper.py` `26cc0c9c...`、`stage_and_audit.py` `ca613ef3...`、`mine_pairs.py` `27416e16...`、`build_inventory.py` `244fac6f...`；SDPose 模型/特征缓存 `f133ce5d...`；队列 `f9a6d995...`；R2 终判 `84954e76...`；正式库快照 `fc91b1ff...`。

## 4. 与其他实验的关系与续跑入口

上游是 7 批公开笔记下载（含 `20261229-OpenCLI续采` 500/500）与历史 `V12c` 双人目检；本实验只产出暂存的白名单、几何与只读审计，尚未写入 `xiaohongshu(single-rl)` / `xiaohongshu(single-sft)` / `xiaohongshu(two)` / `xiaohognshu(two-rl)`。新批次双人批准 3 对 SFT / 11 对 RL 已记录在 `output/review_final/`，尚未跑双人 MultiHMR/PromptHMR/SDPose-opt 几何，后续按授权另起双人几何批或并入 V12c 双人几何流程。

正式入库续跑入口（仅在明确授权后执行）：先按 `docs/XHS_AGENT_GUIDE.md` §6 做带时间戳正式库备份，再以 `output/staged_single/` 与 `output/v12c_review/final/reviewed/` 为唯一输入，按 `output/merge_dryrun_final/dryrun_merge_report.json` 的四条投影逐库写入帧表、配对表、几何索引、summary 与 README，写完重新读取对账并复核全部 SHA。几何阶段不复用 GPU 2；如需重跑，使用 `scripts/run_geo_shard.sh <shard> <gpu>` 且 `<gpu>` 仅取 0 或 1。
