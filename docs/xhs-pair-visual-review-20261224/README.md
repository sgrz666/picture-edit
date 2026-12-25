# 小红书存量待审队列与积压 `review` 全量目检（2026-12-24）

## 实验目的

对 `xiaohongshu(single-rl)/pending/历史配对待核_20261224/` 内基线 2,580 对单人历史候选（队列 2,566 对 + 队列外 14 对）执行完整两轮（Round 1 `overview`/`cross` 筛查 + Round 2 高清 `A|B` 复核）逐对目检，并对先前遗留的 11 对 `review` 积压样本（`pic-v12` 5 对、`pic-v11` 3 对、`pic-v5` 3 对）做高清 `A|B` 复核定夺，消除全部 `review` 积压，为下游源目录清理与四库同步提供完整、无漏判、无重复的逐对最终判定表。

## 里面有什么

- `round1_overview_verdicts.jsonl` —— Round 1 全量初筛判定（530 行：529 个 `note_index` + 1 个 `cross` 对 `author7_pair_60f860e6ffeae10f53365b95`，覆盖 133 张 `overview/` + 1 张 `cross/`）。
- `round2_ab_verdicts.jsonl` —— Round 2 高清 `A|B` 复核判定（306 行：295 对 `pending_history` 候选 + 11 对 `backlog_review` 积压；均基于 >=560px/侧 `A|B` 拼图逐对定夺）。
- `pending_history_final_verdicts.jsonl` —— `pending/历史配对待核_20261224/` 2,580 对最终判定表（无漏判、无重复、0 `review`；字段含 `sid`/`pair_id`/`source_tag`/`note_id`/`fa`/`fb`/`pa`/`pb`/`verdict`/`reason`/`verdict_source`）。
- `backlog_review_verdicts.jsonl` —— 既有 11 对 `review` 积压最终判定表（`pic-v12` 5 对、`pic-v11` 3 对、`pic-v5` 3 对，0 `review`）。
- `author3_one_video_verdicts.jsonl` —— 全量复扫新发现的 `author/3.小野一舟/one` 5 对未目检单人视频对最终判定表（5/5 `bad`）。
- `a1a2_two_video_verdicts.jsonl` —— 全量复扫新发现的 `author1_video_sft`（58 对）+ `author2_video_sft`（25 对）共 83 对双人视频 SFT 两轮最终判定表（59 `good` / 24 `bad` / 0 `review`）。
- `picv6_v12_one_final_verdicts.jsonl` —— `pic-v6` ~ `pic-v12/one/pictures/`（1,145 个独立单人笔记 / 3,212 张原图）新配对 351 对两轮最终判定表（260 `good` / 91 `bad` / 0 `review`；SFT 153 对、RL 204 对）。
- `scripts/prepare_review_20261224.py` —— Round 2 候选归集（含已移走帧 `todelete/visual_review_pending_20261224/` 路径回退）、560px/侧 `A|B` 复核图渲染及 chunk worklist 生成脚本。
- `scripts/aggregate_verdicts_20261224.py` —— Round 1 + Round 2 判定归并脚本，强制校验 2,580 + 11 条完整性、无重复且 `verdict in {"good", "bad"}`（零 `review`）。
- 下游同步与核验报告：仓库 [`scripts/data/sync_xhs_review_20261224.py`](../../scripts/data/sync_xhs_review_20261224.py) 与服务端 `sg:/data/shangguanrz/xhs_review_final_20261222/sync_20261224_report.json`。
- 服务器端 Round 2 资产：`/data/shangguanrz/xhs_review_20261224/round2_sheets/`（306 张高清 `A|B` 图、`round2_index.json`、`worklists/`）。

## 关键结论

1. **`pending/历史配对待核_20261224/`（2,580 对，feed `single-rl`）**：
   - Round 1 筛查（2,566 对）：`good` 2,320 / `bad` 177 / `review` 69（共 246 对进入 Round 2）；叠加上轮先标 `bad_pairs.jsonl` 144 对与队列外 14 对（`picv4` 3 + `picv5` 11，其中队列外 `9/14` 确认为 `bad`），去重后共 **295** 对进入 Round 2 高清 `A|B` 复核。
   - 最终聚合（2,580 对）：**`good` 2,349 / `bad` 231 / `review` 0**（Round 1 直通 `good` 2,285 对，Round 2 复核定夺 295 对）。
   - Round 2 高清复核推翻了历史 `bad_pairs.jsonl` 中的 **39** 对误判为 `good`（主要为单人 RL 合法换装/换场景误判），并推翻 Round 1 标记 **26** 对为 `good`。
2. **既有 `review` 积压（11 对）**：
   - 最终聚合：**`good` 0 / `bad` 11 / `review` 0**，全部确认为 `bad`（`pic-v12` 5 对拼贴/手持拍立得翻拍、`pic-v11` 3 对相框翻拍/梗图拼贴、`pic-v5` 3 对强逆光+重度美颜及发色/肤色剧变导致身份无法可靠确认）。
3. **总覆盖**：2,580 + 11 = **2,591** 对全部产出 `good`/`bad` 最终判定，零 `review` 积压。
4. **源目录清理、`pending/` 对账与四库同步（`sync_20261224_report.json`）**：
   - **源目录清理（MD5 校验 0 mismatch，`frames/images/` 0 删图）**：
     - `pic-v12`：5 `review` -> 5 `bad`（`rl` 4 对：`854 -> 850`；`sft` 1 对：`187 -> 186`），已备份至 `pic-v12/todelete/visual_review_20261224/` 并逐文件 MD5 校验后删除原目录。
     - `pic-v11`：3 `review` -> 3 `bad`（原目录已位于 `pic-v11/todelete/visual_review_20261222/`），已更新 `review_queue_v11v12_20261222/verdicts.jsonl`（8 条全部定夺，剩余 `review=0`）。
     - `pic-v5`：3 `review` -> 3 `bad`（`one/rl`：`5,067 -> 5,064`），已备份至 `pic-v5/todelete/visual_review_20261224/one/rl/` 并逐文件 MD5 校验后删除原目录。
   - **`pending/` 同步**：
     - `pending/single-v1`：`165 -> 141` 对（清理 24 对 `bad`，`frames` `141 -> 109`，`0` 删图），141 对 `good` 已备好待 `single.lock` 释放后转正进 `single-rl`。
     - `pending/历史配对待核_20261224`：从 2,580 基线完整对账为 `2,349` `good` / `231` `bad` / `0` `review`（39 对历史误判 `good` 帧已核验回补、`9/14` 队列外 `review` 判 `bad` 过滤），`frames` `2,703 -> 2,358`（`0` missing RGB），远端 `review_queue_pending_history_20261224/` 已保留 `.bak_20261224_sync` 后更新。
   - **四大正式训练库同步**：
     - `xiaohongshu(two)`（未锁定）：先同步清理 9 对 `author8_video_sft` + 1 对 `picv12`（`6,491 -> 6,481`），后经全量复扫再清理 24 对 `author1_video_sft`/`author2_video_sft` 坏对至 **`6,457` 对**（`frames 7,144`、`geo 5,998`、`ok=True`，全部目录已 MD5 备份至 `todelete/` 后删除）。
     - `xiaohognshu(two-rl)`（未锁定）：先清理 4 对 `picv12`（`14,707 -> 14,703`），再清理 24 对 `author1_video_sft`/`author2_video_sft` 坏对至 **`14,679` 对**（`frames 10,717`、`geo 13,021`、`ok=True`）；`pending/` 全部清零（`pending/历史配对待核_20261224` `3 -> 0`，`pending/作者复核_20261224` `70 -> 0` 归入 `excluded/` 计 113 对）。
     - `xiaohongshu(single-rl)` 与 `xiaohongshu(single-sft)`（**2026-12-25 07:38 `PID 3495859` 释放 `single.lock` 并发布 4,781 帧单人几何后已完成终版同步与验收**）：
       - `xiaohongshu(single-rl)`：`14,406 → 14,542 →` **`14,537` 对**（`-5` 漏删坏对 + `+141` `single-v1` 转正 `-5` `author3_video_sft` 坏对；`frames 11,478`、`geo 14,292`；`pending/作者复核_20261224` `114 → 0` 归入 `excluded/` 计 497 对；`ok=True`）。
       - `xiaohongshu(single-sft)`：`9,328 → 9,223 →` **`9,218` 对**（`-105` 漏同步坏对 `-5` `author3_video_sft` 坏对；`frames 8,503`、`geo 9,160`；与 `single-rl/sft.jsonl` 精确一致 `9,218 == 9,218`；`ok=True`）。
       - 全四库终版对账：`miss_f=0 / dangling=0 / bad_geo=0 / miss_rgb=0`，双侧 SFT/RL 子集完全对齐（`single 9,218 == 9,218`，`two 6,457 == 6,457`），全部 9 份 12-23/24 判定表共 15,647 行实现 `review = 0`。
5. **全量复扫补漏与未配对原图挖掘目检（2026-12-24 19:15 ~ 22:25）**：
   - **源目录补清**：将 `pending_history` 231 对确认坏对对应的全部 **249 个源 pair 目录**（跨 14 份源 manifest）备份至 `todelete/visual_review_20261224_pending_history/` 并逐文件 MD5 校验删除（`0` mismatch），14 份 manifest 留 `.bak_20261224_source_cleanup` 同步更新（报告 `pending_history_source_cleanup_20261224.json`）。
   - **`author/3.小野一舟/one` 视频对补审**：全仓零历史目检记录的 5 SFT + 3 RL（5 对去重）经高清 A|B 逐对复核 **5/5 判 `bad`**（全部含大号中文字幕/花字贴纸），8 个源目录已备份删除（`0` mismatch），已纳入待锁释放后的单人库过滤脚本。
   - **`author1_video_sft`（58 对）+ `author2_video_sft`（25 对）双人视频补审**：19 张 note 拼图初筛 + 32 对高清 A|B 第二轮复核（推翻 8 对误判），最终 **59 `good` / 24 `bad` / 0 `review`**（`author1` 9 对背影/重度遮脸，`author2` 15 对中文字幕/绿勾/3×3 取景网格/贴纸），已同步清理源目录及 `xiaohongshu(two)` / `xiaohognshu(two-rl)`（报告 `a1a2_two_video_cleanup_20261224.json`）。
   - **`pic-v6` ~ `pic-v12/one/pictures/` 单人原图新配对与两轮目检**：全盘扫描发现 1,145 个独立单人笔记（3,212 张图，与单人库零重叠）从未配对；在 GPU 1 跑完 `pair_mine.py` + `export_clean_pairs.py`（官方 SFT/RL 门限）导出并集 **351 对**（SFT 205 + RL 281，87 notes）至 `raw-picures/pic-v6_v12_one_single_20261224/pairs/{sft,rl}`；两轮全量目检（22 页总览 + 33 张 600px/侧 四联高清 A|B，推翻 38 对误判）最终 **`good` 260 / `bad` 91 / `review` 0**；MD5 校验备份删坏后净余 **SFT 153 对（42 notes）**、**RL 204 对（59 notes）**（`0` mismatch，报告 `picv6_v12_one_cleanup_20261224.json`）。

## 与其他实验的关系

- 上游：承接 `docs/xhs-pair-visual-review-20261222/`（遗留 `pic-v5` 3 对 `review`）、`sg:/data/shangguanrz/xiaohongshu/review_queue_v11v12_20261222/verdicts.jsonl`（遗留 `pic-v11` 3 对与 `pic-v12` 5 对 `review`）及 `sg:/data/shangguanrz/review_queue_pending_history_20261224/`（历史待核队列 2,566 对 + 基线 `pairs.jsonl.bak_20261224_visual_review` 2,580 对）。
- 下游：已通过 `scripts/data/sync_xhs_review_20261224.py --apply` 完成 `pic-v12`/`pic-v11`/`pic-v5` 源清理、`pending/` 两队列对账以及 `xiaohongshu(two)`、`xiaohognshu(two-rl)` 同步验收；待 `single.lock` 释放后可重跑 `sync_xhs_review_20261224.py --apply` 补齐 `xiaohongshu(single-rl)` 与 `xiaohongshu(single-sft)` 同步。
