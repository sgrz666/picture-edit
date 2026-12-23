# 小红书未目检存量 · 全量目检与清理（2026-12-22 ~ 12-23）

> 覆盖 `docs/xhs-pair-review-coverage-audit-20261221/README.md` 盘出的全部「配对完成但从未目检」来源，外加 pic-v11 与 pic-v1 rl。判定规则、两轮流程沿用 [`../xhs-pair-visual-review-20261221/HANDOFF.md`](../xhs-pair-visual-review-20261221/HANDOFF.md) 第 1、2 节。

## 目的

把 12-21 盘点里剩下的 12,614 对 + 新产出的 pic-v11（928 对）+ 12-13 漏掉的 pic-v1 rl（531 对）一次审完；判坏的 pair 备份到 `todelete/` 后删除原目录、同步 manifest，并留下逐对判定表。**不重复审已经审过的来源**。

## 范围（本轮实审 13,941 对）

| 来源 | 对数 | 说明 |
|---|---:|---|
| author3 two 视频（a3vid） | 2,699 | sft 1,302 + rl 1,397；202 个视频 note。**132 对照片对 11-24 已审，跳过** |
| pic-v4 one | 1,819 | sft 648 + rl 1,171，266 note |
| pic-v5 one + two | 7,964 | one 2,718+5,142；two 21+83；994 note |
| pic-v11 two | 928 | sft 179 + rl 749；12-22 01:58 新配对，323 note |
| pic-v1 one rl | 531 | 12-13 那轮只审了 sft 283，rl 531 从未审 |
| **合计** | **13,941 对** | 132 对 author3 照片对 11-24 已审、本轮跳过，不重复审 |

不在本轮范围：`pic-v7`（用户此前明确「不处理」）、`author/8 one` 视频候选（只在 `choose/`，未导出 `pairs-final`）、`pic-v12`（另一会话并行采集并并入 U，见「未执行项」）。

## 方法

1. **资产**：`xhs_review_extra`（已有，1,728 张有效 note 拼图 + 1 张跨 note A\|B）直接复用；新建 `xhs_review_extra2`（pic-v11 169 张 + pic-v1 rl 83 张 note 拼图 + 1 张跨 note 拼图，脚本 `scripts/build_review_assets_extra2.py`）。单格 260px 高。
2. **第 1 轮**（note 级拼图）：1,962 个单元（1,960 张 note 拼图 + 2 张跨 note 拼图），切成 58 个 chunk（34 单元/个），逐张 ViewImage 看，标出可疑帧。得到 522 对候选（r1 bad 127 / review 395），涉及 388 个帧标记。
3. **第 2 轮**（高分辨率 A\|B）：对 522 对候选从原图重排 560px/侧 的 A\|B 复核图（`xhs_review_round2/`，21 个 chunk，26 对/个），逐对复核、允许推翻第 1 轮。**435 对被推翻**（第 1 轮 260px 缩略图误标率 83%，与 12-21 轮结论一致）。
4. **落盘**：判 `bad` 的 250 对 → copy 到各批次 `todelete/visual_review_20261222/...` → 逐文件 MD5 校验 → 删原 pair 目录 → 过滤 manifest（`total_pairs` 改写，`deleted_visual_review_20261222` 审计字段，原文件备份 `*.bak_2026-12-23_visual_review`）。`review` 的 3 对保留不动，列在 `review_queue.jsonl` 交人工。

## 关键结论

**本轮实审 13,941 对：good 13,688 / bad 250 / review 3。** 另 132 对 author3 照片对沿用 11-24 已审结论（good），合起来 `verdicts.jsonl` 共 14,073 行（good 13,820）。 判坏 250 对已全部备份并删除原目录（`backup_mismatch=0`、`src_still_there=0`、`backups_intact=250/250`）。

| 来源 | good | bad | review | 删除后剩余（manifest） |
|---|---:|---:|---:|---:|
| a3vid sft | 1,328 | 16 | 0 | 1,286 视频对（+42 照片对未动） |
| a3vid rl | 1,458 | 29 | 0 | 1,368 视频对（+90 照片对未动） |
| v4 one sft | 643 | 5 | 0 | 643 |
| v4 one rl | 1,132 | 39 | 0 | 1,132 |
| v5 one sft | 2,672 | 46 | 0 | 2,672 |
| v5 one rl | 5,064 | 75 | 3 | 5,067 |
| v5 two sft | 20 | 1 | 0 | 20 |
| v5 two rl | 81 | 2 | 0 | 81 |
| v11 two sft | 174 | 5 | 0 | 174 |
| v11 two rl | 740 | 9 | 0 | 740 |
| v1rl one rl | 508 | 23 | 0 | 508 |
| **合计（本轮实审 13,941）** | **13,688** | **250** | **3** | |

判坏根因：第三人/背景路人 165、手机 UI/截图/录屏 30（a3vid 相机 App 取景界面 26）、非真人/教程图/空景 28（v4 rl 卡通 AI 插画 27）、上下拼贴 9、换人/身份不符 6、相纸/印刷/海报 4、遮脸不可核 3、其他 5。

3 对 `review`（v5 one rl，均为 `6abd04f7` note：A 黑发黑衣 / B 铂金金发，强逆光+重度美颜，身份无法确认）：`pair_1826_6abd04f7`、`pair_2249_6abd04f7`、`pair_2597_6abd04f7`，见 `review_queue.jsonl`。

**与并行会话的交叉**：12-23 20:18（CST）另一会话已先删了 pic-v11 rl 的 2 对（`pair_253_6b_6b0a8737`、`pair_429_6a_6ac6e831`，备份在 `pic-v11/todelete/two/rl/`，与本轮判定一致），本轮识别为 `already_deleted_before=2`、不重复处理；同一时段该会话还把 pic-v8~v12 并入了 `xiaohognshu(two-rl)` 并启动了 `pic_v8_v12_geo` 几何拟合。

## 里面有什么

- `verdicts.jsonl` —— 逐对最终判定表（14,073 行 = 本轮实审 13,941 + 已审的 author3 照片对 132：sid / tier / set / batch / pair_id / note / frame / verdict / reason / source）。
- `review_stats.json` —— 按来源×档位的 good/bad/review 计数与判坏 tier 分布。
- `review_queue.jsonl` —— 3 对 `review` 待人工。
- `round1_candidates.json` —— 第 1 轮 522 对候选及帧级理由；`round2_verdicts.json` —— 第 2 轮 522 对复核结果；`round2_index.json` —— 第 2 轮 A\|B 复核图索引。
- `deletion_plan.json` / `deletion_report.json` —— 删除计划与执行报告（含 250 对 src/dst/status/reason、11 份 manifest 变更、目录数对账、review 清单）。
- `scripts/` —— `build_review_assets_extra2.py`（v11+v1rl 资产）、`make_worklists_r1.py`（第 1 轮 chunk）、`build_round2_assets.py`（A\|B 复核图）、`ROUND1_REVIEWER_INSTRUCTIONS.md` / `ROUND2_REVIEWER_INSTRUCTIONS.md`（审图口径）、`land_round3.py`（备份→校验→删除→同步 manifest，幂等）。
- 服务器资产：`/data/shangguanrz/xhs_review_extra/`（原）、`xhs_review_extra2/`（v11+v1rl）、`xhs_review_round2/`（522 张 A\|B 复核图 + index.json）、`xhs_review_final_20261222/`（deletion_plan/report）。
- 备份：`author/3.小野一舟/todelete/visual_review_20261222/two/{sft,rl}/`（45）；`raw-picures/pic-v4/todelete/visual_review_20261222/one/{sft,rl}/`（44）；`raw-picures/pic-v5/todelete/visual_review_20261222/{one,two}/{sft,rl}/`（124）；`raw-picures/pic-v11/todelete/visual_review_20261222/two/{sft,rl}/`（14，另 2 对在 `pic-v11/todelete/two/rl/`）；`raw-picures/pic-v1/todelete/visual_review_20261222/one/rl/`（23）。

## 与其他实验的关系

- 上游：`docs/xhs-pair-review-coverage-audit-20261221/README.md` 盘出的未审存量；`docs/xhs-pair-visual-review-20261221/HANDOFF.md` 的判定口径与两轮流程。
- 下游（**尚未同步**）：`xiaohongshu(single-rl)` 仍含本轮判坏的 114 对（picv4_rl 39 + picv5_rl 75）；`xiaohognshu(two-rl)` 仍含 35 对（author3_video_sft 16 + author3_video_rl 7 + picv5 2 + picv11 sft 5 + picv11 rl 5，其中 picv11 是 12-23 并行会话刚并入的）。两库的 pairs.jsonl / frames.jsonl / 几何索引尚未按本轮结果过滤——U 正被并行会话改写（pic-v8~v12 合并 + 几何），需等其收尾后再同步。
- 并行会话新增：`raw-picures/pic-v12`（12-23 已采集配对并并入 U 853 对）不在本轮范围，也未目检。
