# 6.去年的画 SFT/RL 配对全量目检（2026-11-29）

## 目的

按小野一舟 2026-11-24 同款方法（左 A（source）｜右 B（target）拼图逐对查看），对 `sg:/data/shangguanrz/xiaohongshu/author/6.去年的画` 的 `one/`、`two/` 两档 `pairs-final/{sft,rl}` 全部 619 对做全量视觉筛选。先 SFT 后 RL：SFT 通过的 note 其 RL 对自动放行；RL-only note 单独查看。

## 结果

| 阶段 | 范围 | 对数 | 淘汰 |
|---|---|---:|---:|
| 阶段1 | 全部 SFT 对（one 60 + two 24） | 84 | 0 |
| 阶段2 | RL-only 且 note 无 SFT 覆盖（one/photo 13 + two/photo 282） | 295 | 0 |
| 自动放行 | SFT 通过 note 的其余 RL 对 | 240 | — |
| 合计 | 全库 | 619 | **0** |

619 对全部通过，无一淘汰。该作者内容为单人出游写真 + 情侣合照（two/ 占 459 对，0 视频），two-man RL 对多为同一情侣跨场景配对，符合 RL"同一双人+姿态变化"口径。

## 里面有什么

- `README.md` —— 本文件
- `verdicts.jsonl` —— 逐 sheet 判定流水（32 行：7 张阶段1 sheet + 25 张阶段2 sheet）
- `sheets/` —— 阶段1 拼图 7 张（s_sft_001–007）
- `sheets_rl2/` —— 阶段2 拼图 25 张（s_rl2_001–025）
- 远端 `pair_visual_review_20261129/` 另有 pairs.json、moved_manifest.json（空）、review_stats.json、脚本

## 复现

脚本已通用化（从脚本位置自动推导作者目录），见 `../titi-pair-visual-review-20261129/scripts/` 与远端各作者 `pair_visual_review_20261129/scripts/`。

## 与其他实验的关系

- 上游：`xiaohongshu/author/6.去年的画/{one,two}/pairs-final/*`
- 方法来源：`docs/titi-pair-visual-review-20261129/`（本批三作者 5/6/7 与 4.是踢踢呀 用同一套脚本）
- 下游：无淘汰对，`todelete/` 为空；全库配对可直接进入训练集构建
