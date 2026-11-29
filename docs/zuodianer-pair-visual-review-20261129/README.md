# 5.左点儿儿 SFT/RL 配对全量目检（2026-11-29）

## 目的

按小野一舟 2026-11-24 同款方法（左 A（source）｜右 B（target）拼图逐对查看），对 `sg:/data/shangguanrz/xiaohongshu/author/5.左点儿儿` 的 `one/`、`two/` 两档 `pairs-final/{sft,rl}` 全部 4,526 对做全量视觉筛选。先 SFT 后 RL：SFT 通过的 note 其 RL 对自动放行；RL-only note 单独查看。

## 结果

| 阶段 | 范围 | 对数 | 淘汰 |
|---|---|---:|---:|
| 阶段1 | 全部 SFT 对（one 1,115 + two 182） | 1,297 | 0 |
| 阶段2 | RL-only 且 note 无 SFT 覆盖 | 450 | 0 |
| 自动放行 | SFT 通过 note 的其余 RL 对 | 2,779 | — |
| 合计 | 全库 | 4,526 | **0** |

4,526 对全部通过，无一淘汰，也无可疑对需要放大复核（作者 4.是踢踢呀 同批 18/4938 淘汰作对照）。该作者以旅拍写真为主，SFT 门限（同人+同装+同机位）通过后视觉上几乎无瑕疵。

## 里面有什么

- `README.md` —— 本文件
- `verdicts.jsonl` —— 逐 sheet 判定流水（147 行：109 张阶段1 sheet + 38 张阶段2 sheet，每张 12 对）
- `sheets/` —— 阶段1 拼图 109 张（s_sft_001–109）
- `sheets_rl2/` —— 阶段2 拼图 38 张（s_rl2_001–038）
- 远端 `pair_visual_review_20261129/` 另有 pairs.json、moved_manifest.json（空）、review_stats.json、脚本

## 复现

脚本已通用化（从脚本位置自动推导作者目录），见 `../titi-pair-visual-review-20261129/scripts/` 与远端各作者 `pair_visual_review_20261129/scripts/`。

## 与其他实验的关系

- 上游：`xiaohongshu/author/5.左点儿儿/{one,two}/pairs-final/*`
- 方法来源：`docs/titi-pair-visual-review-20261129/`（本批三作者 5/6/7 与 4.是踢踢呀 用同一套脚本）
- 下游：无淘汰对，`todelete/` 为空；全库配对可直接进入训练集构建
