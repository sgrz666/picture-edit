# 7.南桉- SFT/RL 配对全量目检（2026-11-29）

## 目的

按小野一舟 2026-11-24 同款方法（左 A（source）｜右 B（target）拼图逐对查看），对 `sg:/data/shangguanrz/xiaohongshu/author/7.南桉-` 的 `one/`、`two/` 两档 `pairs-final/{sft,rl}` 全部 1,358 对做全量视觉筛选。先 SFT 后 RL：SFT 通过的 note 其 RL 对自动放行；RL-only note 单独查看。

## 结果

| 阶段 | 范围 | 对数 | 淘汰 |
|---|---|---:|---:|
| 阶段1 | 全部 SFT 对（one 381 + two 31） | 412 | 0 |
| 阶段2 | RL-only 且 note 无 SFT 覆盖（one/photo 168 + one/video 8 + two/photo 4） | 180 | 0 |
| 自动放行 | SFT 通过 note 的其余 RL 对 | 766 | — |
| 合计 | 全库 | 1,358 | **0** |

1,358 对全部通过，无一淘汰。该作者是 CCD 相机取景器风格博主：大量 pair 的 A/B 即 Nikon 取景器截图（含相机 UI 边框），属源素材固有格式，A/B 同人同景，不影响训练；另有少量男装 cos 对与 two-man 闺蜜对，均满足同人门。

## 里面有什么

- `README.md` —— 本文件
- `verdicts.jsonl` —— 逐 sheet 判定流水（50 行：35 张阶段1 sheet + 15 张阶段2 sheet）
- `sheets/` —— 阶段1 拼图 35 张（s_sft_001–035）
- `sheets_rl2/` —— 阶段2 拼图 15 张（s_rl2_001–015）
- 远端 `pair_visual_review_20261129/` 另有 pairs.json、moved_manifest.json（空）、review_stats.json、脚本

## 复现

脚本已通用化（从脚本位置自动推导作者目录），见 `../titi-pair-visual-review-20261129/scripts/` 与远端各作者 `pair_visual_review_20261129/scripts/`。

## 与其他实验的关系

- 上游：`xiaohongshu/author/7.南桉-/{one,two}/pairs-final/*`
- 方法来源：`docs/titi-pair-visual-review-20261129/`（本批三作者 5/6/7 与 4.是踢踢呀 用同一套脚本）
- 下游：无淘汰对，`todelete/` 为空；全库配对可直接进入训练集构建
