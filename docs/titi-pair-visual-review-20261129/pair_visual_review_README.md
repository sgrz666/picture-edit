# pair_visual_review_20261129 —— 4.是踢踢呀 SFT/RL 全量目检产物

2026-11-29 按 `3.小野一舟/photo_visual_review_20261124` 同款方法，对 `one/`、`two/` 两档 `pairs-final/{sft,rl}` 全部 4,938 对做 A|B 拼图目检。**先 SFT 后 RL**：SFT 通过的 note 其 RL 对自动放行；RL-only note 与 SFT 被淘汰 note 的 RL 对单独查看。

## 总览

| 阶段 | 对数 | 淘汰 |
|---|---:|---:|
| 阶段1：全部 SFT 对 | 1,460 | 9 |
| 阶段2：RL-only（无 SFT 覆盖 / SFT 被淘汰 note） | 416 | 9 |
| 自动放行（SFT 通过 note 的 RL 对） | 3,062 | 0 |
| 合计 | 4,938 | **18** |

淘汰率 0.36%。18 个坏对已 **copy**（未删除）至 `../todelete/<tier>/<set>/<pair_id>/`，明细与原因见 `moved_manifest.json`，待用户复核。

## 里面有什么

| 文件/目录 | 说明 |
|---|---|
| `pairs.json` | 全量清单（4,938 条）：键 tier\|pair_id，含 src_key（note 级对应键）、sets、a/b 绝对路径、bg_sim/face_sim/l1_bg 等指标 |
| `verdicts.jsonl` | 逐 sheet 判定流水（196 行，坏对/复核以最后一条为准） |
| `sheets/` | 阶段1 拼图 122 张（s_sft_001–122，每张 12 对）+ 8 张 zoom 高清复核 |
| `sheets_rl2/` | 阶段2 拼图 35 张（s_rl2_001–035）+ 7 张 zoom + `compare_duo_identity.png`（跨 note 同对判定依据） |
| `moved_manifest.json` | 18 个坏对明细：tier/pair_id/sets/note/原因/门限指标 |
| `review_stats.json` | 汇总统计 |
| `scripts/build_pairs_inventory.py` | 生成 pairs.json（读 8 份 pairs_manifest_\*.json） |
| `scripts/make_sheets.py` | 拼图脚本（12 对/张；`--phase sft/rl/rl2`、`--zoom tier\|pair_id`、`--verdicts`） |
| `scripts/finalize_review.py` | 汇总判定 + copy 至 todelete + 写 manifest（`--dry-run` 先列清单） |

## 判定口径

- **SFT**：同一人 + 同套服饰 + 同机位背景；口罩/面膜遮脸、卡通贴纸遮挡、手机翻拍帧、拼图梗图、换装一律淘汰。
- **RL**：同一双人 + 姿态可辨；身份不可核（遮脸）、主体被遮挡/翻拍帧、拼图、AI 写真广告图淘汰；背景与服饰差异按 RL 口径放行。
- **two-man 跨 note 配对**：经文件哈希 + 四图对比确认 note 64a92b7f / 64b55eb4 / 64c3e038 / 65202bcc 为同一对女生的同次旅拍多套服装，跨 note 配对合法。
- 可疑对一律 zoom 高清复核后再定，缩略图误判 4 例均已修正。

## 复现

```bash
# 1) 清单
python3 scripts/build_pairs_inventory.py
# 2) 拼图（阶段1）
python3 scripts/make_sheets.py --phase sft --start 0 --count 576 --out-dir sheets
# 3) 拼图（阶段2，联动判定文件）
python3 scripts/make_sheets.py --phase rl2 --start 0 --count 416 --verdicts verdicts.jsonl --out-dir sheets_rl2
# 4) 汇总 + copy（先 dry-run）
python3 scripts/finalize_review.py --dry-run
python3 scripts/finalize_review.py
```

判定明细见本地仓库 `docs/titi-pair-visual-review-20261129/README.md`。
