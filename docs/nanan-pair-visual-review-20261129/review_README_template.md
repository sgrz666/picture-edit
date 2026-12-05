# pair_visual_review_20261129 —— SFT/RL 全量目检产物

2026-11-29 按 `3.小野一舟/photo_visual_review_20261124` 同款方法（A|B 拼图逐对查看，先 SFT 后 RL），对本作者 `one/`、`two/` 的 `pairs-final/{sft,rl}` 全部配对做全量目检。脚本通用化后从本目录位置自动推导作者路径（见 scripts/）。

## 总览

- 全量配对见 `pairs.json`（键 tier|pair_id，含 note 级 src_key、sets、a/b 路径、门限指标）
- 阶段1（全部 SFT 对）与阶段2（RL-only 无 SFT 覆盖的 note）拼图在 `sheets/`、`sheets_rl2/`
- 逐 sheet 判定流水 `verdicts.jsonl`（坏对/复核以最后一条为准）
- `moved_manifest.json` + `review_stats.json` 为终稿汇总

## 本次结论

阶段1 + 阶段2 全部通过，**无一淘汰**（详见 review_stats.json）。判定口径与 4.是踢踢呀 同批一致：SFT 要求同人+同装+同机位；RL 只查身份可核与可用性。可疑对均已放大复核。

## 复现

```bash
python3 scripts/build_pairs_inventory.py
python3 scripts/make_sheets.py --phase sft --start 0 --count 576 --out-dir sheets
python3 scripts/make_sheets.py --phase rl2 --start 0 --count 416 --verdicts verdicts.jsonl --out-dir sheets_rl2
python3 scripts/finalize_review.py --dry-run
python3 scripts/finalize_review.py
```
