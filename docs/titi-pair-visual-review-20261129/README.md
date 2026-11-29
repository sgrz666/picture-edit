# 4.是踢踢呀 SFT/RL 配对全量目检（2026-11-29）

## 目的

按小野一舟 2026-11-24 目检同款方法（左 A（source）｜右 B（target）拼图逐对查看），对 `sg:/data/shangguanrz/xiaohongshu/author/4.是踢踢呀` 的 `one/`、`two/` 两档 `pairs-final/{sft,rl}` 全部 4,938 对做全量视觉筛选。执行口径：先看 SFT（1,460 对），SFT 通过的 note 其 RL 对自动放行；RL-only note（390 对）与 SFT 被淘汰 note 的 RL 对（26 对）进入阶段二单独查看，共 416 对。

## 结果

| 阶段 | 范围 | 对数 | 淘汰 |
|---|---|---:|---:|
| 阶段1 | 全部 SFT 对（one 1,267 + two 193） | 1,460 | 9 |
| 阶段2 | RL-only 且 note 无 SFT 覆盖 / SFT 被淘汰 note 的 RL 对 | 416 | 9 |
| 自动放行 | SFT 通过 note 的其余 RL 对 | 3,062 | — |
| 合计 | 全库 4,938 对 | 4,938 | **18** |

淘汰明细（全部已 copy 至 `todelete/<tier>/<set>/<pair_id>/`，原目录未动，待用户复核）：

| # | tier | pair_id | 阶段 | 原因 |
|---|---|---|---|---|
| 1 | one | pair_677_64a26e9a | sft | 同地换装（A 桃色印花T恤 vs B 蕾丝吊带+紫开衫） |
| 2 | one | vpair_021_68cfbfc6 | sft | A/B 均黑口罩遮脸 |
| 3 | one | vpair_209_693e3ae9 | sft | A/B 均口罩遮脸 |
| 4 | one | vpair_240_68a0501f | sft | 卡通贴纸大面积遮挡主体 |
| 5 | one | vpair_244_6808aa1c | sft | 涂抹面膜盖脸，身份不可核 |
| 6 | one | vpair_278_6ab4dd2e | sft | A/B 均黑口罩遮脸 |
| 7 | one | vpair_288_680cb0c6 | sft | 整帧手持手机翻拍，主体仅在屏幕内 |
| 8 | two | pair_145_64834175 | sft | 拼图梗图（上半为无关人物表情包） |
| 9 | two | vpair_010_68e0e93b | sft | A/B 男女双方服装均不同 |
| 10 | one | vpair_012_68cfbfc6 | rl | A/B 均黑口罩遮脸 |
| 11 | one | vpair_153_693e3ae9 | rl | A/B 均黑口罩+眼镜遮脸 |
| 12 | one | vpair_188_6808aa1c | rl | 涂抹面膜盖脸，身份不可核 |
| 13 | one | vpair_230_6ab4dd2e | rl | A/B 均黑口罩遮脸 |
| 14 | one | vpair_370_68a0501f | rl | 卡通贴纸大面积遮挡主体 |
| 15 | one | vpair_385_680cb0c6 | rl | 整帧手持手机翻拍 |
| 16 | two | pair_208_64834175 | rl | 拼图梗图（同 note 8 的 RL 对） |
| 17 | two | pair_452_647c5ae8 | rl | 单人四宫格拼图且归 two-man 分类不符 |
| 18 | two | pair_478_689dbb26 | rl | "超真人AI写真"广告图：仅一真人 + AI 卡通立牌 |

淘汰原因分布：口罩/面膜遮脸 8（身份不可核）、拼图/翻拍/贴纸遮挡 7、服饰不符 2、分类错误 1。两类合计占比 18/4938 ≈ 0.36%，整体配对质量很好。

## 里面有什么

- `README.md` —— 本文件
- `scripts/build_pairs_inventory.py` —— 读 8 份 `pairs_manifest_{photo,video}.json` 生成全量清单 `pairs.json`（键 = tier|pair_id，含 src_key=note 级对应键、sets、a/b 绝对路径、门限指标）
- `scripts/make_sheets.py` —— 目检拼图：12 对/张（3×4，IMG_H=300），支持 `--phase sft|rl|rl2`、`--zoom tier|pair_id` 单对高清复核；阶段2 用 `--verdicts` 联动判定文件
- `scripts/finalize_review.py` —— 汇总判定：坏对 copy 至 todelete、写 `moved_manifest.json`、`review_stats.json`（`--dry-run` 先列清单）
- `verdicts.jsonl` —— 逐 sheet 判定流水（196 行；坏对/放大复核以最后一条为准）
- `sheets/`（本地与远端 review 目录各一份）—— 阶段1 共 122 张 `s_sft_NNN.png` + 8 张 zoom
- `sheets_rl2/` —— 阶段2 共 35 张 `s_rl2_NNN.png` + 7 张 zoom + `compare_duo_identity.png`
- 远端 `pair_visual_review_20261129/` 下另有 `pairs.json`、`moved_manifest.json`、`review_stats.json`

## 关键结论

1. **口径修正**：sft/rl 两侧 pair_id 独立编号（同名 64 对内容也不同），"对应"只能按 **note 级 src_key**（tier|kind|note）成立，不能按 pair_id。
2. **跨 note 的 two-man RL 对是合法的**：note `64a92b7f`（针织披肩）、`64b55eb4`（条纹吊带）、`64c3e038`（白裙）、`65202bcc`（日落）经文件哈希 + 四图对比确认为同一对女生的同次旅拍多套服装，跨 note 配对满足 RL"同一双人+姿态变化"口径，全部放行。
3. **坏对高度集中**：18 个坏对里 13 个集中在 6 个 note（68cfbfc6、693e3ae9、6808aa1c、68a0501f、680cb0c6、6ab4dd2e、64834175），后续同一作者挖矿时可直接按 note 黑名单预过滤。
4. **图片质量总体优秀**：4,938 对中仅 0.36% 淘汰，且无"非同一人"类硬伤（两处疑似均经放大/哈希复核排除）。

## 与其他实验的关系

- 上游：`xiaohongshu/author/4.是踢踢呀/{one,two}/pairs-final/*`（挖矿产物，manifest 见各档 `pairs_manifest_*.json`）
- 方法来源：`docs/xiaoye-two-sft-random10-20261124/`、`3.小野一舟/photo_visual_review_20261124/`（同款拼图目检 + moved_manifest 待复核）
- 下游：`todelete/` 内 18 个目录待用户复核后，由用户决定删除或保留；复核通过删除后，剩余 pair 可直接进入 SFT/RL 训练集构建
