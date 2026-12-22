# 小红书配对 / 视觉审核 覆盖度盘点（2026-12-21）

## 目的

回答一个问题：小红书采集目录 `sg:/data/shangguanrz/xiaohongshu/` 里，哪些来源已经走完「配对 → 视觉审核」，哪些还没有。本轮据此挑出未审核存量并推进。

盘点方法：读服务器各批次 README / manifest、`logs/` 下的目检记录、`author/*/pair_visual_review_*/`、以及逐日工作日志（`.workbuddy-ai/memory/2026-11-22` ~ `2026-12-21`）；配对规模一律以 `pairs_manifest.json` 的 `total_pairs` 或 pair 目录实际计数为准，不采信 README 里的数字。

## 关键结论

**从未做过视觉审核的存量：15,542 对 / 约 1,985 个 note（视频按 note 计）。本轮已完成其中 pic-v8 / pic-v9 / pic-v10 三批（2,928 对）。**

| 来源 | 对数 | note/视频数 | 状态 |
|---|---:|---:|---|
| pic-v8 | 1,129 | 114 note | **本轮已审完**（good 1,089 / review 1 / bad 39） |
| pic-v9 | 1,480 | 141 note | **本轮已审完**（good 1,308 / review 50 / bad 122） |
| pic-v10 | 319 | 45 note | **本轮已审完**（good 294 / review 0 / bad 25） |
| author/3 小野一舟 two | 2,831 | 202 视频 | **未审**：资产已构建，待下一轮 |
| pic-v4 one | 1,819 | 266 note | **未审**：资产已构建，待下一轮 |
| pic-v5 one + two | 7,964 | 994 note | **未审**：资产已构建，待下一轮 |
| **剩余** | **12,614** | | |

本轮结果与逐对判定表见 `docs/xhs-pair-visual-review-20261221/README.md`；186 个机器判坏对已 copy 到各批次 `todelete/visual_review_20261221/`（原目录未删），51 个跨 note 身份存疑的对留给人工。
**2026-12-22 人工复核已完成**：237 对队列判删 230、保留 7（否决机器判断），删除按「备份 → MD5 校验 → 删原目录 → 复核 → 同步 manifest」执行完毕。
三批最终保留 **2,698 对**（pic-v8 1,090 / pic-v9 1,308 / pic-v10 300）。


已确认的关键事实：

- **pic-v8 的 1,129 对是 12-14 续跑后全量重挖的新产物**。12-13 目检过的是旧配对（49 SFT / 185 RL），旧目录备份在 `pairs/*_pre_resume_20261214_1758/`；新产物只做过抽检（`rl/preview_page_3.jpg`）。
- **author/3 小野一舟的 2,699 个视频对从未进过目检**。`author/3.小野一舟/photo_visual_review_20261124/pairs.json` 只有 154 行，全部是照片对（`pair_id` 无一以 `vpair_` 开头），而 `two/pairs-final` 有 1,344 SFT + 1,487 RL 个 pair 目录——这轮"目检"实际是随机抽样（对应 `docs/xiaoye-two-sft-random10-20261124/`），不是全量。
- **pic-v4 / pic-v5 的 `review/` 目录是分类阶段的"其他/无法归类图片"目录，不是目检记录**；两个 README 里也没有任何目检条目。而 `pic-v4/5` 的照片对已经进了 `xiaohongshu(single-rl)` 训练集。
- **pic-v7**（248 SFT / 1,276 RL）：用户此前明确"不处理"。
- **pic-v6**（484 / 2,033）：12-06 已全量目检 126 张拼图；当时标出的 334 条经原图复核**全部推翻**（124px 缩略图把第二个人吞掉造成系统性误判），结论是这批干净、无需删。
- **pic-v11**：采集与配对链路 `deploy/auto_pair_v11.sh` + `supervise_crawl.py` 在 12-21 仍在跑（`raw-picures/pic-v11/` 持续写入），产物未定，现在审核会白做。

**已审完的来源（不重复做）：**

| 来源 | 规模 | 目检时间 | 证据 |
|---|---:|---|---|
| author/1 柠檬阿姨 | 969 | 12-13 | `logs/unreviewed_review/README.md` |
| author/2 呆呆比耶 | 5,072 | 11-23 | `author/2.呆呆比耶/pair_visual_review_20261123/` |
| author/3 小野一舟（照片部分） | 154 | 11-24 | `author/3.小野一舟/photo_visual_review_20261124/` |
| author/4 是踢踢呀 | 4,002 | 11-29 | `docs/titi-pair-visual-review-20261129/` |
| author/5 左点儿儿 | 4,563 | 11-29 | `docs/zuodianer-pair-visual-review-20261129/` |
| author/6 去年的画 | 641 | 11-29 | `docs/quniandehua-pair-visual-review-20261129/` |
| author/7 南桉- | 1,397 | 11-29 | `docs/nanan-pair-visual-review-20261129/` |
| author/8 KIHONG_ | 4,739 | 12-05/06 | `logs/pair_review_video_manifest.json`（72 坏对，备份后删原目录） |
| oneman | 3,037 | 11-22 + 12-13 | `oneman/README.md`、`logs/unreviewed_review/` |
| two-man-data | 430 | 12-13 | 同上（= a1 two/sft 逐字节副本） |
| raw-vedio/vedios-v1 | 37 | 11-23 | `pairs-final/visual_filter_20261123.json`（52 条）、`visual_filter_round2_20261123.json`（88 条） |
| raw-vedio/vedios-v2 | 50 | 12-05/06 | `logs/pair_review_video_manifest.json` |
| pic-v1 / v2 / v3 | 283 / 1,229 / 1,376 | 12-13 | `logs/unreviewed_review/README.md`（21 坏对，已删原目录） |

**审计出的三条口径教训（直接决定本轮审核怎么做）：**

1. 坏对高度集中于少数 note——12-13 那轮 5,834 对只出 21 个坏对，全部来自 3 个 note。所以审核单位取 note 而不是 pair：1,985 个 note ≈ 2,006 张拼图即可覆盖 15,542 对。
2. 缩略图尺寸必须够——12-06 pic-v6 的 334 条误判全部来自 124px 拼图把第二个人吞掉。本轮 note 拼图用 260px 高、跨 note 对拼图用 300px 高，并且**所有判坏项都用原始大图二次复核**。
3. 背景路人算不算第三人、拍立得翻拍算不算印刷人像，必须一次定死，否则同一帧在两个审核员手里会得出相反结论。本轮把这两条写进统一口径并按原图裁定（见 `docs/xhs-pair-visual-review-20261221/README.md`）。

## 里面有什么

- `docs/xhs-pair-review-coverage-audit-20261221/` —— 本盘点（本文件）。
- `docs/xhs-pair-visual-review-20261221/` —— pic-v8/v9/v10 的目检判定表、todelete 清单与报告。
- 服务器 `/data/shangguanrz/xhs_review_v8_v10/` —— 第一批目检资产：每批次 `inventory.json`（逐对 sid / note / 帧号 / SHA256 / prescreen）、`note_sheets/`（每 note 一张）、`pair_sheets/`（跨 note 对）。
- 服务器 `/data/shangguanrz/xhs_review_extra/` —— 第二批目检资产（a3vid / v4 / v5）：12,614 对 / 1,770 张 note 拼图 + 1 张 pair 拼图，**已构建待审**。其中 v4/rl 有 3 张分片前旧版图保留在盘上但已从任务包剔除（有效 1,767 张 note）；v5 的 inventory/index 于 2026-12-22 修复合并（见 `docs/xhs-pair-visual-review-20261221/HANDOFF.md` 第 5.1 节）。
- 服务器 `/data/shangguanrz/xiaohongshu/logs/unreviewed_review/` —— 12-13 那轮的资产与 21 条删除清单，本盘点据此确认其覆盖范围。

## 与其他实验的关系

- 上游：`sg:/data/shangguanrz/xiaohongshu/` 下的采集批次（`raw-picures/pic-v*`、`raw-vedio/vedios-v*`、`author/*`、`oneman`、`two-man-data`）。
- 同款流程的历史产出：`docs/nanan-pair-visual-review-20261129/`、`docs/zuodianer-pair-visual-review-20261129/`、`docs/quniandehua-pair-visual-review-20261129/`、`docs/titi-pair-visual-review-20261129/`。
- 下游：判坏的 pair 进入各批次 `todelete/visual_review_20261221/` 待复核目录，清洗后其余 pair 才可进 `xiaohognshu(two-rl)` 双人 SFT/RL 与 `xiaohongshu(single-rl)` 单人训练集。
