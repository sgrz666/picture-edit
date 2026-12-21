# 小红书采集、审图、几何拟合与入库操作说明

Agent 接手时先确定批次、照片或视频、人数、用途和上次完成的步骤。已有候选就从清单对账开始。只要求审图时，交付判定表后停止。采集、跑卡、改正式库分别按本次授权执行。先读 [项目约束](../AGENTS.md)、[配对和 RL 规范](PAIR_DATA_AND_RL_SPEC.md) 与 [SDPose 规范](SDPOSE_POSE_EVAL_SPEC.md)。

## 1. 在 sg 定位批次

本页根据 2026-12-21 的服务器文件整理。先执行 `ssh sg`，以下命令在同一个 Bash 会话运行。X 是采集目录，R 是代码仓，D 是数据盘。括号和拼写保留原样。

```bash
D=/data/shangguanrz
X="$D/xiaohongshu"
R=/home/shangguanrz/project/pic-edit
G="$D/pic-edit-experiments/姿态估计"
P="$G/four-skeleton-compair/.venv/bin/python"
S="$D/datasets/xiaohongshu(single-rl)"
T="$D/datasets/xiaohongshu(two)"
U="$D/datasets/xiaohognshu(two-rl)"
cd "$X" || exit 1
ls raw-picures raw-vedio author deploy scripts
df -h "$D"
wc -l "$S"/{frames/frames,pairs/pairs}.jsonl "$U"/{frames/frames,pairs/pairs,pairs/pairs_index_geometry}.jsonl
```

| 交付用途 | 实际读法 | 当日核对结果 |
|---|---|---|
| 单人 SFT | 从 S 的 pairs/pairs.jsonl 重筛，见第 5 节 | 未见独立的 xiaohongshu(single) 根目录 |
| 单人 RL | S 的 pairs/pairs.jsonl 包括 SFT，按帧关联几何 | 10,882 对，7,238 帧。geometry/summary.json 报告处理 7,200 帧 |
| 双人 SFT | T 的 pairs/pairs/pairs_manifest.json 及经核实的视频记录 | 照片表 total_pairs 为 1,640。README 另计视频 1,385，对应清单未核实，不能直接报 3,025 对可用 |
| 双人 RL | U 的 pairs/pairs.jsonl 是并集，pairs/pairs_index_geometry.jsonl 是几何索引 | 7,761 帧，9,973 对中有 9,237 对进入几何索引，余 736 对待核 |

上述数字用于定位版本。交接时重算行数、唯一键和文件覆盖率。先查 `$X/logs`、批次 README、进程和已有 manifest，避免重复开跑。新产物放数据盘独立中文批次目录，保留原件。禁止删除或移动图片、视频。不要把含凭据的 URL、浏览器状态、runtime.env、原图或权重提交到 Git。

## 2. 从公开笔记建立下载清单

优先选同一人或同一组人连续换动作的组图、固定机位视频。标题只用于初筛。排除纯文字、教程拼图、广告模板、录屏和明显无关内容。只处理获准使用的公开素材，登录由本人完成。专用浏览器断连、出现验证或限流就暂停并记下进度。

以下为获准采集后的两条替代路线。先建新目录，失败立即停。首次只验两条。

```bash
tag="人像采集-$(date +%Y%m%d-%H%M%S)"
B="$X/$tag"
umask 077
mkdir "$B" || exit 1
bash deploy/run_crawl.sh --query "双人写真" --limit 5 --notes 2 --only image \
  --tag "$tag" --out "$B/照片" --video-out "$B/视频"
```

- 关键词扩量参考 `raw-picures/pic-v10/README.md`。用情侣街拍、闺蜜拍照姿势等词分轮搜索。把各轮搜索结果 JSON 交给 `python3 scripts/pick_search_targets.py 搜索1.json 搜索2.json --out "$B/pool.json" --roots raw-picures raw-vedio author downloads oneman two-man-data "$B/照片"`，仅传存在的根目录，另用 `--exclude-json` 排除已排队清单。按完整 note_id 去重。
- 指定作者时，在已绑定专用浏览器的环境执行 `python3 scripts/collect_author.py --url "$PROFILE_URL" --out "$B/pool.json"`。PROFILE_URL 由受保护的本地环境提供。保留作者、笔记 ID、类型和来源轮次，报告中去掉访问参数。

对 pool 先用下列命令抽查。视频改用 `--only video`，混采用 `all`。核实清单范围后，整批另用新 tag 且改成 `--notes 0`。长任务的启动、状态和停止见 `deploy/README.md`，不要直接套用旧作者参数。

```bash
bash deploy/run_crawl.sh --search-json "$B/pool.json" --notes 2 --only image \
  --tag "${tag}_sample" --out "$B/照片" --video-out "$B/视频" --gap 25
```

按 note_id 对照计划、已存在、成功、失败和空结果。逐文件检查非零、图片可解码、视频能读帧，检查组图是否缺页。目录非空只能说明已有文件。失败项单列，复跑前查漏。pic-v10 的 107 条下载记录最终产生 58 个 SFT 候选和 261 个 RL 候选，两档有重叠，不能相加当作入库量。

## 3. 分人数，再生成候选

先看 `deploy/auto_pair_v10.sh` 的元数据转换，给每条补全 note_id，保存为本批 pool_meta.json。作者清单已有该字段时可直接用。照片按图分流，同一笔记可同时进入两边。先只写分类报告，确认人数和错例后用新的报告名加 `--apply` 复制入选文件。

```bash
C=/home/shangguanrz/.venvs/qwen-pe-i2i/bin/python
"$C" scripts/classify_author_people.py --src "$B/照片" --meta-json "$B/pool_meta.json" \
  --one-out "$B/单人/照片" --two-out "$B/双人/照片" --report "$B/照片预检.json"
```

视频用 `classify_author_videos.py`，同样指定 src、两路输出和 report，输入指向实际视频所在层。默认均匀抽 16 帧投票。平票、群像、人物进出画面转复核。照片先查截图、水印、重复和模糊，近重复组优先保留高清原图的引用。

**旧脚本只作流程参考。** 旧照片挖掘器使用 KeypointRCNN。新任务先沿调用链检查照片和视频 worker，按 [SDPose 规范](SDPOSE_POSE_EVAL_SPEC.md) 接入 `src/evaluation/sdpose.py` 的 load_scoring_runtime、score_people 和 coco17，记录模型 SHA、槽位、阈值与画布。关节须有限、在画布内且置信度 ≥ 0.30。换后端重建缓存并抽样校准姿态距离。未适配的入口停在分类结果，不可直接跑旧整链。旧导出器可能递归清空 out-dir，双人视频默认目录还包含 raw。逐个检查写入和清理逻辑，禁用清理分支，显式传全新且不存在的输出路径。

| 输入 | X/scripts 下的历史入口与参数 | 怎样组对 |
|---|---|---|
| 单人照片 | pair_mine.py 的 --all、--dl-dirs、--cache-dir、--out、--calibration，再由 export_clean_pairs.py 读 --pairs-json、--desc-dir、--src-dirs | 笔记内两两比较，锁定同一人，查换装、景别和姿态差 |
| 双人照片 | two_man_pair_mine.py 的 --pics-dir、--cache、--out-dir | 两种身份排列择优，保存对应关系。跨笔记两侧都记来源，查最差一人的相似度 |
| 单人视频 | video_pair_mine.py 的 --video-dir、--cache-dir、--out-dir | 同视频抽帧，保留帧号，排除切镜换人和相邻静帧 |
| 双人视频 | two_man_video_pair_mine.py 的 --src-dir、--cache-dir、--out-dir | 两人都要连续可追踪，遮挡后重核身份，记录交换顺序 |

按人数、媒体分别写 pairs/sft 和 pairs/rl，各自保留 pairs_manifest.json、A/B 原图引用、实际参数、分数和拒绝原因。A 是身份与背景来源，B 是目标姿态。两档都要求动作明显变化，单纯相机移动不算。双人身份下限 face_sim ≥ 0.38，脸未核实时锁严格背景并复核身份。

- 双人 SFT 要同机位同背景，bg_sim ≥ 0.83、Lab L1 ≤ 26、person_col ≥ 0.52。pic-v10 还要求 face_min ≥ 0.50、face_mean ≥ 0.55。
- 双人 RL 可按规范示例用 bg_sim ≥ 0.55、L1 ≤ 45。pic-v10 历史值为 0.50 和 55，另有 face_min ≥ 0.38、face_mean ≥ 0.42。重现旧批与新批分别签名。
- pic-v10 两档的历史姿态门为 pose_mean 在 0.16 至 1.60 之间、pose_max ≥ 0.22、mask_pose ≥ 0.16。单人不要套用双人均值。单人 SFT 复筛见第 5 节，单人 RL 按本批明确记录的宽门执行，不能把所有 SFT 拒绝项自动降档。

## 4. 让视觉 Agent 逐对审核

先冻结候选清单。按批次、人数、档位、pair_id 生成唯一 sid，附 A/B 路径、SHA256 和页码。X/scripts/build_review_assets.py 的 GROUPS 写死了三组旧视频，先在批次副本中改映射并核对 manifest 格式。照片可直接从两档清单生成同结构 inventory.json 和左右缩略图。用 `make_review_sheets.py --assets 本批资产目录 --start 0 --count 24 --prefix 第一页` 试排，查页内编号和原图是否一致。按页分配，保证整批覆盖。只给有权查看素材的 Agent 提供本地图片。

> 请逐页实际看图，左 A 右 B。每个 sid 输出一行 JSON。先核人数、真人、两侧身份和衣着，再看肢体、姿态差、裁切、遮挡、清晰度、字幕、拼接和 UI。双人分别跟踪两人，注意镜像、印刷人像和背景路人。SFT 核机位和背景，RL 允许换背景。缩略图看不清时打开两张原图，仍不确定写 review。读图失败不得判通过。写出看见的证据，不修改素材。

建议新批用以下格式，历史字段可对照仓库 `_xhs_pair_review/ai_review_verdicts.jsonl`。新状态先映射到消费脚本支持的枚举。

```json
{"sid":"批次01_two_sft_017","tier":"批次01_two","set":"sft","pair_id":"017","verdict":"bad","reason":"右侧第二人是海报，只有一名真人"}
```

按 sid 回连。缺行、重复、冲突、未知 sid 或哈希变化都要复核。good 才入白名单，bad 留拒绝记录，review 交第二次原图复核。错人、假人、近重复等跨档拦截，只有背景不合格时单独复查 RL。保存页码、判定版本与复核意见。核对候选数等于通过、拒绝、待定之和。不要运行 delete 系列脚本。

## 5. 从白名单建帧表，拟合几何

先在数据盘新目录模拟合并。按 RGB 文件 SHA256 对已有帧和本批去重，保留原 note_id、视频帧号、路径和别名。用两帧哈希识别重复对，另存 A→B 方向，反向对不能跨训练和留出集。帧 ID 冲突但内容不同时另分配 ID。写 frames/frames.jsonl 与 pairs/pairs.jsonl，沿用 xhs_rl_v1 的 pair_id、source_tag、note_id、source_frame_id、target_frame_id、source_rgb_path、target_rgb_path、screen。保留两档来源和审图记录。双人跨笔记按各自帧表取路径。

先对唯一帧生成条件骨架。下例 W 指向已建好 frames/images 的本批暂存根。先 dry-run 核对枚举数量，再去掉该参数试跑少量帧并检查叠图，最后跑全量。

```bash
W="$B/单人暂存"
"$P" "$R/scripts/data/generate_sdpose_skeletons.py" --images-root "$W/frames/images" \
  --out-root "$W/geometry/skeleton" --device cuda:0 --dry-run
```

**单人**参考 `$G/sdpose_xiaohongshu_full_20261124/run_single_geo.sh`。按其 manifest_missing.json 的结构列出缺失帧，逐条校验原图尺寸与路径。在批次副本中重绑 WORK、common.ROOT、清单和输出。用 deepgen 跑 01_smplestx.py 得初值，SDPose 环境跑 02_sdpose.py 将关键点匹配到人框，deepgen 跑 03_refine.py 优化 SMPL-X。拟合内部的 133 点与交付的 134 槽分开。最后运行仓内渲染器。

```bash
"$HOME/miniconda3/envs/deepgen/bin/python" "$R/scripts/data/render_xiaohongshu_sdpose_geometry.py" \
  --manifest "$W/manifest_missing.json" --refined-dir "$W/outputs/refined" \
  --out-geometry "$W/geometry" --method sdpose_opt --limit 2
```

检查 mesh 投影、毫米深度、法线和 records，确认与原图同尺寸后解除 limit。单人 SFT 可按 [10k 准备入口](../scripts/data/prepare_v911_single_xhs_10k.py) 复筛 screen 的 bg_sim ≥ 0.83、l1_bg ≤ 26、person_col_sim ≥ 0.52、face_sim ≥ 0.38。该入口还要两端 pt 和关键点、A 深度、B 骨架图。缺指标或缺文件单列。代码用 `or 999.0` 处理 l1_bg，精确复现时注意零值也会被排除。

**双人**参考 [作者 4–8 的脚本说明](../scripts/data/README.md) 和 `$G/xiaohongshu_two_pose_opt_20261123/scripts`。旧脚本绑定特定作者、GPU、数据集和修复动作，只在改好路径的副本中分阶段执行。

1. 仿 build_author4_to_8_geo_index.py 从暂存帧表生成本批 index，检查 original_hw、RGB 和 frame_id。按 run_author4_to_8_geometry.sh 分别配置解释器与空闲卡。
2. 依次用 01_batch_step1_multihmr.py 提取框与手，02_batch_step2_prompthmr.py 用 PromptHMR 和 SAM2 拟合身体，03_batch_step3_4_ours.py 合并身体与手。检查每帧有两人，NPZ 可读，框、旋转、形状和位移有限。
3. 04_batch_sdpose.py 提取优化观测，05_batch_sdpose_opt.py 做 SDPose 引导的双人拟合。逐分片核对缺帧。抽看交叉手臂、遮挡、左右换位和接触处的投影及前后关系。
4. 按 finalize_two_rl_geometry.py 的 frame_assets 渲染并关联 sdpose_opt_pen、combined/p0/p1 的 part 与 depth、owner、法线和骨架。核对 p0/p1 身份映射。历史 U 的几何索引实际引用 T/frames/geometry，不能按 U 的相对路径猜。双端完整才写入几何索引。

## 6. 合并和交接

- 单人把审核通过的 SFT 与 RL 去重并入 S 的新版本，另导出严格 SFT 视图。build_xiaohongshu_single_dataset.py 只适配旧照片目录，先核对输入，不能用默认值更新 S。
- 双人严格对按 T 的清单格式分别记录照片和视频。两档去重后并入 U 的新版本。参考 merge_pic_v6_into_two_rl.py 和 merge_authors_4_to_8_into_two_rl.py 的帧映射与备份逻辑。前者支持 --dry-run，但写死 pic-v6。先改为本批白名单与暂存路径，检查所有读写目标。同步更新帧表、配对表、几何索引、summary 和 README。逐项核对历史 manifest 是否仍被消费，避免多个清单计数漂移。
- 发布前按作者、笔记或视频分组排查 train/validation/test 泄漏，检查跨档重复与同帧 SHA。抽读四路样本，检查路径、尺寸、解码、人物顺序和条件缓存。新 Qwen 任务按原像素补到 32 的倍数，损失排除补边。双人手部提示按 [Q4_K_M 规范](V7_AND_PROMPT_GEN_SPEC.md) 关思考并做几何校验。RL 背景奖励只用 A，新采样和验证均为 40 步。
- 先交 dry-run 差异和带时间戳的清单快照。正式写入须在授权范围内，保留旧版本，写完重新读取并对账。没有通用的一键四库更新命令。只交说明或审计时停在报告。

交接报告逐路列出批次路径、代码与模型 SHA、实际门限、下载成功与失败数、候选数、审图三类数、重复数、净新增、缺几何帧、双端完整对数、可训练对数及留出排除数。附清单 SHA、失败 ID、下一步续跑入口和未验证项。
