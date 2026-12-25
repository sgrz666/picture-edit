# 小红书 V12 第二轮双人照片补配

V12 第二轮下载了 197 篇新笔记，其中 168 篇分出了 906 张双人图。原来的配对脚本发现同名缓存就直接读取。第二轮人数分类完成后，配对仍用了第一轮 908 张有效图的特征，新增图片没有进入当时的候选清单。

这次在 sg 重新枚举两轮共 2,136 张双人照片，全量去重和比较。新增候选至少有一张来自第二轮，可以跨笔记、跨轮配对。原图、旧配对目录、历史审核记录和正式库均只读。按本次要求，自动筛选后停止，候选标记为 `visual_review=not_run` 和 `training_approved=false`。没有使用 Qwen3-VL，结果不包含目检结论。采集授权和训练资格仍需另行核对。

## 在 sg 查看结果

```bash
cd /data/shangguanrz/pic-edit-experiments/4.two-man/小红书V12双人补采配对与缓存校验-20261225
tail -1 output/v12c/status.jsonl
cat output/v12c/auto/summary.json
tail -4 logs/verify-v12c.log
```

成功时状态末行是 `complete`，独立复算日志末行以 `verified 906` 开头。汇总副本见 [summary.json](report/summary.json)。按以下顺序核查。

- `output/v12c/auto/round2_images.json` 给出 906 张图各自的来源、哈希、特征状态及候选对数。没有选中的图片仍保留记录。
- `output/v12c/auto/{sft,rl}/pairs_manifest.json` 保存两端原图的绝对路径、SHA256、身份匹配顺序和分数。SFT 包含在 RL 内，不能相加。两档均按无方向的图片哈希对排除两个正式双人库中已有的记录。
- `output/v12c/pairs/summary.json` 统计视觉模型检出人数、去重和分档情况。`pairs/v12_rl_thresholds/` 只用于查看沿用旧 RL 背景门限的差异。对照和当前门限都用同一份新 SDPose 特征。
- `output/v12c/models-0.json` 记录模型、代码及环境版本。分片签名或输入有变化、记录缺失、产物校验失败时停止，不发布成功状态。

## 自动流程与复测

在已部署的 sg 实验根目录执行以下命令。脚本只处理固定的 V12 下载批次，重跑用新名称。已有作业无需再次启动。

```bash
umask 077
py=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
export CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$py" scripts/test_recovery.py
python3 scripts/inventory.py v12.json
name="v12_$(date +%Y%m%d_%H%M%S)"
nohup "$py" -u scripts/auto.py "$name" --gpus 0 1 2 >"logs/$name.log" 2>&1 </dev/null &
```

`auto.py` 按给定设备启动特征提取，所有分片完成后自动调用 `mine.py`，再回读原图清单和正式库做去重验收。已有分片可以用 `--attach 6` 接管一次。额外的独立复算命令为 `"$py" scripts/verify.py "output/$name" --wait`，在状态文件生成后启动。失败查本轮日志，修复后更换任务名，完整的单图缓存可继续使用。

本次从 `v12b` 复用已完成的 441 张，`v12c` 用 6 个分片跑完，慢分片 0 和 3 由 `prefetch.py` 从末尾预计算，仍由主分片逐项验收。早期试跑 `v12a` 的运行环境不同，缓存隔离。InsightFace 使用 CPU 限线程，SDPose-Wholebody、YOLO11x、DINOv2 及 DeepLab 使用 GPU。SDPose 经 geometry 134 槽位映射至 COCO17，关节阈值 0.30，要求坐标有限且位于画布内。两人均须有肩髋和至少 6 个共同可见的非躯干关节。按 [当前配对要求](../../docs/PAIR_DATA_AND_RL_SPEC.md) 设 RL 背景相似度 ≥ 0.55、Lab L1 ≤ 45，旧门限分别为 0.50 和 55。SFT 沿用 0.83 和 26。其余门限随清单保存。

## 旧入口修复

服务器 `/data/shangguanrz/xiaohongshu/scripts/two_man_pair_mine.py` 使用同目录的 `cache_binding.py`。每次按相对路径、图片内容、提取参数、模型和代码重新计算签名。新增、替换图片时另建缓存，不读取无签名的旧 pickle。输入中途变化就报错，已有输出目录拒绝覆盖。当前入口使用 SDPose 环境，旧版只作历史快照。

`source/` 保存运行前的 `two_man_pair_mine.py`、`pair_mine.py`、`bg_pair_screen.py` 和 `panel_split.py`。用 `python3 scripts/prepare_fix.py 新暂存目录名` 从该快照生成修复版供检查，脚本不会自行替换服务器入口。服务器实测用同一缓存参数先跑两张，再重跑两张，最后补到四张。第二次命中，第三次重建，四张都进入扫描。
