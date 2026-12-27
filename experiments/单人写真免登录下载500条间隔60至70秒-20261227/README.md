# 单人写真免登录下载 500 条测试

本批在 sg 上用 OpenCLI 搜索单人写真，按笔记 ID 去重、按标题初筛，再交给 XHS-Downloader 2.9 无 Cookie 下载。目标是尝试 500 条不同的笔记。视频、失败项也占尝试数，完整图集和图片另计。标题初筛不能确认画面人数或研究授权，这批图片不自动进入训练库。

## 查看进度

```bash
cd /data/shangguanrz/pic-edit-experiments/one/单人写真免登录下载500条间隔60至70秒-20261227
python3 -B scripts/check.py
```

`check.py` 只读核对历史重复、每篇实际等待时间、图片数、字节数、进程和停止位置。结果根目录为 `/data/shangguanrz/xiaohongshu/免登录下载/单人/单人写真免登录下载500条间隔60至70秒-20261227`。其中 `images/` 按笔记 ID 保存原图，`search.jsonl` 记录各关键词去重和初筛数量，`attempts.jsonl` 与 `results.jsonl` 记录开始和结束时间。终止原因见 `summary.json`。遇到登录、验证、限流、限制跳转等信号时立即停止，不自动续跑。未通过详情或图集校验也会停，需按具体原因区分。时间字段 `utc` 使用 UTC。

## 测试规则

- 每次只处理一篇，完成后随机等 60 至 70 秒。篇内图片传输和校验时间另计。原下载器内部仍用 `avg_delay=6.0`，禁用重试和自动跳转。等候期间可以补搜下一组链接，搜索耗时过长时，实际间隔可能更长。
- 已扫描 7 个历史目录，找到 8,666 个已落盘笔记 ID。连同已审清单共排除 8,668 个 ID。按固定的 60 个关键词依次搜索，每词最多取 50 条，按标题排除明显多人、广告、教程、视频、插画等内容。关键词用完仍不足 500 条时，记为 `keywords_exhausted`。
- 先校验前两条，两条都通过后记录 `pilot_passed` 并继续。单篇图文要求笔记 ID 匹配、图片逐张可解码、张数与下载器给出的清单相符。第一篇来自“秋日银杏单人写真”，9 张全部通过。完整结果以任务结束时的记录为准。

## 复现

本批复用[原免登录测试](../单人笔记小红书搜索与免登录下载风控测试-20261225/README.md)的 `search_single_batch.py` 和 `batch_xhs_download.py`，在服务器实验目录 `source/` 保存快照，启动前核对 SHA256。依赖 sg 的专用浏览器及已部署的 XHS-Downloader 环境。运行 `python3 -B scripts/test_collect.py -v` 做离线回归。

复现时先选全新的中文批次名，实验目录与单人下载根目录下的批次同名。在实验目录放入 `scripts/` 和 `source/`，为结果目录创建私有的 `private/`，然后执行以下命令。已有批次不能重复启动。

```bash
umask 077
py=/data/shangguanrz/pic-edit-experiments/4.two-man/双人姿态小红书搜索与免登录下载验证-20261225/.venv/bin/python
"$py" -B scripts/history_index.py
nohup "$py" -Bu scripts/collect.py run >collect.log 2>&1 </dev/null &
```
