# 单人笔记 OpenCLI 慢速续采

从 [单人 500 条压测](../单人笔记小红书搜索与免登录下载风控测试-20261225/README.md) 的已审清单接着下载。原记录中 88 篇图文已验收，2 篇视频已跳过。剩余 410 篇从曾返回 `300013` 的第 91 篇开始。沿用 sg 的专用登录浏览器和 OpenCLI 1.8.7，不调用 XHS-Downloader，不重新搜索。

## 查看进度

在 sg 运行以下命令。状态里的计数只含本次续采，`remaining` 包含尚未验收的当前笔记。

```bash
cd /data/shangguanrz/pic-edit-experiments/one/单人笔记OpenCLI慢速续采-20261226
bash scripts/run.sh status
tail -5 output/events.jsonl
```

`running` 表示任务是否持有锁，`next_time` 是最早可以发起下次下载的时间。每篇结束后等待 90 至 120 秒，每 20 篇额外休息 15 分钟。间隔以整篇为单位，篇内媒体由 OpenCLI 下载。随机等待只增加间隔，不模拟滑动、翻页或其他浏览行为。这套参数没有经过长期稳定性验证。

每次尝试独立写入 `output/<序号>_<时间戳>/<笔记ID>/`。按日志中 `accepted` 且 `status=verified` 的记录取图。脚本比对笔记目录与 OpenCLI 返回文件数，逐张解码并记录 SHA256，无法独立证明页面未展示的图片也已下载。含视频的笔记标为 `video_excluded`，文件保留，图片计数不含这些笔记。采集结果尚未做人数分类、配对或入库。

## 运行与停止

`scripts/run.sh` 读取原采集目录的 `runtime.env`，`scripts/slow.py` 核对历史记录并串行调度，`scripts/opencli.mjs` 用标准输入接收已审链接。原始清单、浏览器状态、图片和令牌都不进 Git。原压测目录保持只读。

- `bash scripts/run.sh plan` 离线核对清单。首次运行用 `bash scripts/run.sh pilot` 验两篇。第 91 篇在旧浏览器会话中下载并解码了 8 张图。
- 两篇验收通过后，用 `nohup bash scripts/run.sh run > "logs/run-$(date +%Y%m%d-%H%M%S).log" 2>&1 </dev/null &` 继续。任务会继承上一条的等待时间，已有任务持锁时拒绝并发启动。
- 如需暂停，运行 `touch PAUSE`，当前篇结束后不再请求下一篇。遇验证、限流、登录失效、浏览器异常或文件校验失败，脚本会写入 `stopped` 并退出。不会自动重试、切换账号或替换下载器。恢复前确认浏览器访问正常、没有暂停标记，并检查上次未完成的目录。确认后用原模式加 `--confirm-recovery` 续跑。
- `python3 -B scripts/test_slow.py -v` 运行 8 项离线测试，覆盖链接校验、等待间隔、验证信号、部分失败、目录错配、暂停、试跑要求和异常退出后的重启限制。
