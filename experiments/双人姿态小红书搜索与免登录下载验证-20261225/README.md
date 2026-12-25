# 小红书双人姿态笔记的搜索和首图下载

在 sg 上测试 OpenCLI 返回的笔记链接能否交给 XHS-Downloader 匿名下载。搜索使用服务器已有的浏览器会话。下载只用笔记链接，不读浏览器 Cookie，不调用视觉模型，不需要 GPU。

## 怎么用

登录 `ssh sg` 后执行以下命令。已有审核通过的链接时，直接用第二行。输入文件每行一条完整笔记链接，也可以是 OpenCLI 的 JSON 数组。请将文件放在私有目录，不要把链接写进命令历史。

```bash
cd /data/shangguanrz/pic-edit-experiments/4.two-man/双人姿态小红书搜索与免登录下载验证-20261225
.venv/bin/python scripts/probe.py --stdin --limit 2 < "$HOME/已审链接.txt"
```

需要搜索时，运行 `.venv/bin/python scripts/probe.py 双人牵手 --limit 2`。每次最多 3 个关键词，每词取 1 至 3 条。标准输入模式跳过搜索，条数上限由 `--limit` 指定，超出就报错。脚本检查域名、路径、24 位笔记 ID 和非空的 `xsec_token`，按笔记 ID 在本轮内去重。链接通过格式检查不代表笔记可访问。

每条图文只下载第 1 张，跳过视频。每轮新建 `output/<UTC 时间>/`，在 `images/` 查看图片，按 `results.jsonl` 核对笔记 ID、尺寸和 SHA256。遇到跳转、解析失败或图片校验失败时停止，保留已有结果。完整链接和访问令牌不写入结果清单。

## 2026-12-25 的实测

| 关键词 | 带 token 的笔记 | 匿名解析并匹配 ID | 首图解码通过 | 其他结果 |
|---|---:|---:|---:|---|
| 双人牵手 | 2 | 2 | 2 | 1800 × 2400、1429 × 1905 |
| 双人全身合照 | 2 | 2 | 2 | 3561 × 4747、1024 × 1536 |
| 双人拥抱 | 2 | 1 | 0 | 1 条视频，另 1 条 HTTP 302 指向含 404 的地址，未跟随 |
| 双人握手 | 1 | 1 | 1 | 通过标准输入直传，3072 × 4096 |

7 条原始链接的路径都是 `/search_result/<id>`，XHS-Downloader 2.9 的链接解析器拒绝了全部 7 条。只把路径改为 `/explore/<id>`，保留原查询串后，6 条能读到对应笔记。5 条已确认的图文都下载了首图。失败笔记的类型和原因未知。这次没有测整本图集、链接有效期或跨天稳定性。

对应的三个目录依次为 `20261225T033614049604Z`、`20261225T033653345693Z`（全身合照和拥抱）、`20261225T034248570442Z`。首图仅供验证传输，未确认研究授权，未做内容筛选、配对或入库。项目正式采集见 [小红书采集说明](../../docs/XHS_AGENT_GUIDE.md)。

## 部署与复测

服务器复用 OpenCLI 1.8.7、Node 24.19.0 和 Browser Bridge 1.0.27。下载环境使用 Python 3.12.3、[XHS-Downloader 2.9](https://github.com/JoeanAmier/XHS-Downloader/tree/1bfab502478f8fb771770602ab3c66521e4c0378)、httpx 0.28.1 和 Pillow 13.0.0。脚本通过进程内 ASGI 调用官方 `POST /xhs/detail`，保留本地接口鉴权，启用 TLS 证书验证，不对外监听端口。

在新的实验目录中重建下载环境时，先将上游指定提交的源码解包至 `vendor/xhs/`，再执行以下命令。已部署的 sg 环境只需运行最后一行离线测试。

```bash
umask 077
~/.local/bin/uv venv --python /usr/bin/python3 .venv
~/.local/bin/uv pip install --python .venv/bin/python -r vendor/xhs/requirements.txt httpx==0.28.1 pillow==13.0.0
.venv/bin/python scripts/test_probe.py -v
```
