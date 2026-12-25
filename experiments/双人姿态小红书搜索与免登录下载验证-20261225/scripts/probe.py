"""在 sg 上用 OpenCLI 搜索，再通过官方 ASGI 路由匿名下载首图。"""
import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
CLI = Path.home() / ".agent-reach/tools/npm-global/bin/opencli"
NODE = Path.home() / ".minimax-code/runtime/node-v24.19.0-linux-x64/bin"


def note_link(url):
    """只接受笔记链接。原样保留查询串，避免重新编码 token。"""
    if not isinstance(url, str) or re.search(r"[\s\x00-\x1f\\]", url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    match = re.fullmatch(r"/(search_result|explore)/([a-f0-9]{24})/?", parts.path)
    if not match or parts.scheme != "https" or parts.netloc != "www.xiaohongshu.com":
        return None
    # 上游会从整段文本匹配短链，拒绝查询参数中夹带第二个链接。
    if re.search(r"(?i)://|xhslink\.(com|cn)/|www\.(xiaohongshu|rednote)\.com/", parts.query + parts.fragment):
        return None
    tokens = parse_qs(parts.query, keep_blank_values=True).get("xsec_token", [])
    if len(tokens) != 1 or tokens[0].strip().lower() in ("", "null", "undefined"):
        return None
    route, note = match.groups()
    return note, route, parts._replace(path="/explore/" + note).geturl()


def search_notes(keyword, limit):
    env = dict(os.environ, PATH=f"{NODE}:{os.environ['PATH']}")
    cmd = [str(CLI) if CLI.exists() else "opencli", "xiaohongshu", "search",
           keyword, "--limit", str(limit), "--window", "background", "--trace", "off", "-f", "json"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=100, env=env)
    if result.returncode:
        reason = re.search(r"SECURITY_BLOCK|AUTH_REQUIRED|RATE_LIMITED|CAPTCHA|LOGIN_REQUIRED|TIMEOUT",
                           result.stderr + result.stdout)
        raise RuntimeError(reason[0] if reason else "opencli_failed")
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("empty_search")
    return [row.get("url") for row in rows[:limit]]


def queue_notes(urls, seen):
    queue = {}
    count = 0
    for url in urls:
        link = note_link(url)
        if link:
            count += 1
            if link[0] not in seen:
                queue.setdefault(link[0], url)
    return count, queue


def reviewed_urls(stream, limit):
    """已审笔记由管道传入，避免令牌出现在进程参数和 shell 历史中。"""
    raw = stream.read(65537).strip()
    if not raw or len(raw) > 65536:
        raise ValueError("empty or oversized link list")
    if raw.startswith("["):
        urls = [row["url"] for row in json.loads(raw)]
    else:
        urls = [line.strip() for line in raw.splitlines() if line.strip()]
    if not 1 <= len(urls) <= limit or not all(map(note_link, urls)):
        raise RuntimeError("invalid_reviewed_list")
    return urls


def verify_image(folder, note):
    from PIL import Image

    files = list(folder.glob(f"{note}_1.*"))
    if len(files) != 1:
        return {"status": "missing_image"}
    path = files[0]
    with Image.open(path) as im:
        im.load()
        width, height = im.size
        fmt = im.format
    return dict(status="verified", width=width, height=height, format=fmt,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)


async def download_note(api, xhs, url, folder):
    note, route, normalized = note_link(url)
    row = dict(note=note, route=route)
    # 只有原路径无法解析时才补做 API 拒绝检查，避免重复请求笔记。
    raw = await xhs.extract_links(url)
    row["raw_accepted"] = raw == [url]
    if not raw:
        check = await api.post("/xhs/detail", json={"url": url, "download": False})
        check.raise_for_status()
        row["raw_rejected"] = check.json()["message"] == "提取小红书作品链接失败"
    response = await api.post("/xhs/detail", json={
        "url": normalized, "download": True, "index": [1], "check_record": False,
    })
    response.raise_for_status()
    data = response.json()["data"] or {}
    row["id_match"] = data.get("作品ID") == note
    if not row["id_match"]:
        return dict(row, status="id_mismatch" if data else "no_detail")
    row["type"] = data["作品类型"]
    row["media_count"] = len(data.get("下载地址") or [])
    if row["type"] == "视频":
        return dict(row, status="video_skipped")
    return row | verify_image(folder, note)


def watch_client(client, stats, kind):
    # 不留原始响应、完整链接或 Cookie。禁止跨请求保留 Cookie。
    client.verify = True
    client.discard_cookies = True
    client.allow_redirects = False
    original = client.request

    async def request(method, url, **kwargs):
        if client.cookies or kwargs.get("cookies") or "cookie" in {
            key.lower() for headers in (client.headers, kwargs.get("headers") or {}) for key in headers
        }:
            raise RuntimeError("unexpected_cookie")
        try:
            response = await original(method, url, **kwargs)
        except Exception as exc:
            stats[kind + "_error"] = type(exc).__name__
            raise
        stats[kind + "_http"] = response.status_code
        if "location" in response.headers:
            loc = response.headers["location"].lower()
            stats["redirect"] = next((s for s in ("captcha", "verify", "login", "404", "error")
                                      if s in loc), "other")
        return response

    client.request = request


async def run(args, out):
    sys.path.insert(0, str(ROOT / "vendor/xhs"))
    from fastapi import FastAPI
    import httpx
    from source import XHS
    from source.module import generate_auth_token

    stats = {}
    seen = set()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        async with XHS(work_path=str(out), folder_name="images", cookie="", name_format="作品ID",
                       max_retry=0, video_download=False, download_record=False) as xhs:
            xhs.downloader.temp = out / "partial"
            xhs.downloader.temp.mkdir()
            watch_client(xhs.manager.request_client, stats, "page")
            watch_client(xhs.manager.download_client, stats, "cdn")
            app = FastAPI()
            xhs.setup_routes(app)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://localhost", trust_env=False) as api:
                if (await api.post("/xhs/detail", json={"url": ""})).status_code != 403:
                    raise RuntimeError("api_auth_check_failed")
                api.headers["Authorization"] = "Bearer " + generate_auth_token()
                for keyword in args.keywords or ["已审链接"]:
                    urls = reviewed_urls(sys.stdin, args.limit) if args.stdin else search_notes(keyword, args.limit)
                    count, queue = queue_notes(urls, seen)
                    record(out, dict(keyword=keyword, returned=len(urls), with_token=count, queued=len(queue)))
                    if not count:
                        raise RuntimeError("no_valid_link")
                    for note, url in queue.items():
                        stats.clear()
                        seen.add(note)
                        try:
                            row = await download_note(api, xhs, url, out / "images")
                        except Exception as exc:
                            record(out, dict(keyword=keyword, note=note, status="failed",
                                             cause=type(exc).__name__, **stats))
                            raise
                        record(out, {"keyword": keyword, **row, **stats})
                        if (row["status"] not in ("verified", "video_skipped")
                                or "redirect" in stats):
                            raise RuntimeError("stopped_on_failure")


def record(out, obj):
    line = json.dumps(obj, ensure_ascii=False)
    with (out / "results.jsonl").open("a", encoding="utf8") as f:
        print(line, file=f)
    print(line, file=sys.__stdout__, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keywords", nargs="*")
    parser.add_argument("--stdin", action="store_true", help="从标准输入读取已审完整链接，每行一条或 OpenCLI JSON 数组，跳过搜索")
    parser.add_argument("--limit", type=int, choices=range(1, 4), default=2)
    args = parser.parse_args()
    if bool(args.keywords) == args.stdin:
        parser.error("指定关键词或使用 --stdin，二选一")
    if len(args.keywords) > 3 or any(not re.fullmatch(r"[\w -]{1,50}", k) or
                                    k.startswith("-") or not k.strip() for k in args.keywords):
        parser.error("每轮最多 3 个简短搜索词，不接收链接或命令选项")
    os.umask(0o077)
    out = ROOT / "output" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    try:
        asyncio.run(run(args, out))
    except Exception as exc:
        error = str(exc) if type(exc) is RuntimeError and re.fullmatch(r"\w{1,40}", str(exc)) else type(exc).__name__
        record(out, {"error": error})
        sys.exit(1)
