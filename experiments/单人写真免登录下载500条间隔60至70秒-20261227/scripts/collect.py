"""单人写真串行下载。单篇有限重试，限制信号立即停止。"""
import argparse
import asyncio
from collections import Counter
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

from history_index import OUT, X, bind_sources
from check import CONTINUATION, check, rows

TARGET = 500
LOW, HIGH = 60, 70
MAX_TRIES = 3
KEYWORDS = """秋日银杏单人写真 海边胶片单人写真 冬日雪景人像写真 复古港风街拍写真
草原全身人像写真 男生胶片写真 女生街拍全身写真 江边人像写真
公路旅行人像写真 室内自然光单人写真 海边白裙写真 男生城市街拍写真
傍晚逆光人像写真 复古车站写真 河边人像写真 秋天芦苇人像写真
咖啡馆单人写真 古镇单人写真 法式田园写真 个人写真公园长椅
城市夜景人像写真 男生日系写真 春天樱花个人写真 林荫路人像写真
黑白棚拍个人写真 胶片海边人像 麦田单人写真 港风夜景人像
日系小清新写真 山野户外人像写真 女生日常全身街拍 海边男生写真
法式复古人像摄影 黄昏海边写真 花园个人写真 旗袍外景单人写真
城市天桥人像摄影 街头人像摄影作品 夏日河堤人像写真 冬日氛围感写真
庭院单人写真 汉服单人外景写真 草地全身照姿势 公园个人写真
男士户外写真 室内情绪人像写真 湖边个人写真 大理旅行个人写真
都市人像写真 地铁站人像写真 天台人像写真 女生户外写真姿势
芦苇荡写真 红枫人像摄影 自然光室内写真 日系全身人像摄影
雨天街头写真 日落个人写真 复古情绪写真 海边个人写真""".split()
DROP = re.compile(
    r"双人|情侣|闺蜜|两人|合影|合照|全家福|亲子|多人|姐妹照|团体|婚纱|婚礼|母女|宝宝|"
    r"儿童|幼儿|小朋友|未成年|小学生|中学生|高中生|初中生|写真馆招|约拍招|招募|客片征集|"
    r"团购|优惠|价目|返现|报价|套餐|价格表|招生|私信|引流|课程|教学|教程|图解|拼图|"
    r"视频|短片|花絮|录屏|纯文字|文案|插画|动漫|提示词|生成图|换脸|修图|预设|参数|"
    r"调色|网图|素材包|模板|九宫格|机位攻略|ai写真|aigc|ai绘画|comfyui|midjourney|"
    r"私房|内衣|性感|裸照|泳装", re.I)
PREFER = re.compile(r"单人|个人|全身|人像|写真|胶片|街拍|拍照|姿势|摄影|肖像|外景|日系|自[拍照]")
SIGNAL = re.compile(
    r"SECURITY_BLOCK|PLATFORM_BLOCKED|AUTH_REQUIRED|LOGIN_REQUIRED|NEED_LOGIN|CAPTCHA|RATE_LIMITED|"
    r"website-login|/sec_|/punish|/verify|300013|300017|300031|访问频繁|验证过于频繁|"
    r"安全限制|请完成验证|滑块验证|访问异常|请求过于频繁|请先登录|操作频繁|访问链接异常|"
    r"HTTP\s*(?:401|403|429|461|471)\b", re.I)


class Stop(Exception):
    pass


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append(path, **row):
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(dict(utc=stamp(), **row), ensure_ascii=False), file=f, flush=True)
        os.fsync(f.fileno())


def check_pause():
    if (OUT/"PAUSE").exists():
        raise Stop("paused")


async def wait_until(deadline):
    while True:
        check_pause()
        left = deadline - time.monotonic()
        if left <= 0:
            return
        await asyncio.sleep(min(5, left))


def screen(rows, seen, link_fn):
    counts, queue = Counter(), []
    for r in rows:
        url = r.get("url")
        link = link_fn(url)
        if not link:
            counts["invalid"] += 1
            continue
        nid, route, normalized = link
        if nid in seen:
            counts["duplicate"] += 1
            continue
        seen.add(nid)
        title = (r.get("title") or "").strip()
        if not title or DROP.search(title) or not PREFER.search(title):
            counts["rejected_title"] += 1
            continue
        queue.append(dict(note_id=nid, route=route, normalized_url=normalized))
    return counts, queue


def discover(search, dl, keyword, seen, dest):
    config = search.load_runtime_env(X/"runtime.env")
    cmd, env = search.build_opencli_cmd(keyword, 50, config)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    if SIGNAL.search(p.stderr) or search.STOP_PAT.search(p.stdout) or (p.returncode and SIGNAL.search(p.stdout)):
        raise Stop("search_restricted")
    if p.returncode:
        raise Stop("search_failed")
    rows = json.loads(p.stdout)
    if not isinstance(rows, list) or not rows:
        raise Stop("search_empty")
    counts, queue = screen(rows, seen, dl.note_link)
    append(dest/"search.jsonl", keyword=keyword, returned=len(rows), **counts, eligible=len(queue))
    return queue


def monitor(client, stats, kind, dl):
    dl.watch_client(client, stats, kind)
    original = client.request

    async def guarded(method, url, **kwargs):
        if stats.get("blocked"):
            raise Stop("risk_control")
        response = await original(method, url, **kwargs)
        location = response.headers.get("location", "")
        if (dl.detect_risk_control(stats) or response.status_code in (401, 403, 429, 461, 471) or SIGNAL.search(location)
                or (kind == "page" and re.search(
                    r"<title[^>]*>[^<]*(?:安全验证|访问异常|访问限制|登录验证|验证码|风险提示)|"
                    r'"(?:error_code|errorCode)"\s*:\s*"?3000(?:13|17|31)', response.text))):
            stats["blocked"] = True
            raise Stop("risk_control")
        return response

    client.request = guarded


def outcome(row, stats, dl):
    if (stats.get("blocked") or dl.detect_risk_control(stats)
            or str(stats.get("redirect_error_code")) in {"300013", "300017", "300031"}):
        return "risk_control"
    if stats.get("redirect_error_code") or stats.get("redirect") not in (None, "404"):
        return "unknown_redirect"
    if stats.get("redirect") == "404" or stats.get("page_http") == 404:
        return "not_found"
    errors = [stats.get("page_error"), stats.get("cdn_error"), row.get("exception")]
    if any("timeout" in str(e).lower() for e in errors):
        return "timeout"
    if row["status"] == "exception" and not any(errors[:2]):
        return "internal_error"
    if stats.get("redirect") or stats.get("page_http") != 200:
        return "page_error"
    if any(code != 200 for code in stats.get("cdn_http_codes", [])):
        return "cdn_error"
    if not row.get("id_match"):
        return "detail_failed"
    if row["status"] == "video_skipped":
        return None
    if row["status"] != "verified" or not row.get("complete_album") or row.get("images_corrupt"):
        return "album_incomplete"
    return None


async def download(api, stats, dl, item, dest, seq, downloader):
    for trial in range(1, MAX_TRIES + 1):
        check_pause()
        folder = dest / ("images" if trial == 1 else f"images_try{trial}")
        if (folder/item["note_id"]).exists():
            raise Stop("existing_directory")
        if downloader is not None:
            folder.mkdir(exist_ok=True)
            downloader.folder = folder
            downloader.temp = dest / f"partial{trial}"
            downloader.temp.mkdir(exist_ok=True)
        stats.clear()
        try:
            row = await dl.download_one_note(api, item, folder)
        except Exception as exc:
            row = dict(note_id=item["note_id"], status="exception", exception=type(exc).__name__)
        failure = outcome(row, stats, dl)
        codes = stats.get("cdn_http_codes", [])
        row.update(trial=trial, folder=folder.name, failure=failure, page_http=stats.get("page_http"),
                   redirect=stats.get("redirect"), error_code=stats.get("redirect_error_code"),
                   cdn_requests=len(codes), cdn_failures=[i for i in codes if i != 200])
        if failure in {"risk_control", "unknown_redirect", "internal_error"}:
            return row, failure
        if not failure or failure == "not_found" or trial == MAX_TRIES:
            return row, None
        gap = random.uniform(LOW, HIGH)
        append(dest/"retries.jsonl", seq=seq, **row, wait_sec=round(gap, 3))
        await wait_until(time.monotonic() + gap)


async def collect(api, stats, search, dl, totals, downloader=None):
    resume = bool(totals["attempts"])
    dest = OUT/CONTINUATION if resume else OUT
    seen = set(json.loads((OUT/"private/existing.json").read_text()))
    keywords = KEYWORDS
    streak = 0
    if resume:
        prior = rows("attempts.jsonl", OUT)
        seen.update(r["note_id"] for r in prior)
        keywords = KEYWORDS[KEYWORDS.index(prior[-1]["keyword"]):]
        streak = 1  # 第 25 篇已核实为普通 404。
    next_note = next_search = 0
    for keyword in keywords:
        await wait_until(next_search)
        candidates = discover(search, dl, keyword, seen, dest)
        searched = time.monotonic()
        next_search = searched + 30
        for item in candidates[:TARGET-totals["attempts"]]:
            await wait_until(next_note)
            seq = totals["attempts"] + 1
            nid = item["note_id"]
            if (OUT/"images"/nid).exists():
                raise Stop("existing_directory")
            append(dest/"attempts.jsonl", seq=seq, note_id=nid, keyword=keyword)
            totals["attempts"] = seq
            start = time.monotonic()
            row, reason = await download(api, stats, dl, dict(item, keyword=keyword), dest, seq, downloader)
            streak = streak + 1 if row["failure"] else 0
            if row["failure"] and not reason:
                totals["skipped"] = totals.get("skipped", 0) + 1
                if streak >= 3:
                    reason = "three_consecutive_failures"
            elapsed = time.monotonic() - start
            gap = random.uniform(LOW, HIGH) if not reason and seq < TARGET else 0
            next_note = time.monotonic() + gap
            append(dest/"results.jsonl", seq=seq, **row, streak=streak,
                   age_sec=round(start-searched, 2), duration_sec=round(elapsed, 2),
                   wait_sec=round(gap, 3), stop=reason)
            if reason:
                raise Stop(reason)
            if not row["failure"] and row["status"] == "verified":
                totals["albums"] += 1
                totals["images"] += row["images_verified"]
            elif not row["failure"] and row["status"] == "video_skipped":
                totals["videos"] += 1
            if seq == 2 and not totals.get("skipped"):
                append(dest/"events.jsonl", phase="pilot_passed", **totals)
            if seq == TARGET:
                return
    raise Stop("keywords_exhausted")


async def run(totals, dest):
    bind_sources()
    import search_single_batch as search
    import batch_xhs_download as dl
    sys.path.insert(0, str(dl.DEFAULT_VENDOR))
    from source import XHS
    from source.module import generate_auth_token
    from fastapi import FastAPI
    import httpx
    if (XHS.VERSION_MAJOR, XHS.VERSION_MINOR) != (2, 9):
        raise Stop("unexpected_downloader_version")
    stats = {}
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        async with XHS(work_path=str(dest), folder_name="images", name_format="作品ID", folder_mode=True,
                       cookie="", max_retry=0, avg_delay=6.0, video_download=False, cover_download=False,
                       live_download=False, download_record=False) as xhs:
            monitor(xhs.manager.request_client, stats, "page", dl)
            monitor(xhs.manager.download_client, stats, "cdn", dl)
            app = FastAPI()
            xhs.setup_routes(app)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://localhost", trust_env=False) as api:
                if (await api.post("/xhs/detail", json={"url": ""})).status_code != 403:
                    raise Stop("auth_failed")
                api.headers["Authorization"] = "Bearer " + generate_auth_token()
                await collect(api, stats, search, dl, totals, xhs.downloader)


def prepare_resume():
    prior = check()
    last = rows("results.jsonl", OUT)[-1]
    if (prior["running"] or prior["stop_reason"] != "page_error"
            or prior["attempts"] != 25 or prior["results"] != 25
            or prior["albums"] + prior["videos"] != 24 or prior["target"] != TARGET
            or last["stop"] != "page_error" or last["redirect"] != "404"
            or last["page_http"] != 302 or last["error_code"] is not None):
        raise Stop("unexpected_checkpoint")
    check_pause()
    dest = OUT/CONTINUATION
    dest.mkdir()
    return dest, dict(attempts=25, albums=prior["albums"], images=prior["images"],
                      videos=prior["videos"], skipped=1)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "resume-26", "status"])
    mode = p.parse_args().mode
    if mode == "status":
        print(json.dumps(check(), ensure_ascii=False))
        return
    dest, totals = OUT, dict(attempts=0, albums=0, images=0, videos=0, skipped=0)
    if mode == "resume-26":
        dest, totals = prepare_resume()
    with (dest/"started.json").open("x") as f:
        json.dump(dict(pid=os.getpid(), start=stamp(), target=TARGET, gap=[LOW,HIGH],
                       script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), f)
    reason = "completed"
    try:
        asyncio.run(run(totals, dest))
    except Stop as exc:
        reason = str(exc)
    except Exception as exc:
        reason = type(exc).__name__
    summary = dict(stop_reason=reason, finish=stamp(), **totals)
    with (dest/"summary.json").open("x") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary))
    return 0 if reason == "completed" else 2


if __name__ == "__main__":
    sys.exit(main())
