"""只使用旧 OpenCLI 专用浏览器。每次一篇，遇到异常保留现场并退出。"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from urllib.parse import parse_qs, urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
X = Path("/data/shangguanrz/xiaohongshu")
ORIGINAL = X / "免登录下载/单人/单人-20261225-压测500"
OUTPUT = ROOT / "output"
LOG = OUTPUT / "events.jsonl"
STOP = ROOT / "PAUSE"
GAP, EXTRA, GROUP, REST = 50, 20, 20, 900
BLOCKS = ("SECURITY_BLOCK", "PLATFORM_BLOCKED", "NEED_LOGIN", "AUTH_REQUIRED",
          "RATE_LIMITED", "CAPTCHA", "LOGIN_REQUIRED", "BROWSER_CONNECT", "NEED_SETUP",
          "300013", "300017", "300031", "安全限制", "访问异常", "访问频繁", "验证过于频繁",
          "请完成验证", "验证码", "滑块验证", "website-login/error")
# 通过 stdin 传入完整链接，避免签名出现在操作系统的命令行参数中。
BRIDGE = ROOT / "scripts/opencli.mjs"


class Halt(Exception):
    pass


def checked_url(nid, url):
    u = urlsplit(url)
    tokens = parse_qs(u.query, keep_blank_values=True).get("xsec_token", [])
    if (not re.fullmatch("[a-f0-9]{24}", nid) or u.scheme != "https"
            or u.netloc != "www.xiaohongshu.com"
            or u.path not in ("/search_result/"+nid, "/explore/"+nid)
            or len(tokens) != 1 or not tokens[0].strip() or re.search(r"[\s\\]", url)):
        raise Halt("invalid_link")
    return url


def queue(root):
    ids = (root/"approved_ids.txt").read_text().split()
    old = [json.loads(line) for line in (root/"results.jsonl").read_text().splitlines()]
    items = json.loads((root/"private/candidates_raw.json").read_text())["items"]
    if (len(ids) != 500 or len(set(ids)) != len(ids)
            or [x["note_id"] for x in old] != ids[:91] or old[-1].get("redirect_error_code") != "300013"):
        raise Halt("source_manifest_changed")
    by_id = {r["note_id"]: r["url"] for r in items}
    pending = []
    for seq, nid in enumerate(ids, 1):
        if seq <= 90:
            row = old[seq-1]
            if row["status"] == "video_skipped":
                continue
            files = list((root/"images"/nid).glob("*"))
            if (row["status"] != "verified" or not row["complete_album"]
                    or len(files) != row["images_verified"] or not all(f.stat().st_size for f in files)):
                raise Halt("previous_album_mismatch")
            continue
        pending.append((seq, nid, checked_url(nid, by_id[nid])))
    return pending


def delay(n):
    return GAP + random.uniform(0, EXTRA) + (REST if n % GROUP == 0 else 0)


def resume_due(completed):
    if not completed:
        return 0
    last = completed[-1]
    rest = REST if len(completed) % GROUP == 0 else 0
    wait = last["next_at"] - last["timestamp"] - rest
    # 迁移旧版 90–120 秒的等待，保留随机分位、已等待时间和整组休息。
    if 89.9 <= wait <= 120:
        return last["timestamp"] + rest + GAP + max(0, wait - 90) * EXTRA / 30
    return last["next_at"]


def parse_result(p):
    raw = p.stderr + "\n" + p.stdout
    for code in BLOCKS:
        if code.lower() in raw.lower():
            raise Halt(code)
    if re.search(r"(?:HTTP|status(?: code)?)\D{0,8}(?:403|429|461|471)\b", raw, re.I):
        raise Halt("http_restricted")
    if p.returncode:
        if "unknown command" in raw or "unknown option" in raw:
            raise Halt("cli_argument_error")
        raise Halt("empty_result" if "EMPTY_RESULT" in raw else "opencli_error")
    rows = json.loads(p.stdout)
    if not isinstance(rows, list) or not rows:
        raise Halt("empty_result")
    if any(r.get("status") != "success" for r in rows):
        raise Halt("incomplete_download")
    return rows


def verify(out, nid, rows):
    folder = out/nid
    if not folder.is_dir() or set(out.iterdir()) != {folder}:
        raise Halt("unexpected_note")
    seen = []
    for i, r in enumerate(rows, 1):
        if r["type"] not in ("image", "video"):
            raise Halt("unexpected_media")
        suffix = "jpg" if r["type"] == "image" else "mp4"
        file = folder/f"{nid}_{i}.{suffix}"
        if not file.is_file() or not file.stat().st_size:
            raise Halt("missing_file")
        rec = dict(name=file.name, bytes=file.stat().st_size)
        if suffix == "jpg":
            with Image.open(file) as im:
                im.load()
                rec["size"] = list(im.size)
        with file.open("rb") as stream:
            rec["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        seen.append(rec)
    if len(list(folder.iterdir())) != len(seen):
        raise Halt("unexpected_file_count")
    video = any(r["type"] == "video" for r in rows)
    return dict(status="video_excluded" if video else "verified", files=seen,
                accepted_images=0 if video else len(seen))


def event(phase, **fields):
    row = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
               timestamp=time.time(), phase=phase, **fields)
    line = json.dumps(row, ensure_ascii=False)
    with LOG.open("a") as stream:
        print(line, file=stream, flush=True)
        os.fsync(stream.fileno())
    print(json.dumps({k:v for k,v in row.items() if k not in ("files","nid")}, ensure_ascii=False))


def history():
    return [json.loads(s) for s in LOG.read_text().splitlines()] if LOG.exists() else []


def can_continue(mode, events, confirmed):
    if events and events[-1]["phase"] in ("attempt", "stopped") and not confirmed:
        raise Halt("requires_recovery_confirmation")
    if mode == "run" and not any(e["phase"] == "pilot_complete" for e in events):
        raise Halt("pilot_required")


def sleep_until(when):
    while True:
        if STOP.exists():
            raise Halt("paused")
        remaining = when - time.time()
        if remaining <= 0:
            return
        time.sleep(min(5, remaining))


def run(args):
    import fcntl
    lock = (OUTPUT/"run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = queue(ORIGINAL)
    events = history()
    completed = [e for e in events if e["phase"] == "accepted"]
    if [(e["seq"], e["nid"]) for e in completed] != [(n,i) for n,i,_ in pending[:len(completed)]]:
        raise Halt("checkpoint_mismatch")
    for e in completed:
        folder = OUTPUT/e["attempt"]/e["nid"]
        for f in e["files"]:
            file = folder/f["name"]
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != f["sha256"]:
                    raise Halt("existing_file_changed")
    todo = pending[len(completed):]
    print(json.dumps(dict(remaining=len(todo), done=len(completed), next=todo[0][0] if todo else None,
                          gap=[GAP,GAP+EXTRA], group=GROUP, rest=REST)))
    if args.mode == "plan" or not todo:
        return
    can_continue(args.mode, events, args.confirm_recovery)
    sys.path.insert(0, str(X/"scripts"))
    import crawl_xhs as old
    env = old.opencli_env()
    doctor = subprocess.run([old.NODE, old.OPENCLI_JS, "doctor"], env=env, capture_output=True,
                            text=True, timeout=60)
    output = doctor.stdout + doctor.stderr
    if doctor.returncode or env["OPENCLI_PROFILE"] not in output or "[OK] Extension: connected" not in output:
        raise Halt("browser_unavailable")
    due = resume_due(completed)
    for offset, (seq,nid,url) in enumerate(todo,1):
        if args.mode == "pilot" and offset > 2:
            break
        sleep_until(due)
        dest = OUTPUT/f"{seq:03d}_{time.time_ns()}"
        dest.mkdir()
        event("attempt", seq=seq, nid=nid, attempt=dest.name)
        p = subprocess.run([old.NODE, str(BRIDGE), old.OPENCLI_JS, str(dest)],
                           env=env, input=url, text=True, capture_output=True, timeout=900)
        result = verify(dest, nid, parse_result(p))
        n = len(completed) + offset
        due = time.time() + delay(n)
        event("accepted", seq=seq, nid=nid, attempt=dest.name, next_at=due, **result)
    event("complete" if args.mode == "run" or len(todo)<=2 else "pilot_complete")


def status():
    events = history()
    done = [r for r in events if r["phase"] == "accepted"]
    import fcntl
    with (OUTPUT/"run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            running = False
        except BlockingIOError:
            running = True
    next_time = None
    if running and done and events[-1]["phase"] != "attempt":
        next_time = datetime.fromtimestamp(resume_due(done)).astimezone().isoformat(timespec="seconds")
    print(json.dumps(dict(running=running, next_time=next_time,
                          last={k:v for k,v in events[-1].items() if k not in ("files","nid")} if events else None,
                          counts=dict(Counter(e["status"] for e in done)),
                          images=sum(e["accepted_images"] for e in done), remaining=410-len(done))))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["plan","pilot","run","status"])
    parser.add_argument("--confirm-recovery", action="store_true")
    args = parser.parse_args()
    if args.mode == "status":
        status()
    else:
        try:
            run(args)
        except BlockingIOError:
            sys.exit("already_running")
        except Exception as exc:
            reason = str(exc) if isinstance(exc, Halt) else type(exc).__name__
            if args.mode != "plan" and reason not in ("requires_recovery_confirmation", "pilot_required"):
                event("stopped", reason=reason)
            sys.exit(reason)
