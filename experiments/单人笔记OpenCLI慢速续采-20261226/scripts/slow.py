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
COMMAND_TIMEOUT = 300
RETRY_DELAYS = (60, 120)
BLOCKS = ("SECURITY_BLOCK", "PLATFORM_BLOCKED", "NEED_LOGIN", "AUTH_REQUIRED",
          "RATE_LIMITED", "CAPTCHA", "LOGIN_REQUIRED", "BROWSER_CONNECT", "NEED_SETUP",
          "300013", "300017", "300031", "安全限制", "访问异常", "访问频繁", "验证过于频繁",
          "请完成验证", "验证码", "滑块验证", "website-login", "访问链接异常", "操作频繁",
          "TOO MANY REQUESTS", "RISK_CONTROL", "SECURITY CHECK", "登录失效", "请先登录")
# 通过 stdin 传入完整链接，避免签名出现在操作系统的命令行参数中。
BRIDGE = ROOT / "scripts/opencli.mjs"


class Halt(Exception):
    pass


class NetworkTimeout(Exception):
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


def check_restriction(raw):
    for code in BLOCKS:
        if code.lower() in raw.lower():
            raise Halt(code)
    if re.search(r'(?:HTTP(?:/[\d.]+)?|status(?:[ _]?code)?)\D{0,8}(?:401|403|429|461|471)\b', raw, re.I):
        raise Halt("http_restricted")


def timeout_kind(raw):
    if re.search(r"\b(?:ETIMEDOUT|ESOCKETTIMEDOUT|ERR_TIMED_OUT|UND_ERR_(?:CONNECT|HEADERS|BODY)_TIMEOUT)\b", raw, re.I):
        return "network_timeout"
    if re.search(r"\b(?:TIMEOUT|TimeoutError|timed out)\b|请求超时|连接超时|下载超时", raw):
        return "command_timeout"
    if re.search(r"\b(?:connect|socket|network|request|read|fetch|download) timeout\b", raw, re.I):
        return "network_timeout"
    return None


def parse_result(p):
    raw = p.stderr + "\n" + p.stdout
    check_restriction(raw)
    try:
        rows = json.loads(p.stdout)
    except json.JSONDecodeError:
        rows = None
    if rows is not None:
        # 也检查 JSON 内转义的中文和 HTTP 状态码。
        check_restriction(json.dumps(rows, ensure_ascii=False))
    if p.returncode:
        if "unknown command" in raw or "unknown option" in raw:
            raise Halt("cli_argument_error")
        if kind := timeout_kind(raw):
            raise NetworkTimeout(kind)
        raise Halt("empty_result" if "EMPTY_RESULT" in raw else "opencli_error")
    if not isinstance(rows, list) or not rows:
        raise Halt("empty_result")
    failures = [r for r in rows if r.get("status") != "success"]
    if failures:
        if all(timeout_kind(str(r)) or "This operation was aborted" in str(r) for r in failures):
            raise NetworkTimeout("media_timeout")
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
    with LOG.open("a", encoding="utf-8") as stream:
        print(line, file=stream, flush=True)
        os.fsync(stream.fileno())
    print(json.dumps({k:v for k,v in row.items() if k not in ("files","nid")}))


def history():
    return [json.loads(s) for s in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []


def can_continue(mode, events, confirmed):
    if events and events[-1]["phase"] in ("attempt", "stopped", "retry") and not confirmed:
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


def fetch_note(old, env, seq, nid, url):
    for number in range(1, len(RETRY_DELAYS) + 2):
        sleep_until(0)
        dest = OUTPUT/f"{seq:03d}_{time.time_ns()}"
        dest.mkdir()
        fields = dict(seq=seq, attempt=dest.name, number=number)
        event("attempt", nid=nid, timeout_sec=COMMAND_TIMEOUT, **fields)
        start = time.monotonic()
        rc = None
        try:
            try:
                p = subprocess.run([old.NODE, str(BRIDGE), old.OPENCLI_JS, str(dest)],
                                   env=env, input=url, text=True, capture_output=True,
                                   timeout=COMMAND_TIMEOUT + 60)
            except subprocess.TimeoutExpired as exc:
                for stream in (exc.stdout, exc.stderr):
                    text = stream.decode(errors="replace") if isinstance(stream, bytes) else stream
                    check_restriction(text or "")
                raise NetworkTimeout("process_timeout") from None
            rc = p.returncode
            return dest, verify(dest, nid, parse_result(p))
        except (NetworkTimeout, Halt) as exc:
            details = dict(**fields, reason=str(exc), exit_code=rc,
                           elapsed_sec=round(time.monotonic()-start, 2),
                           files_on_disk=sum(f.is_file() for f in dest.glob("*/*")))
            if isinstance(exc, Halt):
                event("failed", **details)
                raise
            if number > len(RETRY_DELAYS):
                event("deferred", nid=nid, **details)
                return None
            wait = RETRY_DELAYS[number-1]
            event("retry", wait_sec=wait, **details)
            sleep_until(time.time() + wait)


def outstanding(pending, completed):
    done = {(e["seq"], e["nid"]) for e in completed}
    if len(done) != len(completed) or not done.issubset({(n,i) for n,i,_ in pending}):
        raise Halt("checkpoint_mismatch")
    return [item for item in pending if item[:2] not in done]


def run(args):
    import fcntl
    lock = (OUTPUT/"run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = queue(ORIGINAL)
    events = history()
    completed = [e for e in events if e["phase"] == "accepted"]
    todo = outstanding(pending, completed)
    for e in completed:
        folder = OUTPUT/e["attempt"]/e["nid"]
        for f in e["files"]:
            file = folder/f["name"]
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != f["sha256"]:
                    raise Halt("existing_file_changed")
    print(json.dumps(dict(remaining=len(todo), done=len(completed), next=todo[0][0] if todo else None,
                          gap=[GAP,GAP+EXTRA], group=GROUP, rest=REST,
                          timeout_sec=COMMAND_TIMEOUT, retry_delays=RETRY_DELAYS)))
    if args.mode == "plan" or not todo:
        return
    can_continue(args.mode, events, args.confirm_recovery)
    sys.path.insert(0, str(X/"scripts"))
    import crawl_xhs as old
    env = old.opencli_env()
    env["OPENCLI_BROWSER_COMMAND_TIMEOUT"] = str(COMMAND_TIMEOUT)
    doctor = subprocess.run([old.NODE, old.OPENCLI_JS, "doctor"], env=env, capture_output=True,
                            text=True, timeout=60)
    output = doctor.stdout + doctor.stderr
    if doctor.returncode or env["OPENCLI_PROFILE"] not in output or "[OK] Extension: connected" not in output:
        raise Halt("browser_unavailable")
    due = resume_due(completed)
    deferred = []
    for offset, (seq,nid,url) in enumerate(todo,1):
        if args.mode == "pilot" and offset > 2:
            break
        sleep_until(due)
        fetched = fetch_note(old, env, seq, nid, url)
        n = len(completed) + offset
        due = time.time() + delay(n)
        if fetched is None:
            if args.mode == "pilot":
                raise Halt("pilot_timeout")
            deferred.append(seq)
            continue
        dest, result = fetched
        event("accepted", seq=seq, nid=nid, attempt=dest.name, next_at=due, **result)
    if deferred:
        event("incomplete", pending=deferred)
    else:
        event("complete" if args.mode == "run" or len(todo)<=2 else "pilot_complete")


def status():
    events = history()
    done = [r for r in events if r["phase"] == "accepted"]
    deferred = {e["seq"] for e in events if e["phase"] == "deferred"} - {e["seq"] for e in done}
    import fcntl
    with (OUTPUT/"run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            running = False
        except BlockingIOError:
            running = True
    next_time = None
    if running and events and events[-1]["phase"] == "retry":
        last = events[-1]
        next_time = datetime.fromtimestamp(last["timestamp"]+last["wait_sec"]).astimezone().isoformat(timespec="seconds")
    elif running and done and events[-1]["phase"] not in ("attempt", "failed", "deferred"):
        next_time = datetime.fromtimestamp(resume_due(done)).astimezone().isoformat(timespec="seconds")
    print(json.dumps(dict(running=running, next_time=next_time, deferred=sorted(deferred),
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
