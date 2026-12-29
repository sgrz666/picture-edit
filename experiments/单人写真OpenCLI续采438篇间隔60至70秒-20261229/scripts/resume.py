"""用上一版 OpenCLI 登录浏览器逐批搜索、下载第 63 至 500 篇。"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "单人笔记OpenCLI慢速续采-20261226" / "scripts"
PREV = ROOT.parent / "单人写真免登录下载500条间隔60至70秒-20261227" / "scripts"
sys.path[:0] = [str(OLD), str(PREV)]
import slow  # noqa: E402
import collect  # noqa: E402

BASE, TARGET = 62, 500
OUT = ROOT / "output"
slow.OUTPUT, slow.LOG, slow.STOP = OUT, OUT / "events.jsonl", ROOT / "PAUSE"
slow.GAP, slow.EXTRA = 60, 10
slow.BLOCKS += ("SECURITY BLOCK", "RISK CONTROL", "登录后查看", "请进行验证", "访问受限",
                "安全验证", "请求过于频繁", "/verify", "/sec_", "/punish")


def verify_base():
    for path, digest in [
        (OLD/"slow.py", "7bb57d7752294cab2ad678b61218a8e1a67f0d8c1a649ed847d523de03ef41de"),
        (slow.BRIDGE, "1fff1147b45eaef586e7a4a945dd496dc3330b08c28341c2b14bfdc002fd678b"),
        (PREV/"collect.py", "4bed12638616aba5d430d1c2d4d91e4809fd6a6dad8480d62f01a1cfca412c5d"),
        (PREV/"check.py", "dad38ab65cb27376f6b7ae060cb6b3d9ff190a416b6e0e1cbde51a53e9c0eab0"),
        (PREV/"history_index.py", "de400e389da61bdc3507d6b3b0e29c7dd3a4335b73a17ffbf19750a034cd3ce6"),
        (collect.OUT/"attempts.jsonl", "344e4209e79896f5f33a56430a0974c77bbed3dd2cd4f7cca4050f31581a7801"),
        (collect.OUT/collect.CONTINUATION/"attempts.jsonl",
         "cdc4db34b2285096d7f5e5a294f7e29f8727e0fcb77ff9404a7069af88ab2d9b"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise slow.Halt("dependency_changed")
    prior = collect.check()
    if (prior["running"] or prior["attempts"] != BASE or prior["results"] != BASE
            or prior["albums"] != 56 or prior["images"] != 534 or prior["videos"] != 3
            or prior["stop_reason"] != "risk_control"):
        raise slow.Halt("previous_batch_changed")
    attempts = [r for root in (collect.OUT, collect.OUT/collect.CONTINUATION)
                for r in collect.rows("attempts.jsonl", root)]
    seen = set(json.loads((collect.OUT/"private/existing.json").read_text()))
    seen.update(r["note_id"] for r in attempts)
    collect.bind_sources()
    import search_single_batch as search
    roots = [collect.X / x for x in search.DEFAULT_DEDUP_SUBDIRS] + [OLD.parent/"output"]
    existing, _ = search.scan_existing_note_ids(roots)
    seen.update(existing)
    for file in (collect.X/"免登录下载").rglob("approved_ids.txt"):
        seen.update(n for n in file.read_text().split() if search.NOTE_ID_RE.fullmatch(n))
    return seen, attempts[-1]["keyword"]


def browser():
    sys.path.insert(0, str(collect.X/"scripts"))
    import crawl_xhs as old
    env = old.opencli_env()
    if env["OPENCLI_PROFILE"] != os.environ.get("XHS_OPENCLI_PROFILE"):
        raise slow.Halt("profile_mismatch")
    env["OPENCLI_BROWSER_COMMAND_TIMEOUT"] = str(slow.COMMAND_TIMEOUT)
    doctor = subprocess.run([old.NODE, old.OPENCLI_JS, "doctor"], env=env, capture_output=True,
                            text=True, timeout=60)
    output = doctor.stdout + doctor.stderr
    if doctor.returncode or env["OPENCLI_PROFILE"] not in output or "[OK] Extension: connected" not in output:
        raise slow.Halt("browser_unavailable")
    return old, env


def discover(old, env, keyword, seen):
    import batch_xhs_download as links  # 仅调用 URL 解析函数
    cmd = [old.NODE, old.OPENCLI_JS, "xiaohongshu", "search", keyword, "--limit", "50",
           "--window", "background", "--trace", "off", "-f", "json"]
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=300)
    slow.check_restriction(proc.stderr)
    if proc.returncode or collect.SIGNAL.search(proc.stdout):
        slow.check_restriction(proc.stdout)
        raise slow.Halt("search_restricted" if collect.SIGNAL.search(proc.stdout) else "search_failed")
    data = json.loads(proc.stdout)
    if not isinstance(data, list) or not data:
        raise slow.Halt("empty_search")
    counts, items = collect.screen(data, seen, links.note_link)
    slow.event("search", keyword=keyword, returned=len(data), eligible=len(items), **counts)
    return items


def retry_media_error(func):
    # 复用旧版的同一个重试计数器，混合故障也最多尝试三次。
    def wrapped(*args):
        try:
            return func(*args)
        except slow.Halt as exc:
            if str(exc) in ("incomplete_download", "missing_file", "unexpected_file_count"):
                raise slow.NetworkTimeout(str(exc)) from exc
            raise
    return wrapped


def process(old, env, seen, keyword):
    start = collect.KEYWORDS.index(keyword)
    due = next_search = failures = 0
    seq = BASE
    for key in collect.KEYWORDS[start:]:
        slow.sleep_until(max(due, next_search))
        items = discover(old, env, key, seen)
        next_search = time.time() + 30
        for item in items:
            slow.sleep_until(due)
            seq += 1
            nid = item["note_id"]
            url = slow.checked_url(nid, item["normalized_url"])
            fetched = slow.fetch_note(old, env, seq, nid, url)
            due = time.time() + slow.delay(seq-BASE)
            if fetched is None:
                failures += 1
                if failures >= 3:
                    raise slow.Halt("three_consecutive_failures")
            else:
                dest, result = fetched
                failures = 0
                slow.event("accepted", seq=seq, nid=nid, attempt=dest.name, next_at=due, **result)
            if seq == BASE+2:
                if any(e["phase"] == "deferred" for e in slow.history()):
                    raise slow.Halt("pilot_incomplete")
                slow.event("pilot_complete")
            if seq == TARGET:
                slow.event("complete", attempted=seq-BASE)
                return
    raise slow.Halt("keywords_exhausted")


def status():
    import fcntl
    with (OUT/"run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            running = False
        except BlockingIOError:
            running = True
    events = slow.history()
    finished = [r for r in events if r["phase"] in ("accepted", "deferred")]
    starts = {}
    for r in events:
        if r["phase"] == "attempt":
            starts.setdefault(r["seq"], r)
    if (list(starts) != list(range(BASE+1, BASE+1+len(starts))) or len(starts)>TARGET-BASE
            or len({r["nid"] for r in starts.values()}) != len(starts)
            or [r["seq"] for r in finished] != list(starts)[:len(finished)]):
        raise slow.Halt("sequence_mismatch")
    done = [r for r in finished if r["phase"] == "accepted"]
    gaps = []
    for r in done:
        folder = OUT/r["attempt"]/r["nid"]
        if (starts[r["seq"]]["nid"] != r["nid"] or len(list(folder.iterdir())) != len(r["files"])
                or any((folder/f["name"]).stat().st_size != f["bytes"] for f in r["files"])):
            raise slow.Halt("file_mismatch")
        if r["seq"]+1 in starts:
            gap = starts[r["seq"]+1]["timestamp"] - r["timestamp"]
            if gap < 59.99 or starts[r["seq"]+1]["timestamp"] < r["next_at"]-0.01:
                raise slow.Halt("interval_mismatch")
            gaps.append(round(gap, 2))
    counts = Counter(e["status"] for e in done)
    images = sum(e["accepted_images"] for e in done)
    print(json.dumps(dict(checked=datetime.now().astimezone().isoformat(), running=running,
          attempted=BASE+len(starts), remaining=TARGET-BASE-len(starts), new_accepted=len(done),
          new_images=images, images=534+images, albums=56+counts["verified"],
          videos=3+counts["video_excluded"], deferred=len(finished)-len(done),
          retries=sum(e["phase"]=="retry" for e in events), last=events[-1]["phase"] if events else None,
          reason=events[-1].get("reason") if events else None, last_gap=gaps[-1] if gaps else None,
          next_earliest=datetime.fromtimestamp(done[-1]["next_at"]).astimezone().isoformat()
          if running and done else None), ensure_ascii=False))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["plan", "run", "status"])
    mode = parser.parse_args().mode
    if mode == "status":
        status()
        return
    seen, keyword = verify_base()
    print(json.dumps(dict(first=BASE+1, remaining=TARGET-BASE, excluded=len(seen),
                          keyword=keyword, gap=[60,70], group=slow.GROUP, rest=slow.REST),ensure_ascii=False))
    if mode == "plan":
        return
    import fcntl
    slow.parse_result = retry_media_error(slow.parse_result)
    slow.verify = retry_media_error(slow.verify)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if slow.LOG.exists():
            raise SystemExit("existing_session")
        try:
            slow.sleep_until(0)
            slow.event("started", pid=os.getpid(), base=BASE, target=TARGET)
            old, env = browser()
            process(old, env, seen, keyword)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, slow.Halt) else type(exc).__name__
            slow.event("stopped", reason=reason)
            raise SystemExit(2) from None


if __name__ == "__main__":
    main()
