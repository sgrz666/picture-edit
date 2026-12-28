"""只读核查当前批次的下载间隔、重复笔记、文件数和停止位置，不请求小红书。"""
from datetime import datetime
import json
import os
from pathlib import Path

from history_index import OUT

CONTINUATION = "续采-026"


def rows(name, root):
    p = root / name
    if not p.exists():
        return []
    with p.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def check():
    dest = OUT/CONTINUATION if (OUT/CONTINUATION/"started.json").exists() else OUT
    start = json.loads((dest/"started.json").read_text())
    summary = dest/"summary.json"
    end = json.loads(summary.read_text()) if summary.exists() else None
    results = rows("results.jsonl", OUT)
    attempts = rows("attempts.jsonl", OUT)
    keywords = len(rows("search.jsonl", OUT))
    if dest != OUT:
        if (len(attempts) != 25 or len(results) != 25 or results[-1]["stop"] != "page_error"
                or results[-1]["redirect"] != "404" or results[-1]["error_code"] is not None):
            raise ValueError("unexpected parent run")
        results[-1].update(stop=None, failure="not_found")
        results.extend(rows("results.jsonl", dest))
        attempts.extend(rows("attempts.jsonl", dest))
        keywords += len(rows("search.jsonl", dest))
    retries = rows("retries.jsonl", dest)
    retry_counts = {}
    for retry in retries:
        seq = retry["seq"]
        if (not 1 <= seq <= len(attempts) or retry["note_id"] != attempts[seq-1]["note_id"]
                or retry["trial"] != retry_counts.get(seq, 0)+1 or retry["trial"] > 2
                or not 60 <= retry["wait_sec"] <= 70
                or retry["failure"] not in {"page_error","timeout","detail_failed","cdn_error","album_incomplete"}):
            raise ValueError("invalid retry")
        retry_counts[seq] = retry["trial"]
    previous = set(json.loads((OUT/"private/existing.json").read_text()))
    ids = {r["note_id"] for r in attempts}
    if previous & ids or len(ids) != len(attempts) or len(ids) > start["target"]:
        raise ValueError("duplicate or excess attempts")
    if len(attempts)-len(results) not in (0,1):
        raise ValueError("missing attempt or result")
    waits, slow, images, albums, videos = [], 0, 0, 0, 0
    skipped = streak = 0
    for i, result in enumerate(results):
        attempt = attempts[i]
        if result["seq"] != i+1 or attempt["seq"] != i+1 or result["note_id"] != attempt["note_id"]:
            raise ValueError("queue mismatch")
        if result["stop"] and len(attempts) != i+1:
            raise ValueError("continued after stop")
        if i+1 < len(attempts) and not (dest != OUT and i+1 == 25):
            wait = (datetime.fromisoformat(attempts[i+1]["utc"]) - datetime.fromisoformat(result["utc"])).total_seconds()
            if wait < 59.99 or not 60 <= result["wait_sec"] <= 70:
                raise ValueError("invalid download interval")
            waits.append(wait)
            slow += int(wait > 70.1)
        trial = retry_counts.get(i+1, 0)+1
        if result.get("trial", 1) != trial:
            raise ValueError("retry ledger mismatch")
        if result["stop"] and result["stop"] != "three_consecutive_failures":
            continue
        if result.get("failure"):
            skipped += 1
            streak += 1
            if (result["failure"] != "not_found" and trial != 3
                    or (streak >= 3) != (result["stop"] == "three_consecutive_failures")):
                raise ValueError("invalid skip")
            continue
        streak = 0
        if result["status"] == "video_skipped":
            videos += 1
            continue
        root = OUT if i < 25 else dest
        folder = root/("images" if trial == 1 else f"images_try{trial}")/result["note_id"]
        files = list(folder.glob("*.jpeg"))
        if (not result["id_match"] or not result["complete_album"] or result["images_corrupt"]
                or result["images_expected"] != len(files) or len(files) != result["images_verified"]
                or sum(f.stat().st_size for f in files) != result["total_bytes"]):
            raise ValueError(f"album mismatch at {i+1}")
        albums += 1
        images += len(files)
    if end and (end["attempts"],end["albums"],end["images"],end["videos"]) != (
            len(attempts),albums,images,videos):
        raise ValueError("summary mismatch")
    if end and end.get("skipped", 0) != skipped:
        raise ValueError("skip count mismatch")
    if end and end["stop_reason"] == "completed" and albums+videos+skipped != start["target"]:
        raise ValueError("incomplete result")
    pid = start["pid"]
    running = Path(f"/proc/{pid}/cwd").resolve() == Path(__file__).resolve().parents[1]
    return dict(pid=pid, running=running, started=start["start"], checked_at=datetime.now().astimezone().isoformat(),
                target=start["target"], attempts=len(attempts), results=len(results), albums=albums,
                videos=videos, images=images, keywords=keywords, skipped=skipped, retries=len(retries),
                last_utc=results[-1]["utc"] if results else None, consecutive_failures=streak,
                min_wait_sec=min(waits, default=None), max_wait_sec=max(waits, default=None),
                longer_than_70s=slow, last_status=results[-1]["status"] if results else None,
                last_failure=results[-1].get("failure") if results else None,
                stop_reason=end["stop_reason"] if end else None)


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(check(), indent=2))
