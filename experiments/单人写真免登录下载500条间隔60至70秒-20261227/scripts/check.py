"""只读核查当前批次的下载间隔、重复笔记、文件数和停止位置，不请求小红书。"""
from datetime import datetime
import json
import os
from pathlib import Path

from history_index import OUT


def rows(name):
    p = OUT / name
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def check():
    start = json.loads((OUT/"started.json").read_text())
    summary = OUT/"summary.json"
    end = json.loads(summary.read_text()) if summary.exists() else None
    results = rows("results.jsonl")
    attempts = rows("attempts.jsonl")
    previous = set(json.loads((OUT/"private/existing.json").read_text()))
    ids = {r["note_id"] for r in attempts}
    if previous & ids or len(ids) != len(attempts) or len(ids) > start["target"]:
        raise ValueError("duplicate or excess attempts")
    if len(attempts)-len(results) not in (0,1):
        raise ValueError("missing attempt or result")
    waits, slow, images, albums, videos = [], 0, 0, 0, 0
    for i, result in enumerate(results):
        attempt = attempts[i]
        if result["seq"] != i+1 or attempt["seq"] != i+1 or result["note_id"] != attempt["note_id"]:
            raise ValueError("queue mismatch")
        if result["stop"] and len(attempts) != i+1:
            raise ValueError("continued after stop")
        if i+1 < len(attempts):
            wait = (datetime.fromisoformat(attempts[i+1]["utc"]) - datetime.fromisoformat(result["utc"])).total_seconds()
            if wait < 59.99 or not 60 <= result["wait_sec"] <= 70:
                raise ValueError("invalid download interval")
            waits.append(wait)
            slow += int(wait > 70.1)
        if result["stop"]:
            continue
        if result["status"] == "video_skipped":
            videos += 1
            continue
        folder = OUT/"images"/result["note_id"]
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
    if end and end["stop_reason"] == "completed" and albums+videos != start["target"]:
        raise ValueError("incomplete result")
    pid = start["pid"]
    running = Path(f"/proc/{pid}/cwd").resolve() == Path(__file__).resolve().parents[1]
    return dict(pid=pid, running=running, started=start["start"], checked_at=datetime.now().astimezone().isoformat(),
                target=start["target"], attempts=len(attempts), results=len(results), albums=albums,
                videos=videos, images=images, keywords=len(rows("search.jsonl")),
                min_wait_sec=min(waits, default=None), max_wait_sec=max(waits, default=None),
                longer_than_70s=slow, last_status=results[-1]["status"] if results else None,
                stop_reason=end["stop_reason"] if end else None)


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(check(), indent=2))
