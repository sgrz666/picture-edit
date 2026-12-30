"""Fetch verified ranges into a new model directory. Default mode only verifies."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time

LOCK = json.loads((Path(__file__).resolve().parents[1] / 'data/model.lock.json').read_bytes())
ROOT = Path(LOCK["root"])


def verify():
    for name, (size, sha) in LOCK["files"].items():
        p = ROOT / name
        with p.open("rb") as f:
            if p.stat().st_size != size or hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"checksum mismatch {name}")
        print(sha, name, flush=True)


def fetch():
    import requests

    ROOT.mkdir(exist_ok=False, parents=True)
    jobs, fds = [], {}
    chunk = 32 << 20
    for name, (size, _) in LOCK["files"].items():
        fds[name] = os.open(ROOT / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
        jobs.extend((name, a, min(size, a + chunk) - 1, size) for a in range(0, size, chunk))

    def part(job):
        name, a, b, size = job
        url = f"https://modelscope.cn/models/{LOCK['repository']}/resolve/master/{name}"
        for trial in range(12):
            try:
                r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=(8, 14))
                r.raise_for_status()
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {a}-{b}/{size}" or len(r.content) != b-a+1:
                    raise ValueError("range")
                if os.pwrite(fds[name], r.content, a) != len(r.content):
                    raise OSError("short write")
                return len(r.content)
            except requests.RequestException as e:
                if e.response is not None and e.response.status_code in (401, 403):
                    raise RuntimeError("access refused") from None
                print("retry", name, a, trial, type(e).__name__, flush=True)
                time.sleep(min(trial+1, 8))
        raise RuntimeError((name, a))

    start = time.monotonic()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        for n, future in enumerate(concurrent.futures.as_completed([pool.submit(part, j) for j in jobs]), 1):
            done += future.result()
            if n % 20 == 0 or n <= 4 or n == len(jobs):
                print(n, len(jobs), round(done / (1 << 20) / (time.monotonic()-start), 1), "MiB/s", flush=True)
    for fd in fds.values():
        os.fsync(fd)
        os.close(fd)


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        fetch()
    verify()
