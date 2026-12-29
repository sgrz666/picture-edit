"""One-shot progress or audited snapshot of the two worker ledgers. No scheduling."""
import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from contextlib import closing

import human_pairs_server as srv
from human_pairs_split import LOCAL, GUARD
from human_pairs20_inputs import require, read_json
from human_pairs_merge import merge

REMOTE = "/data/shangguanrz/pic-edit-experiments/SalArt-VQA缺陷检测与agy主动观察对照-20261226/人物20对服务器续跑-20261229T080200Z"
OPTIONS = ["-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=12"]


def progress(root, server):
    db_path = root / "output/ledger.sqlite"
    with closing(sqlite3.connect(db_path.as_uri()+"?mode=ro", uri=True, timeout=10)) as db:
        db.execute("BEGIN")
        if server:
            require(db.execute("SELECT 1 FROM sqlite_master WHERE sql=?", (GUARD,)).fetchone(), "Fence missing")
        rows = db.execute("SELECT seq,disposition FROM attempts ORDER BY seq,ordinal").fetchall()
        done = [seq for seq, d in rows if d == "scored"]
        pending = [seq for seq, d in rows if d is None]
        require(all((1 <= seq <= 140 if server else 141 <= seq <= 280) for seq, _ in rows),
                "A task is on the wrong machine")
        require(len(set(done)) == len(done), "Duplicate result")
        complete = [b for b, payload in db.execute("SELECT batch, report FROM batches ORDER BY batch,invocation")
                    if json.loads(payload)["status"] == "complete"
                    and (root / f"output/batch_{b:02d}_predictions.jsonl").exists()]
        first = 1 if server else 6
        require(complete == list(range(first, first+len(complete))), "Batch order drift")
        require(all(set(range((b-1)*28+1, b*28+1)) <= set(done) for b in complete), "Incomplete batch")
    last = json.loads((root / "report/supervisor_status.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    return dict(scored=len(done), active=pending, batches=complete,
                state="partition_complete" if len(complete) == 5 and not pending else last["state"],
                halted=[s for s, state in rows if state == "protocol_halt"],
                next_check=last["next_eligible_utc"])


def remote(cmd):
    shell = f'cd {REMOTE} && export PYTHONPATH="$PWD/runtime" OPENBLAS_NUM_THREADS=1 && python3 -B ac4/scripts/{cmd}'
    return subprocess.check_output(["ssh", *OPTIONS, "sg", shell], encoding="utf-8", timeout=180).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Verify and score all completed batches once")
    args = parser.parse_args()
    if sys.platform == "linux":
        print(json.dumps(progress(srv.RUN, True)))
        return
    pc = progress(LOCAL, False)
    node = json.loads(remote("human_pairs_progress.py"))
    print(json.dumps(dict(scored=pc["scored"]+node["scored"], total=280, windows=pc, server=node)), flush=True)
    if not args.collect:
        return
    n = max(node["batches"])
    fn = f"verified_through_{n:02d}.json"
    digest = remote(f"human_pairs_merge.py --export-server {n}").split()[0]
    require(re.fullmatch(r"[a-f0-9]{64}", digest), "Invalid export checksum")
    path = LOCAL / "report" / fn
    if not path.exists():
        subprocess.run(["scp", *OPTIONS, "-q", f"sg:{REMOTE}/ac4/runs/{Path(REMOTE).name}/report/{fn}",
                        str(path)], check=True, timeout=180)
    merge(path, digest, max(pc["batches"], default=5))


if __name__ == "__main__":
    main()
