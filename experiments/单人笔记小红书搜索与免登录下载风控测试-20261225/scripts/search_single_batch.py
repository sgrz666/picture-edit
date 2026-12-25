"""在 sg 上按规则慢速使用 OpenCLI 搜索单人笔记，并跨历史根目录按 note_id 去重。

产出：
- private/candidates_raw.json（含完整链接与 xsec_token，0600 权限，禁止入库或打印）
- review_candidates.jsonl（脱敏元数据：仅含 note_id、关键词、排名、作者、点赞、标题，供 Agent 初筛）
- search_summary.json（搜索统计、间隔配置、停止原因）
"""
import argparse
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit


NOTE_ID_RE = re.compile(r"([0-9a-f]{24})")
DIR_PAT = re.compile(r"^(?:\d+_)?([0-9a-f]{24})$")
FILE_PAT = re.compile(r"^([0-9a-f]{24})(?:_|\.)")
STOP_PAT = re.compile(
    r"SECURITY_BLOCK|AUTH_REQUIRED|RATE_LIMITED|CAPTCHA|LOGIN_REQUIRED|PLATFORM_BLOCKED|NEED_LOGIN|website-login|验证过于频繁",
    re.IGNORECASE,
)

DEFAULT_XHS_BASE = Path("/data/shangguanrz/xiaohongshu")
DEFAULT_DEDUP_SUBDIRS = [
    "raw-picures",
    "raw-vedio",
    "author",
    "downloads",
    "oneman",
    "two-man-data",
    "免登录下载",
]


def note_link(url):
    """校验小红书笔记链接并标准化为 /explore/<24hex>，原样保留查询串。"""
    if not isinstance(url, str) or re.search(r"[\s\x00-\x1f\\]", url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    match = re.fullmatch(r"/(search_result|explore)/([a-f0-9]{24})/?", parts.path)
    if not match or parts.scheme != "https" or parts.netloc != "www.xiaohongshu.com":
        return None
    if re.search(
        r"(?i)://|xhslink\.(com|cn)/|www\.(xiaohongshu|rednote)\.com/",
        parts.query + parts.fragment,
    ):
        return None
    tokens = parse_qs(parts.query, keep_blank_values=True).get("xsec_token", [])
    if len(tokens) != 1 or tokens[0].strip().lower() in ("", "null", "undefined"):
        return None
    route, nid = match.groups()
    return nid, route, parts._replace(path="/explore/" + nid).geturl()


def load_runtime_env(env_path: Path):
    cfg = {}
    if not env_path.is_file():
        return cfg
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def scan_existing_note_ids(roots):
    """扫描历史目录中已落地的 24 位 note_id（非空目录或 <note_id>_* 文件）。"""
    have = set()
    scanned = []
    for root_dir in roots:
        root_dir = Path(root_dir)
        if not root_dir.is_dir():
            continue
        scanned.append(str(root_dir))
        for cur, dirs, files in os.walk(root_dir):
            for d in dirs:
                m = DIR_PAT.match(d)
                if m:
                    full = os.path.join(cur, d)
                    try:
                        if os.listdir(full):
                            have.add(m.group(1))
                    except OSError:
                        pass
            for f in files:
                m = FILE_PAT.match(f)
                if m:
                    have.add(m.group(1))
    return have, scanned


def build_opencli_cmd(keyword, limit, rt_cfg):
    node = rt_cfg.get("XHS_NODE")
    opencli_js = rt_cfg.get("XHS_OPENCLI_JS")
    env = dict(os.environ)
    if rt_cfg.get("XHS_OPENCLI_PROFILE"):
        env["OPENCLI_PROFILE"] = rt_cfg["XHS_OPENCLI_PROFILE"]
    env["OPENCLI_WINDOW"] = "background"

    if node and opencli_js and Path(node).exists() and Path(opencli_js).exists():
        env["PATH"] = f"{Path(node).parent}:{env.get('PATH', '')}"
        cmd = [
            node,
            opencli_js,
            "xiaohongshu",
            "search",
            keyword,
            "--limit",
            str(limit),
            "--window",
            "background",
            "--trace",
            "off",
            "-f",
            "json",
        ]
        return cmd, env

    cli = Path.home() / ".agent-reach/tools/npm-global/bin/opencli"
    node_bin = Path.home() / ".minimax-code/runtime/node-v24.19.0-linux-x64/bin"
    if node_bin.exists():
        env["PATH"] = f"{node_bin}:{env.get('PATH', '')}"
    cmd = [
        str(cli) if cli.exists() else "opencli",
        "xiaohongshu",
        "search",
        keyword,
        "--limit",
        str(limit),
        "--window",
        "background",
        "--trace",
        "off",
        "-f",
        "json",
    ]
    return cmd, env


def search_one_keyword(keyword, limit, rt_cfg, timeout=180):
    cmd, env = build_opencli_cmd(keyword, limit, rt_cfg)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    elapsed = round(time.time() - t0, 2)
    combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
    m_stop = STOP_PAT.search(combined)
    if proc.returncode != 0 or m_stop:
        reason = m_stop.group(0) if m_stop else f"rc_{proc.returncode}"
        return None, {
            "keyword": keyword,
            "ok": False,
            "rc": proc.returncode,
            "reason": reason,
            "elapsed_sec": elapsed,
            "stderr_head": (proc.stderr or "").strip()[:300],
        }
    try:
        rows = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None, {
            "keyword": keyword,
            "ok": False,
            "rc": proc.returncode,
            "reason": "invalid_json",
            "elapsed_sec": elapsed,
            "stdout_head": (proc.stdout or "").strip()[:300],
        }
    if not isinstance(rows, list) or not rows:
        return None, {
            "keyword": keyword,
            "ok": False,
            "rc": proc.returncode,
            "reason": "empty_result",
            "elapsed_sec": elapsed,
        }
    return rows, {
        "keyword": keyword,
        "ok": True,
        "rc": proc.returncode,
        "returned": len(rows),
        "elapsed_sec": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("keywords", nargs="+", help="单人搜索关键词列表")
    ap.add_argument("--out-dir", required=True, help="本轮输出目录")
    ap.add_argument("--limit", type=int, default=100, help="每个关键词请求上限")
    ap.add_argument("--sleep", type=float, default=25.0, help="关键词之间最小停顿秒数（建议 >=22s）")
    ap.add_argument("--jitter", type=float, default=5.0, help="关键词之间额外随机抖动秒数 [0, jitter]")
    ap.add_argument("--target-new", type=int, default=0, help="累计净新增达到该数量即提前收工（0=搜完全部词）")
    ap.add_argument("--resume", action="store_true", help="若 qXX.json 已存在则直接复用，跳过重复搜索")
    ap.add_argument("--xhs-base", default=str(DEFAULT_XHS_BASE), help="历史采集根目录")
    ap.add_argument("--extra-dedup-roots", nargs="*", default=[], help="额外去重目录")
    args = ap.parse_args()

    os.umask(0o077)
    out_dir = Path(args.out_dir)
    priv_dir = out_dir / "private"
    raw_dir = priv_dir / "raw_by_keyword"
    raw_dir.mkdir(parents=True, exist_ok=True)

    xhs_base = Path(args.xhs_base)
    rt_cfg = load_runtime_env(xhs_base / "runtime.env")
    dedup_roots = [xhs_base / sub for sub in DEFAULT_DEDUP_SUBDIRS] + [
        Path(p) for p in args.extra_dedup_roots
    ]
    existing_ids, scanned_roots = scan_existing_note_ids(dedup_roots)
    print(f"[dedup] scanned {len(scanned_roots)} roots, existing_note_ids={len(existing_ids)}", flush=True)

    kw_reports = []
    merged = {}
    stop_reason = None
    t_start = time.time()

    for idx, kw in enumerate(args.keywords):
        q_file = raw_dir / f"q{idx + 1:02d}.json"
        if args.resume and q_file.is_file():
            rows = json.loads(q_file.read_text(encoding="utf-8"))
            info = {
                "keyword": kw,
                "ok": True,
                "rc": 0,
                "returned": len(rows),
                "elapsed_sec": 0.0,
                "resumed": True,
            }
            src_ts = q_file.stat().st_mtime
        else:
            print(f"[search {idx + 1}/{len(args.keywords)}] keyword={kw!r}", flush=True)
            rows, info = search_one_keyword(kw, args.limit, rt_cfg)
            if rows is None:
                kw_reports.append(info)
                stop_reason = f"keyword_{idx + 1}_{info['reason']}"
                print(f"[stop] keyword={kw!r} failed: {info}", flush=True)
                break
            raw_dir.mkdir(parents=True, exist_ok=True)
            q_file.write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            src_ts = time.time()

        valid_token = 0
        dup_in_batch = 0
        dup_existing = 0
        added = 0
        for r in rows:
            link = note_link(r.get("url"))
            if not link:
                continue
            valid_token += 1
            nid, route, normalized = link
            if nid in existing_ids:
                dup_existing += 1
                continue
            if nid in merged:
                dup_in_batch += 1
                continue
            merged[nid] = {
                "note_id": nid,
                "keyword": kw,
                "rank": r.get("rank"),
                "author": r.get("author") or "",
                "likes": str(r.get("likes") or ""),
                "title": (r.get("title") or "").strip(),
                "route": route,
                "url": r.get("url"),
                "normalized_url": normalized,
                "searched_ts": round(src_ts, 2),
            }
            added += 1

        info.update(
            valid_token=valid_token,
            dup_existing=dup_existing,
            dup_in_batch=dup_in_batch,
            new_added=added,
        )
        kw_reports.append(info)
        tag = "resumed" if info.get("resumed") else f"{info['elapsed_sec']}s"
        print(
            f"[search {idx + 1}/{len(args.keywords)}] returned={info['returned']} "
            f"valid_token={valid_token} dup_existing={dup_existing} new={added} "
            f"total_new={len(merged)} ({tag})",
            flush=True,
        )
        if args.target_new > 0 and len(merged) >= args.target_new:
            print(f"[target] reached {len(merged)} >= {args.target_new}, stopping search early", flush=True)
            break
        if not info.get("resumed") and idx < len(args.keywords) - 1 and args.sleep > 0:
            delay = args.sleep + (random.uniform(0.0, args.jitter) if args.jitter > 0 else 0.0)
            time.sleep(delay)

    candidates = list(merged.values())
    (priv_dir / "candidates_raw.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "keywords": args.keywords,
                "sleep_sec": args.sleep,
                "items": candidates,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    review_path = out_dir / "review_candidates.jsonl"
    with review_path.open("w", encoding="utf-8") as f:
        for i, item in enumerate(candidates, 1):
            sanitized = {
                "idx": i,
                "note_id": item["note_id"],
                "keyword": item["keyword"],
                "rank": item["rank"],
                "author": item["author"],
                "likes": item["likes"],
                "title": item["title"],
                "route": item["route"],
            }
            f.write(json.dumps(sanitized, ensure_ascii=False) + "\n")

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "keywords_requested": len(args.keywords),
        "keywords_completed": sum(1 for r in kw_reports if r.get("ok")),
        "sleep_sec": args.sleep,
        "limit_per_keyword": args.limit,
        "scanned_dedup_roots": scanned_roots,
        "existing_note_ids": len(existing_ids),
        "total_raw_returned": sum(r.get("returned", 0) for r in kw_reports),
        "total_valid_token": sum(r.get("valid_token", 0) for r in kw_reports),
        "total_new_unique": len(candidates),
        "stop_reason": stop_reason,
        "elapsed_sec": round(time.time() - t_start, 2),
        "per_keyword": kw_reports,
    }
    (out_dir / "search_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] new_unique={len(candidates)} stop_reason={stop_reason}", flush=True)
    return 0 if candidates and stop_reason is None else 1


if __name__ == "__main__":
    sys.exit(main())
