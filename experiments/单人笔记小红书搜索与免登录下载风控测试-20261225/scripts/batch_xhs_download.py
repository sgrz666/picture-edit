"""将审核通过的笔记清单交给 XHS-Downloader 2.9 免登录下载整篇图集，实测风控边界。

特性：
- 全程免 Cookie（discard_cookies=True，检测到任意 Cookie 头立即报错中止）；
- 自动将 /search_result/<id> 标准化为 /explore/<id> 并原样保留 xsec_token；
- 仅下载图文全部图片（跳过视频），逐张 PIL 真解码验收并记录尺寸/哈希/体积；
- 风控硬熔断（captcha/verify/login/sec/punish 跳转，或 HTTP 403/429/461/471）立即停止；
- 连续失败软熔断（连续 >= max_consec_fail 条异常/404/空详情）立即停止；
- 结果日志与 summary 严禁写入完整 URL 或 xsec_token。
"""
import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit


DEFAULT_VENDOR = Path(
    "/data/shangguanrz/pic-edit-experiments/4.two-man/双人姿态小红书搜索与免登录下载验证-20261225/vendor/xhs"
)
RISK_REDIRECTS = {"captcha", "verify", "login", "sec_path", "punish"}
RISK_HTTP_CODES = {403, 429, 461, 471}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".avif", ".bmp"}


def note_link(url):
    """校验笔记链接并将 /search_result/<id> 标准化为 /explore/<id>，原样保留查询串。"""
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


def load_approved_queue(candidates_raw_path: Path, approved_ids_path: Path, limit: int = 0):
    raw_doc = json.loads(candidates_raw_path.read_text(encoding="utf-8"))
    items = raw_doc.get("items") if isinstance(raw_doc, dict) else raw_doc
    by_id = {}
    for it in items:
        nid = it.get("note_id")
        if nid and nid not in by_id:
            by_id[nid] = it

    text = approved_ids_path.read_text(encoding="utf-8").strip()
    if text.startswith("[") or text.startswith("{"):
        obj = json.loads(text)
        if isinstance(obj, dict):
            ids = obj.get("approved_ids") or obj.get("note_ids") or []
        else:
            ids = [x["note_id"] if isinstance(x, dict) else str(x) for x in obj]
    else:
        ids = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]

    queue = []
    seen = set()
    missing = []
    invalid = []
    for nid in ids:
        if nid in seen:
            continue
        seen.add(nid)
        it = by_id.get(nid)
        if not it:
            missing.append(nid)
            continue
        link = note_link(it.get("url"))
        if not link:
            invalid.append(nid)
            continue
        queue.append(
            {
                "note_id": nid,
                "keyword": it.get("keyword", ""),
                "route": link[1],
                "url": it.get("url"),
                "normalized_url": link[2],
                "searched_ts": it.get("searched_ts"),
            }
        )
    if limit > 0:
        queue = queue[:limit]
    return queue, missing, invalid


def find_note_image_files(images_root: Path, note_id: str):
    """兼容 folder_mode=True (images/<note_id>/*) 和平铺模式 (images/<note_id>_*.*)。"""
    files = []
    sub = images_root / note_id
    if sub.is_dir():
        for p in sorted(sub.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                files.append(p)
    if not files and images_root.is_dir():
        for p in sorted(images_root.glob(f"{note_id}_*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                files.append(p)
    return files


def verify_note_images(images_root: Path, note_id: str, expected_count: int):
    from PIL import Image

    files = find_note_image_files(images_root, note_id)
    if not files:
        return {
            "status": "missing_image",
            "images_expected": expected_count,
            "images_verified": 0,
            "images_corrupt": 0,
            "total_bytes": 0,
        }

    verified = []
    corrupt = 0
    total_bytes = 0
    for p in files:
        try:
            with Image.open(p) as im:
                im.load()
                w, h = im.size
                fmt = im.format
            raw = p.read_bytes()
            sz = len(raw)
            total_bytes += sz
            verified.append(
                {
                    "file": p.name,
                    "width": w,
                    "height": h,
                    "format": fmt,
                    "bytes": sz,
                    "sha256": hashlib.sha256(raw).hexdigest()[:16],
                }
            )
        except Exception:
            corrupt += 1

    if not verified or corrupt > 0:
        return {
            "status": "corrupt_image" if corrupt > 0 else "missing_image",
            "images_expected": expected_count,
            "images_verified": len(verified),
            "images_corrupt": corrupt,
            "total_bytes": total_bytes,
        }

    return {
        "status": "verified",
        "images_expected": expected_count,
        "images_verified": len(verified),
        "images_corrupt": 0,
        "complete_album": (expected_count > 0 and len(verified) == expected_count),
        "total_bytes": total_bytes,
        "first_size": [verified[0]["width"], verified[0]["height"]],
    }


def classify_redirect(location: str) -> dict:
    """仅按跳转路径和数字 error_code 分类，不读取/不记录任何 token 或哈希。"""
    try:
        parts = urlsplit(location or "")
    except ValueError:
        return {"redirect": "other"}
    path = (parts.path or "").lower()
    if "captcha" in path:
        kind = "captcha"
    elif "verify" in path:
        kind = "verify"
    elif "login" in path:
        kind = "login"
    elif "/sec_" in path or "/security" in path or "punish" in path:
        kind = "sec_path"
    elif "/404" in path or path.endswith("404"):
        kind = "404"
    elif "error" in path:
        kind = "error"
    else:
        kind = "other"

    segs = [s for s in parts.path.split("/") if s][:3]
    masked = []
    for s in segs:
        if s.lower().startswith("sec_"):
            masked.append("sec_<masked>")
        elif len(s) >= 16 and re.fullmatch(r"[A-Za-z0-9_-]+", s):
            masked.append("<id>")
        else:
            masked.append(s)
    info = {"redirect": kind, "redirect_path": "/" + "/".join(masked)}

    qs = parse_qs(parts.query, keep_blank_values=False)
    for key in ("error_code", "code", "errcode"):
        vals = qs.get(key)
        if vals and re.fullmatch(r"-?\d{1,12}", vals[0].strip()):
            info["redirect_error_code"] = vals[0].strip()
            break
    return info


def detect_risk_control(stats: dict):
    """判断是否命中明确风控信号（返回原因字符串或 None）。"""
    redir = stats.get("redirect")
    if redir in RISK_REDIRECTS:
        return f"redirect_{redir}"
    page_http = stats.get("page_http")
    if page_http in RISK_HTTP_CODES:
        return f"page_http_{page_http}"
    for code in stats.get("cdn_http_codes") or []:
        if code in RISK_HTTP_CODES:
            return f"cdn_http_{code}"
    return None


def watch_client(client, stats: dict, kind: str):
    """强制匿名无 Cookie、开启证书校验、禁止跟随跳转，并记录 HTTP 状态码。"""
    client.verify = True
    client.discard_cookies = True
    client.allow_redirects = False
    original = client.request

    async def request(method, url, **kwargs):
        if client.cookies or kwargs.get("cookies") or "cookie" in {
            key.lower()
            for headers in (client.headers, kwargs.get("headers") or {})
            for key in headers
        }:
            raise RuntimeError("unexpected_cookie")
        try:
            response = await original(method, url, **kwargs)
        except Exception as exc:
            stats[kind + "_error"] = type(exc).__name__
            raise
        if kind == "cdn":
            stats.setdefault("cdn_http_codes", []).append(response.status_code)
            stats["cdn_http_last"] = response.status_code
        else:
            stats[kind + "_http"] = response.status_code
        if "location" in response.headers:
            stats.update(classify_redirect(response.headers["location"]))
        return response

    client.request = request


async def download_one_note(api, item: dict, images_root: Path):
    nid = item["note_id"]
    normalized = item["normalized_url"]
    t0 = time.time()
    response = await api.post(
        "/xhs/detail",
        json={
            "url": normalized,
            "download": True,
            "check_record": False,
        },
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data") or {}
    row = {
        "note_id": nid,
        "keyword": item.get("keyword", ""),
        "route": item.get("route", ""),
        "elapsed_sec": round(time.time() - t0, 2),
        "id_match": data.get("作品ID") == nid,
    }
    if not row["id_match"]:
        row["status"] = "id_mismatch" if data else "no_detail"
        return row
    row["type"] = data.get("作品类型", "")
    urls = data.get("下载地址") or []
    row["media_count"] = len(urls)
    if row["type"] == "视频":
        row["status"] = "video_skipped"
        return row
    row.update(verify_note_images(images_root, nid, len(urls)))
    return row


def load_already_done_ids(results_path: Path):
    done = set()
    if not results_path.is_file():
        return done
    for line in results_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("note_id") and obj.get("status") in ("verified", "video_skipped"):
            done.add(obj["note_id"])
    return done


def append_jsonl(path: Path, obj: dict):
    line = json.dumps(obj, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, file=sys.__stdout__, flush=True)


async def run_batch(args, queue):
    sys.path.insert(0, str(Path(args.xhs_vendor)))
    from fastapi import FastAPI
    import httpx
    from source import XHS
    from source.module import generate_auth_token

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    images_root = out_dir / "images"
    already_done = load_already_done_ids(results_path) if args.resume else set()

    stats = {}
    t_start = time.time()
    consec_fail = 0
    stop_reason = None
    first_anomaly_at = None

    counters = {
        "queued": len(queue),
        "skipped_resume": 0,
        "attempted": 0,
        "verified_notes": 0,
        "complete_album_notes": 0,
        "total_images_verified": 0,
        "total_bytes": 0,
        "video_skipped": 0,
        "isolated_404": 0,
        "other_failed": 0,
        "risk_control_hits": 0,
    }

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        async with XHS(
            work_path=str(out_dir),
            folder_name="images",
            cookie="",
            name_format="作品ID",
            folder_mode=True,
            max_retry=0,
            avg_delay=args.avg_delay,
            image_format="JPEG",
            image_download=True,
            video_download=False,
            cover_download=False,
            live_download=False,
            download_record=False,
        ) as xhs:
            partial_dir = out_dir / "partial"
            partial_dir.mkdir(exist_ok=True)
            xhs.downloader.temp = partial_dir
            watch_client(xhs.manager.request_client, stats, "page")
            watch_client(xhs.manager.download_client, stats, "cdn")
            app = FastAPI()
            xhs.setup_routes(app)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost",
                trust_env=False,
            ) as api:
                if (await api.post("/xhs/detail", json={"url": ""})).status_code != 403:
                    raise RuntimeError("api_auth_check_failed")
                api.headers["Authorization"] = "Bearer " + generate_auth_token()

                for seq, item in enumerate(queue, 1):
                    nid = item["note_id"]
                    if nid in already_done:
                        counters["skipped_resume"] += 1
                        continue
                    stats.clear()
                    counters["attempted"] += 1
                    try:
                        row = await download_one_note(api, item, images_root)
                    except Exception as exc:
                        row = {
                            "note_id": nid,
                            "keyword": item.get("keyword", ""),
                            "route": item.get("route", ""),
                            "status": "exception",
                            "cause": type(exc).__name__,
                        }

                    risk = detect_risk_control(stats)
                    record_row = {
                        "seq": seq,
                        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        **row,
                        "page_http": stats.get("page_http"),
                        "cdn_http_count": len(stats.get("cdn_http_codes") or []),
                        "cdn_http_non200": [
                            c for c in (stats.get("cdn_http_codes") or []) if c != 200
                        ],
                    }
                    if item.get("searched_ts"):
                        record_row["token_age_sec"] = round(time.time() - float(item["searched_ts"]), 1)
                    if "redirect" in stats:
                        record_row["redirect"] = stats["redirect"]
                    if "redirect_path" in stats:
                        record_row["redirect_path"] = stats["redirect_path"]
                    if "redirect_error_code" in stats:
                        record_row["redirect_error_code"] = stats["redirect_error_code"]
                    if "page_error" in stats:
                        record_row["page_error"] = stats["page_error"]
                    if "cdn_error" in stats:
                        record_row["cdn_error"] = stats["cdn_error"]
                    if risk:
                        record_row["risk_signal"] = risk

                    if row["status"] == "verified":
                        consec_fail = 0
                        counters["verified_notes"] += 1
                        if row.get("complete_album"):
                            counters["complete_album_notes"] += 1
                        counters["total_images_verified"] += row.get("images_verified", 0)
                        counters["total_bytes"] += row.get("total_bytes", 0)
                    elif row["status"] == "video_skipped":
                        counters["video_skipped"] += 1
                    else:
                        if first_anomaly_at is None:
                            first_anomaly_at = counters["attempted"]
                        consec_fail += 1
                        if stats.get("redirect") == "404":
                            counters["isolated_404"] += 1
                        else:
                            counters["other_failed"] += 1

                    append_jsonl(results_path, record_row)

                    if risk:
                        counters["risk_control_hits"] += 1
                        stop_reason = f"risk_control:{risk}:at_attempt_{counters['attempted']}"
                        break
                    if row.get("cause") == "RuntimeError" and "unexpected_cookie" in str(row):
                        stop_reason = "unexpected_cookie"
                        break
                    if args.max_consec_fail > 0 and consec_fail >= args.max_consec_fail:
                        stop_reason = f"consec_fail:{consec_fail}:at_attempt_{counters['attempted']}"
                        break

                    if seq < len(queue) and (args.extra_gap > 0 or args.extra_jitter > 0):
                        delay = args.extra_gap + (
                            random.uniform(0.0, args.extra_jitter) if args.extra_jitter > 0 else 0.0
                        )
                        await asyncio.sleep(delay)

    elapsed = round(time.time() - t_start, 2)
    summary = {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "avg_delay": args.avg_delay,
        "extra_gap": args.extra_gap,
        "extra_jitter": args.extra_jitter,
        "max_consec_fail": args.max_consec_fail,
        "stop_reason": stop_reason or "completed_all",
        "first_anomaly_at_attempt": first_anomaly_at,
        "elapsed_sec": elapsed,
        "avg_sec_per_attempt": round(elapsed / counters["attempted"], 2)
        if counters["attempted"]
        else 0.0,
        **counters,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), file=sys.__stdout__, flush=True)
    return 0 if stop_reason is None else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates-raw", required=True, help="search_single_batch 产出的 private/candidates_raw.json")
    ap.add_argument("--approved-ids", required=True, help="审核通过的 note_id 清单（每行一个或 JSON）")
    ap.add_argument("--out-dir", required=True, help="下载输出目录")
    ap.add_argument("--xhs-vendor", default=str(DEFAULT_VENDOR), help="XHS-Downloader 2.9 源码目录")
    ap.add_argument("--avg-delay", type=float, default=6.0, help="XHS-Downloader 内部详情页均值延时（秒，默认 6.0）")
    ap.add_argument("--extra-gap", type=float, default=0.0, help="脚本外层额外最小间隔（秒）")
    ap.add_argument("--extra-jitter", type=float, default=0.0, help="脚本外层额外随机抖动（秒）")
    ap.add_argument("--max-consec-fail", type=int, default=3, help="连续异常软熔断阈值")
    ap.add_argument("--limit", type=int, default=0, help="最多处理前 N 条（0=全部）")
    ap.add_argument("--resume", action="store_true", help="跳过 results.jsonl 中已完成的 note_id")
    args = ap.parse_args()

    os.umask(0o077)
    queue, missing, invalid = load_approved_queue(
        Path(args.candidates_raw), Path(args.approved_ids), limit=args.limit
    )
    if missing or invalid:
        print(
            f"[warn] approved list missing_in_raw={len(missing)} invalid_link={len(invalid)}",
            file=sys.stderr,
        )
    if not queue:
        print("[error] empty download queue", file=sys.stderr)
        return 1
    print(
        f"[start] queued={len(queue)} avg_delay={args.avg_delay}s "
        f"extra_gap={args.extra_gap}s+{args.extra_jitter}s max_consec_fail={args.max_consec_fail}",
        flush=True,
    )
    return asyncio.run(run_batch(args, queue))


if __name__ == "__main__":
    sys.exit(main())
