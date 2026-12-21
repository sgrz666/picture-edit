#!/usr/bin/env python3
"""Local review UI for the flagged XHS pairs (pic-v8/v9/v10, 2026-12-21).

Serves the A/B originals of every pair that the AI review flagged (machine verdict
bad or review) and records the human decision to verdicts_manual.jsonl.

  python server.py [port]        # default 8777
  open http://127.0.0.1:8777/

Images are read from the local mirror that the review pulled down; the paths in
items.json are the original server-side absolute paths.
"""
import datetime
import json
import mimetypes
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

BASE = Path(__file__).resolve().parent
ITEMS = BASE / "items.json"
VERDICTS = BASE / "verdicts_manual.jsonl"
# local mirror of the original A/B images pulled from the server for this review
# override with the XHS_MIRROR environment variable if it lives elsewhere
MIRROR = Path(os.environ.get(
    "XHS_MIRROR",
    r"D:\codeplus\pictureedit\.workbuddy-ai\tmp\xhs_review_v8_v10\verify_images"))


def load_jsonl(path):
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, payload, code=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlparse(self.path).path
        if route == "/api/items":
            self._json(json.loads(ITEMS.read_text(encoding="utf-8")))
            return
        if route == "/api/verdicts":
            self._json({"records": load_jsonl(VERDICTS)})
            return
        if route == "/img":
            qs = parse_qs(urlparse(self.path).query)
            src = (qs.get("p") or [""])[0]
            if not src:
                self.send_error(400, "missing p")
                return
            local = (MIRROR / src.lstrip("/").replace("/", "\\")).resolve()
            try:
                local.relative_to(MIRROR.resolve())
            except ValueError:
                self.send_error(403, "outside mirror")
                return
            if not local.exists():
                self.send_error(404, f"not mirrored: {src}")
                return
            ctype = mimetypes.guess_type(str(local))[0] or "application/octet-stream"
            data = local.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def do_POST(self):
        route = urlparse(self.path).path
        if route == "/api/reset":
            if VERDICTS.exists():
                VERDICTS.unlink()
            self._json({"ok": True})
            return
        if route == "/api/undo":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                rec = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                rec = {}
            sid = rec.get("sid")
            records = load_jsonl(VERDICTS)
            kept, dropped = [], None
            for r in records:
                if dropped is None and sid and r.get("sid") == sid:
                    dropped = r
                    continue
                kept.append(r)
            VERDICTS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept),
                                encoding="utf-8")
            self._json({"ok": True, "dropped": dropped})
            return
        if route != "/api/verdict":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            rec = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self.send_error(400, f"bad json: {exc}")
            return
        rec["_ts"] = datetime.datetime.now().isoformat(timespec="seconds")
        with VERDICTS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._json({"ok": True})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8777
    if not ITEMS.exists():
        raise SystemExit(f"missing {ITEMS} - run scripts/build_reviewer_items.py first")
    if not MIRROR.exists():
        raise SystemExit(f"image mirror not found: {MIRROR} - set XHS_MIRROR to its path")
    print(f"serving {BASE} on http://127.0.0.1:{port}/", flush=True)
    print(f"images  -> {MIRROR}", flush=True)
    print(f"verdicts -> {VERDICTS}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
