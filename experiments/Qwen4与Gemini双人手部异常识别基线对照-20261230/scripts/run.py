"""Run only on loopback. A fresh output directory per attempt. No Gemini credentials or calls."""

import argparse
import base64
import concurrent.futures
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from freeze import ROOT, checked, require, save, sha
import weights


BINARY = Path("/data/shangguanrz/tools/glimmer-20261222/llama-b13595")
LIBS = "/data/shangguanrz/tools/glimmer-20261222/llama-b13595/../driver/usr/lib/x86_64-linux-gnu:/data/shangguanrz/tools/glimmer-20261222/llama-b13595:/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8/cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64"
BIN_SHA = {
    "llama-server": "e9e35c29408428a79681a92e03975bee944019b15931d7910f05809405554480",
    "libllama.so": "fb3c4b1988927272feb8c52caf92af56cf8f3d3a156e578b4b1782d477b6b5bd",
    "libllama-server-impl.so": "070cdf42f632f1fb06ef470b61ceda00a066c334a0a8407e1b73a2ce200e7c1a",
    "libllama-common.so": "bd44151210ea62a5c0191e4535cf1cafe9ac397a0beefe5d31b70f5d556feba1",
    "libmtmd.so": "91652f4c821abe2b4ca43aac021dbb20b1e50749eae4a32533cf5e52b0e4fffb",
    "libggml-cuda.so": "d2ab3bf38b196f8f04ed8c02ea2a0360cf922642b7b33d53a61bc9c9014ad563",
}
JOBS = {
    "group": "03bb2e93bdb288028071094cbe0cc8a4854393b39947eeef71581ddb4c7ee6ef",
    "single": "cee04fc3f1502489da86d6b568e4ad22e66e9326b5e08dac4d9ceb3996800e89",
    "roi": "f9a7ebbec99f7b8a2f4d73061107da9416b5005d9c015aac7de273738004c142",
}
MODEL = "qwen4-hand-q8"
SETTINGS = dict(
    temperature=0,
    seed=20261230,
    stream=False,
    cache_prompt=False,
    chat_template_kwargs={"reasoning_effort": "off"},
)


def request(url, path, data=None, timeout=3600):
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url + path, data=data, headers={"Content-Type": "application/json"}
    )
    with op.open(req, timeout=timeout) as response:
        return json.load(response)


def settings_for(high):
    if high:
        return {**SETTINGS, "chat_template_kwargs": {"reasoning_effort": "high"}}
    return SETTINGS


def payload_for(job, high=False):
    parts = []
    for label, path, digest in job["images"]:
        png = checked(path, digest)
        parts.append({"type": "text", "text": label + "\n"})
        parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(png).decode("ascii")
                },
            }
        )
    schema = job["schema"]
    parts.append(
        {
            "type": "text",
            "text": job["prompt"]
            + "\n## 严格 JSON Schema\n"
            + json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
        }
    )
    req = dict(
        model=MODEL,
        messages=[{"role": "user", "content": parts}],
        **settings_for(high),
        max_tokens=job["limit"] + (3072 if high else 0),
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "visual_review", "strict": True, "schema": schema},
        },
    )
    return json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode()


def predict(job, out, url, high):
    payload = payload_for(job, high)
    start = time.monotonic()
    print("start", job["key"], time.strftime("%T"), flush=True)
    try:
        ans = request(url, "/v1/chat/completions", payload)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"{job['key']} HTTP {exc.code} {exc.read(512).decode(errors='replace')}"
        ) from None
    elapsed = round(time.monotonic() - start, 3)
    row = ans["choices"][0]
    result = dict(
        key=job["key"],
        request_sha256=sha(payload),
        image_sha256=[t[2] for t in job["images"]],
        finish=row["finish_reason"],
        elapsed=elapsed,
        usage=ans["usage"],
        timings=ans.get("timings"),
        content=row["message"].get("content"),
        reasoning_chars=len(row["message"].get("reasoning_content") or ""),
    )
    save(out / (job["key"] + ".json"), result)
    print(
        "done",
        job["key"],
        time.strftime("%T"),
        elapsed,
        row["finish_reason"],
        ans["usage"],
        flush=True,
    )


def run(args):
    out = ROOT / "output" / args.name
    require(
        out.parent == ROOT / "output" and args.name not in (".", ".."), "invalid output"
    )
    out.mkdir(exist_ok=False, parents=True)
    batches = {}
    for mode in args.modes:
        rows = json.loads(checked(ROOT / "data" / (mode + ".json"), JOBS[mode]))
        batches[mode] = rows[args.start : args.end]
        require(batches[mode], "empty batch")
    for name, digest in BIN_SHA.items():
        checked(BINARY / name, digest)
    weights.verify()
    env = dict(os.environ, LD_LIBRARY_PATH=LIBS)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        env=env,
        text=True,
    )
    uuid, free = gpu.strip().split(", ")
    require(int(free) >= 64000, f"GPU {args.gpu} free {free} MiB, stop")
    env["CUDA_VISIBLE_DEVICES"] = uuid
    model = weights.ROOT
    command = [
        str(BINARY / "llama-server"),
        "-m",
        str(model / "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"),
        "--mmproj",
        str(model / "mmproj-Qwen4-35B-A3B-Q8_0.gguf"),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--alias",
        MODEL,
        "--no-webui",
        "-ngl",
        "999",
        "--flash-attn",
        "on",
        "--jinja",
        "--reasoning",
        "off",
        "--lazy-mode",
        "off",
        "--fit",
        "off",
        "-t",
        "8",
        "--parallel",
        str(args.parallel),
        "-c",
        str(args.ctx * args.parallel),
        "--no-context-shift",
        "--cache-ram",
        "0",
        "--image-max-tokens",
        "16384",
        "--timeout",
        "3600",
    ]
    if args.min_image_tokens:
        command.extend(["--image-min-tokens", str(args.min_image_tokens)])
    high = getattr(args, "high", False)
    if high:
        command[command.index("--reasoning") + 1] = "on"
        command.extend(
            [
                "--reasoning-effort",
                "high",
                "--reasoning-budget",
                "3072",
                "--reasoning-format",
                "deepseek",
            ]
        )
    url = f"http://127.0.0.1:{args.port}"
    save(
        out / "run.json",
        dict(
            command=command,
            settings=settings_for(high),
            gpu=uuid,
            model=weights.LOCK,
            input_sha256={m: JOBS[m] for m in batches},
            server_sha256=BIN_SHA,
            script_sha256={
                p.name: sha(p.read_bytes()) for p in (ROOT / "scripts").glob("*.py")
            },
            keys=[r["key"] for rows in batches.values() for r in rows],
        ),
    )
    with (out / "server.log").open("xb") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        try:
            for _ in range(600):
                require(proc.poll() is None, "model server exited")
                try:
                    if request(url, "/health", timeout=3).get("status") == "ok":
                        break
                except (urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("startup timeout")
            require(
                proc.poll() is None
                and request(url, "/v1/models")["data"][0]["id"] == MODEL,
                "unexpected server",
            )
            for mode, rows in batches.items():
                start = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
                    # Submit at most one job per slot so an HTTP failure cannot launch the remaining queue.
                    iterator = iter(rows)
                    active = set()
                    while True:
                        while len(active) < args.parallel:
                            job = next(iterator, None)
                            if job is None:
                                break
                            active.add(pool.submit(predict, job, out, url, high))
                        if not active:
                            break
                        done, active = concurrent.futures.wait(
                            active, return_when=concurrent.futures.FIRST_COMPLETED
                        )
                        for f in done:
                            f.result()
                save(
                    out / (mode + "-time.json"),
                    dict(seconds=time.monotonic() - start, count=len(rows)),
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=90)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("modes", nargs="+", choices=JOBS)
    for option in ["gpu", "port", "parallel", "ctx"]:
        p.add_argument("--" + option, type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--min-image-tokens", type=int, choices=[1024])
    p.add_argument("--high", action="store_true")
    run(p.parse_args())
