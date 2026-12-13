"""Queue one standalone, frozen CLI review. No online reward backend and no automatic launch."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil

from agy_group import MODELS, group_schema, launch, prepare
from agy_review import check_session, decode
from compare_judges import read, write
from src.pose_control.qwen21_semantic_rl.config import sha256_json
from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue


def submit(queue, folder, output, model):
    if model not in MODELS:
        raise ValueError("Unknown High model")
    output.mkdir(parents=True, exist_ok=False)
    prepare(folder, output)
    return queue.enqueue(
        "judge",
        {
            "task": "blind_dual_review_v1",
            "model": model,
            "folder": str(folder.resolve()),
            "output": str(output.resolve()),
            "manifest": sha256_json(read(output / "manifest.json")),
        },
    )


def verify(directory, model, files, binding):
    manifest = read(directory / "manifest.json")
    if (
        sha256_json(manifest) != binding
        or read(directory / "schema.json") != group_schema()
        or manifest["schema"] != sha256_json(group_schema())
        or {name: sha256(data).hexdigest() for name, data in files.items()} != manifest["files"]
    ):
        raise ValueError("Unbound CLI review")
    meta = read(directory / model / "metrics.json")
    check_session(meta, files, model)
    response = read(directory / model / "response.json")
    scores = decode(response)
    return dict(
        session_sha=meta["session_sha"],
        count=len(scores),
        model=MODELS[model],
        response_sha=sha256_json(response),
        inputs=manifest["inputs"],
        binding=binding,
    )


def worker(queue, name, *, allow_external=False):
    if not allow_external:
        raise ValueError("An external CLI review requires explicit --allow-external")
    job = queue.claim("judge", name, lease_seconds=1800)
    if job is None:
        return None
    identifier, lease = job["job_id"], job["lease_token"]
    try:
        item = job["payload"]
        if item.get("task") != "blind_dual_review_v1" or item.get("model") not in MODELS:
            raise ValueError("Use a dedicated database for CLI reviews")
        output, model = Path(item["output"]), item["model"]
        attempt = output / f"attempt-{job['attempts']:03d}"
        attempt.mkdir()
        # Rebuild from the hash-locked candidate group; never execute instructions from a queued file.
        files, prompt = prepare(Path(item["folder"]), attempt)
        if sha256_json(read(attempt / "manifest.json")) != item["manifest"]:
            raise ValueError("Queued review changed")
        exe = shutil.which("agy")
        if not exe:
            raise FileNotFoundError("agy")
        launch(model, files, prompt, attempt, exe)
        result = verify(attempt, model, files, item["manifest"])
        write(attempt / "verified.json", result)
    except Exception as exc:
        queue.fail(identifier, lease, type(exc).__name__)
        raise
    return queue.complete(identifier, lease, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("submit")
    create.add_argument("folder", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument("--model", choices=list(MODELS), default="hydrogen")
    run = sub.add_parser("worker")
    run.add_argument("--name", required=True)
    run.add_argument("--allow-external", action="store_true", required=True)
    args = parser.parse_args()
    queue = FileJobQueue(args.queue)
    if args.action == "submit":
        print(submit(queue, args.folder, args.output, args.model))
    else:
        print(worker(queue, args.name, allow_external=args.allow_external))
