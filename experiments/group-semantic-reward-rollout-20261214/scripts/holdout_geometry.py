"""Read-only SDPose rescore of the locked parent/u5 canvases. No generator or judge."""
import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from pilot_pool import sd
from src.evaluation import sdpose
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_semantic_rl.config import sha256_bytes


def verified(path, digest):
    raw = path.read_bytes()
    if sha256_bytes(raw) != digest:
        raise ValueError(f"Hash mismatch: {path}")
    return raw


def detect(root, report):
    evaluator = report["evaluator"]
    verified(Path(sdpose.__file__), evaluator["pose_code_sha256"])
    results = {}
    with SDPoseWorker(sd, device="cuda:0") as worker:
        if worker.identity != evaluator["pose_environment"]:
            raise ValueError("SDPose runtime changed")
        for group in report["groups"]:
            rows = results[group["group_id"]] = {}
            for arm in ("parent", "u5"):
                asset = group["arms"][arm]["canvas_image"]
                image = Image.open(BytesIO(verified(root / asset["path"], asset["sha256"]))).convert("RGB")
                if image.size[::-1] != tuple(group["hw"]):
                    raise ValueError("Unexpected evaluation canvas")
                rows[arm] = dict(sha256=asset["sha256"], detection=worker.detect(image))
    return dict(evaluator=evaluator, groups=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads((args.root / "eval.json").read_bytes())
    if args.output.exists():
        raise FileExistsError(args.output)
    result = detect(args.root, report)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
