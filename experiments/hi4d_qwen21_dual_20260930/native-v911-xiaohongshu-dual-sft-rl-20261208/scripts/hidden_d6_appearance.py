"""Supplement Phase 2 (D6) candidates with frozen historical DINOv2 appearance score."""
import sys
import time
from argparse import Namespace
from pathlib import Path
from PIL import Image

from paired_forty import PairData, cli, read, check, file_sha, write_json, targets
from split_global import attach, KEYS
from hidden_d6 import ARMS
from rollout_u100 import SDPoseWorker, ImageRewardBank, evaluator_assets
from src.pose_control.qwen21_full.native_rl.appearance import DINOv2AppearanceMetric, appearance_assets


def main(root: Path):
    out = root / "appearance"
    out.mkdir()
    run = read("../rl-direct-v1/output/segment-002/run.json")
    args = Namespace(**run["settings"])
    for k in ("config", "models", "pose_python", "antelope_dir", "faceid_cache_dir"):
        setattr(args, k, Path(getattr(args, k)))
    config, _ = cli._settings(args)
    data = PairData(config, out)
    ref = read("../../../../推理消融/adapter推理消融/正式第一阶段/configs/evaluator-lock.json")
    dino = Path("/data/shangguanrz/models/dinov2-giant")
    files = {str(p): file_sha(p) for p in appearance_assets(dino)}
    check(files == ref["appearance"], "DINO identity")
    assets = {str(p): file_sha(p) for p in evaluator_assets(args.models)}
    check(assets == read(Path("split-global-20261219T1100Z/a/lock.json"))["evaluators"], "pose/identity drift")
    metric = DINOv2AppearanceMetric(dino, device="cuda:0")
    with SDPoseWorker(args.pose_python, device="cuda:0") as pose:
        bank = ImageRewardBank(args.models, pose=pose, appearance=metric)
        write_json(out / "bind.json", dict(evaluator=assets, appearance=files, pose=pose.identity))
        pending = {}
        for case in ("open", "heart", "table", "overlap", "grass"):
            shards = [p for p in root.glob("*/" + case) if (p / (ARMS[-1] + ".json")).is_file()]
            check(len(shards) == 1, "missing or duplicate " + case)
            src = shards[0]
            check(read(src.parent / "lock.json")["evaluators"] == assets, "shard assets")
            folder = out / case
            folder.mkdir()
            key = KEYS[case]
            attach(data, config, key, folder)
            bound, meta = targets(data, bank, key, run)
            for arm in ARMS:
                pending[case, arm] = (bound[key], meta, src)
        deadline = time.monotonic() + 120
        while pending and time.monotonic() < deadline:
            for (case, arm), (target, meta, src) in list(pending.items()):
                info = src / (arm + ".json")
                if not info.exists() or time.time() - info.stat().st_mtime < 2:
                    continue
                cell = read(info)
                check(read(src / "target.json")["meta"] == meta, "target binding")
                path = info.with_suffix(".png")
                check(file_sha(path) == cell["sha256"], "image")
                with Image.open(path) as im:
                    reward, detail = bank.score(*target, im.convert("RGB"))
                write_json(
                    out / case / info.name,
                    dict(
                        sha256=cell["sha256"],
                        score=reward.get("appearance"),
                        pose_delta=reward["pose"] - cell["rewards"]["pose"],
                        details={k: v for k, v in detail.items() if "appearance" in k},
                    ),
                )
                print(case, arm, reward.get("appearance"), flush=True)
                del pending[case, arm]
            if pending:
                time.sleep(10)
        check(not pending, "missing images")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
