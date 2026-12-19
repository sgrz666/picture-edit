"""One validation group, with the committed V9.1.1 policy and no optimizer."""
import json
import random
import sys
from argparse import Namespace
from pathlib import Path

import torch
from src.pose_control.qwen21_full.native_rl import cli
from src.pose_control.qwen21_full.native_rl.checkpointing import load_checkpoint
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_full.native_rl.rewards import ImageRewardBank, evaluator_assets
from src.pose_control.qwen21_full.native_rl.spatial_worker import SpatialWorker
from src.pose_control.qwen21_full.native_v62.training.io import file_sha, verify, write_json
from src.pose_control.qwen21_full.native_v62.training.config import digest
from src.pose_control.qwen21_full.native_v62.data import NativeFullDatasetV62
from src.pose_control.qwen21_full.native_v62.conditioning import read_condition

SHA = "45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b"
CONFIG = "861bdad1375add55cc6312a17dc2c3c67da3c9c25d0bf2167c02f455dfd1f6b8"


def check(ok, name):
    if not ok:
        raise ValueError(name)


class ProbeData:
    """Bind the entire cache index but decode only the first validation pair."""
    def __init__(self, config, out):
        self.datasets, self.conditions, self.regional = {}, {}, {}
        self.identity = {"scope": "validation[0]", "manifests": []}
        for spec in config.sources:
            ref = verify(spec.manifest)
            self.identity["manifests"].append(ref)
            lines = Path(ref["path"]).read_text().splitlines()
            rows = [json.loads(line) for line in lines]
            self.datasets[spec.source_id] = Namespace(rows=rows)
            for i, row in enumerate(rows):
                self.conditions[spec.source_id, i] = row["qwen_condition"], None
            if spec.source_id == "validation":
                check(spec.role == "validation" and not spec.region_supervision and not spec.spatial_weights, "split")
                single = out / "validation.jsonl"
                single.write_text(lines[0] + "\n")
                self.dataset = NativeFullDatasetV62(str(single), load_target=True, data_profile=spec.data_profile)
                cond = rows[0]["qwen_condition"]
                self.conditions["validation", 0] = cond, read_condition(cond, self.dataset[0])

    def sample(self, source, index):
        check((source, index) == ("validation", 0), "unexpected sample")
        return self.dataset[0]


def main(out):
    out.mkdir(exist_ok=False)
    segment = Path.cwd().parent / "rl-direct-v1/output/segment-002"
    checkpoint = segment / "update-000100-batch-000100.pt"
    saved, ref = load_checkpoint({"path": str(checkpoint), "sha256": SHA})
    gate = json.loads(checkpoint.with_suffix(".commit.json").read_text())["ode_gate"]
    check(gate["passed"], "ODE gate")
    verify(gate["report"])
    run = json.loads((segment / "run.json").read_text())
    identity = saved["native_rl_state"]["identity"]
    check(digest(run["resume_identity"]) == digest(identity), "run identity")
    args = Namespace(**run["settings"])
    for field in ("config", "models", "pose_python", "spatial_model", "antelope_dir", "faceid_cache_dir"):
        setattr(args, field, Path(getattr(args, field)))
    check(file_sha(args.config) == CONFIG, "config")
    args.groups_per_update = 1
    args.keep_replay = True
    config, route = cli._settings(args)
    _, backend, arch = cli._backend_for(config)
    check(arch == "native_full_v91" and args.spatial_mode == "face-hand", "protocol")
    print("Checking data and evaluator assets")
    data = ProbeData(config, out)
    check({str(p): file_sha(p) for p in evaluator_assets(args.models)} == run["evaluator_sha256"], "evaluator")
    key = "validation", 0
    row = dict(source_id=key[0], index=0, role="validation", pair_id=data.datasets[key[0]].rows[0]["pair_id"])
    eligible = next(r for r in identity["eligible"] if (r["source"], r["index"]) == key)
    print("Starting evaluators", key)
    with SpatialWorker.from_args(args) as spatial, SDPoseWorker(args.pose_python, device=args.pose_device) as pose:
        check(spatial.identity["files"] == run["spatial_worker"]["files"], "SpatialReward")
        bank = ImageRewardBank(args.models, pose=pose, spatial=spatial)
        targets, skipped, provenance = cli._targets(bank, data, [row], {})
        check(key in targets, str(skipped))
        check(eligible["driver_rgb_sha256"] == provenance[key]["driver_rgb_sha256"], "validation RGB")
        target = targets[key][0]
        people = [dict(points=p.wholebody.tolist(), scores=p.wholebody_valid.astype(float).tolist(),
                       box_xyxy=p.box.tolist()) for p in target.poses]
        sample = data.sample(*key)
        write_json(out / "anchors.json", dict(people=people, hw=target.content_hw,
                   sources=sample["local_condition_v4"].source_indices[0].tolist(),
                   condition=data.conditions[key][1]))
        print("Loading policy", ref)
        policy = backend(config, data, saved=saved)
        for field in ("qwen_base_sha256", "cache_identity", "faceid_schema", "initialization"):
            check(digest(policy.identity[field]) == digest(run["identity"][field]), field)
        policy.runtime.requires_grad_(False).eval()
        policy.pipe.transformer.eval()
        policy.pipe.vae.to(policy.device)
        write_json(out / "manifest.json", dict(policy=ref, gate=gate, backend=policy.identity,
                   pose_backend="sdpose", pose=pose.identity, spatial=spatial.identity,
                   evaluator_sha256=run["evaluator_sha256"], target=provenance[key],
                   weights=run["weights"], seed=20261219, steps=args.steps, noise=args.noise_level,
                   group_size=args.group_size, groups=1, optimizer_updates=0))
        print("Sampling", row["pair_id"])
        with torch.no_grad():
            _, adv, event = cli._collect_batch(policy, data, route, bank, targets, [key], args,
                                               random.Random(20261219), run["weights"], out)
        check(adv.numel() == 8 and torch.isfinite(adv).all(), "advantages")
        write_json(out / "rollout.json", event)
        print("Done", adv)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
