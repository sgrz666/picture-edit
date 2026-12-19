"""Run from the dated U100 probe directory. Never optimize on validation."""
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch
from rollout_u100 import (CONFIG, SHA, ProbeData, NativeFullDatasetV62, check, cli, digest,
                          file_sha, load_checkpoint, read_condition, verify, write_json)

BASE = Path("v3")
TRAIN = ("train", 1)
VAL = ("validation", 0)
TEN = "e62fa33383211d8908febc314a1184e2d8d8405250dbfd091661f857798abcb9"


def read(path):
    return json.loads(Path(path).read_bytes())


class PairData(ProbeData):
    def __init__(self, config, out):
        super().__init__(config, out)
        self.identity["scope"] = "validation[0],train[1]"
        spec = next(s for s in config.sources if s.source_id == TRAIN[0])
        check(spec.role == "train" and not spec.region_supervision and not spec.spatial_weights, "train split")
        row = self.datasets[TRAIN[0]].rows[TRAIN[1]]
        path = out / "train.jsonl"
        path.write_text(json.dumps(row) + "\n")
        self.train = NativeFullDatasetV62(str(path), load_target=True, data_profile=spec.data_profile)
        ref = row["qwen_condition"]
        self.conditions[TRAIN] = ref, read_condition(ref, self.train[0])

    def sample(self, source, index):
        if (source, index) == TRAIN:
            return self.train[0]
        return super().sample(source, index)


def setup(out):
    check(file_sha(BASE / "rollout.json") == TEN, "10-step baseline changed")
    segment = Path.cwd().parent / "rl-direct-v1/output/segment-002"
    saved, ref = load_checkpoint(dict(path=str(segment / "update-000100-batch-000100.pt"), sha256=SHA))
    run = read(segment / "run.json")
    check(digest(run["resume_identity"]) == digest(saved["native_rl_state"]["identity"]), "identity")
    original = read(BASE / "manifest.json")
    check(ref == original["policy"] and original["gate"]["passed"], "parent")
    verify(original["gate"]["report"])
    args = Namespace(**run["settings"])
    for name in ("config", "models", "pose_python", "spatial_model", "antelope_dir", "faceid_cache_dir"):
        setattr(args, name, Path(getattr(args, name)))
    check(file_sha(args.config) == CONFIG and args.sde_step == 1 and args.noise_level == .7, "settings")
    args.steps, args.groups_per_update = 40, 1
    config, route = cli._settings(args)
    data = PairData(config, out)
    check(data.conditions[VAL][1] == read(BASE / "anchors.json")["condition"], "4Ref drift")
    check(data.conditions[VAL][0] == read(BASE / "rollout.json")["groups"][0]["condition"], "input")
    print("Loading U100", ref, flush=True)
    policy = cli._backend_for(config)[1](config, data, saved=saved)
    for name in ("qwen_base_sha256", "model_files", "cache_identity", "faceid_schema", "initialization",
                 "control_config_v91", "faceid_encoder", "native_qwen_implementation"):
        check(digest(policy.identity[name]) == digest(original["backend"][name]), name)
    policy.runtime.requires_grad_(False).eval()
    policy.pipe.transformer.eval()
    return policy, data, args, route, run


def targets(data, bank, key, run):
    row = dict(source_id=key[0], role=key[0], index=key[1], pair_id=data.datasets[key[0]].rows[key[1]]["pair_id"])
    bound, skipped, provenance = cli._targets(bank, data, [row], {})
    check(key in bound, str(skipped))
    eligible = next(e for e in run["eligible"] if (e["source"], e["index"]) == key)
    for field in ("driver_rgb_sha256", "source_rgb_sha256", "target_canvas_id"):
        check(eligible[field] == provenance[key][field], field)
    return bound, provenance[key]


@torch.no_grad()
def sample(policy, data, args, route, key, out, anchors):
    out.mkdir()
    manifest = read(BASE / "manifest.json")
    write_json(out / "anchors.json", anchors)
    manifest.update(steps=40, backend=policy.identity, split=key[0], index=key[1],
                    weights=None, spatial=None, target=None, seed_source=TEN)
    write_json(out / "manifest.json", manifest)
    generator = cli._generator(policy, route, key, args)
    ref, condition = data.conditions[key]
    check(generator.pair["condition_sha256"] == ref["sha256"], "cache")
    rows, candidates = [], []
    for i, original in enumerate(read(BASE / "rollout.json")["groups"][0]["candidates"]):
        report = {}
        seed = original["seed"]
        image, row = generator.generate(seed, stochastic=True, report=report)
        path = out / f"00-{i:02d}.png"
        image.save(path)
        rows.append({k: v.cpu() if torch.is_tensor(v) else v for k, v in vars(row).items()})
        candidates.append(dict(seed=seed, old_log_prob=float(row.old_log_prob), sigma=row.sigma,
                               next_sigma=row.next_sigma, image_sha256=file_sha(path),
                               initial_noise_sha256=report["initial_noise_sha256"]))
        print(key, i, candidates[-1], flush=True)
    torch.save([rows], out / "replay.pt")
    write_json(out / "rollout.json", dict(groups=[dict(source=key[0], pair_id=condition["pair_id"],
               condition=ref, condition_sha256=ref["sha256"], candidates=candidates)],
               replay_sha256=file_sha(out / "replay.pt"), sde_step=1, steps=40))


def main(out):
    from rollout_u100 import SDPoseWorker, ImageRewardBank, evaluator_assets
    out.mkdir()
    policy, data, args, route, run = setup(out)
    sample(policy, data, args, route, VAL, out / "val40", read(BASE / "anchors.json"))
    check({str(p): file_sha(p) for p in evaluator_assets(args.models)} == run["evaluator_sha256"], "evaluators")
    with SDPoseWorker(args.pose_python, device="cuda:0") as pose:
        bank = ImageRewardBank(args.models, pose=pose)
        bound, meta = targets(data, bank, TRAIN, run)
        target = bound[TRAIN][0]
        val = read(BASE / "manifest.json")["target"]
        check(not {meta[k] for k in ("driver_rgb_sha256", "source_rgb_sha256")} &
              {val[k] for k in ("driver_rgb_sha256", "source_rgb_sha256")}, "split overlap")
        anchors = dict(people=[dict(points=p.wholebody.tolist(), scores=p.wholebody_valid.astype(float).tolist(),
                                    box_xyxy=p.box.tolist()) for p in target.poses],
                       hw=target.content_hw, condition=data.conditions[TRAIN][1],
                       sources=data.sample(*TRAIN)["local_condition_v4"].source_indices[0].tolist())
        write_json(out / "train-target.json", dict(meta=meta, pose=pose.identity, anchors=anchors))
    sample(policy, data, args, route, TRAIN, out / "train40", anchors)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
