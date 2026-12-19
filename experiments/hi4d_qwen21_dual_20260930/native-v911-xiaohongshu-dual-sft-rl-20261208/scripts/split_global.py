"""One-factor residual sweep on verified U100 four-reference conditions."""
import sys
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from paired_forty import (TRAIN, VAL, SHA, check, cli, read, file_sha, write_json, setup,
                          NativeFullDatasetV62, read_condition, targets)
from rollout_u100 import SDPoseWorker, ImageRewardBank, evaluator_assets
from src.evaluation.sdpose import COCO17_FROM_GEOMETRY134
from src.pose_control.residual_ablation import residual_ablation
from src.pose_control.qwen21_full.native_v62.generation import generate_native

BRANCHES = ("body", "poselink", "interaction")
KEYS = {"grass": TRAIN, "open": ("validation",10), "table": VAL, "overlap": ("validation",16),
        "heart": ("validation",22), "sign": ("validation",1)}
ARMS = {"base": None, "local": (0,0,0), "full": (1,1,1)}
for j, name in enumerate(BRANCHES):
    for scale in (1,.5,.25):
        ARMS[f"{name}-{scale:g}"] = tuple(scale if k==j else 0 for k in range(3))


@dataclass(frozen=True)
class Split:
    gains: tuple

    def for_branch(self, name):
        return dict(zip(BRANCHES,self.gains),hand=1,face=1,hand_prior=1)[name]


class Trace:
    def __init__(self):
        self.values = defaultdict(list)

    def record(self, branch, layer, raw, actual, hidden, positions):
        # Accumulate on device, without retaining feature tensors.
        if branch in BRANCHES:
            self.values[branch].append(torch.stack([v.float().square().mean() for v in (raw,actual,hidden)]))

    def finish(self, gains):
        result = {}
        for name, seq in self.values.items():
            raw, y, hidden = torch.stack(seq).mean(0).sqrt().tolist()
            check(abs(y - raw * Split(gains).for_branch(name)) < 1e-5 * max(1,raw), "write scale")
            result[name] = dict(writes=len(seq), raw=raw, actual=y, ratio=y/max(hidden,1e-12))
        return result


def attach(data, config, key, folder):
    if key in (VAL,TRAIN):
        return
    spec = next(s for s in config.sources if s.source_id==key[0])
    row = data.datasets[key[0]].rows[key[1]]
    import json
    manifest = folder / "row.jsonl"
    manifest.write_text(json.dumps(row)+"\n")
    ds = NativeFullDatasetV62(str(manifest), load_target=True, data_profile=spec.data_profile)
    ref = row["qwen_condition"]
    data.conditions[key] = ref, read_condition(ref,ds[0])
    original = data.sample
    data.sample = lambda s,i: ds[0] if (s,i)==key else original(s,i)


def coverage(p):
    v = p.wholebody_valid
    return dict(body17=int(v[list(COCO17_FROM_GEOMETRY134)].sum()),
                elbows=int(v[[3,6]].sum()), wrists=int(v[[4,7]].sum()),
                hands=[int(v[92:113].sum()),int(v[113:134].sum())])


@torch.no_grad()
def main(out, cases):
    out.mkdir()
    policy,data,args,route,run = setup(out)
    assets = {str(p):file_sha(p) for p in evaluator_assets(args.models)}
    # Only these code files live in the ablation snapshot. Model paths stay pinned.
    expected = dict(run["evaluator_sha256"])
    from src.evaluation import native_kprpe, sdpose
    for module in (native_kprpe, sdpose):
        path = Path(module.__file__)
        original = Path.cwd().parent / "source-v2/src/evaluation" / path.name
        expected[str(path)] = expected.pop(str(original))
    check(assets == expected, "evaluators")
    policy.pipe.vae.to(policy.device)
    with SDPoseWorker(args.pose_python,device="cuda:0") as pose:
        bank = ImageRewardBank(args.models,pose=pose)
        write_json(out/"lock.json",dict(parent=SHA,policy=policy.identity,pose_backend="sdpose",
            pose=pose.identity,slots="geometry134",threshold=.30,evaluators=assets,
            arms=ARMS,seed=42,steps=40,sampler="ODE",cases=cases))
        for case in cases:
            folder=out/case
            folder.mkdir()
            key=KEYS[case]
            attach(data,policy.config,key,folder)
            bound,meta=targets(data,bank,key,run)
            c=policy.prepare_condition(*key,route)
            ref,spec=data.conditions[key]
            check(ref["sha256"]==c.pair["condition_sha256"] and spec["target_pose_backend"]=="sdpose","condition")
            check(c.hand_strength==.25 and c.faceid_strength==1 and c.poselink_strength==1,"local gains")
            counts=[coverage(p) for p in bound[key][0].poses]
            print(case,spec["pair_id"],counts,flush=True)
            write_json(folder/"target.json",dict(pair=spec["pair_id"],key=key,condition=ref,
                       counts=counts,meta=meta,hand=c.hand_strength,face=c.faceid_strength,
                       contact=bound[key][0].contact_status))
            from src.pose_control.qwen21_full.qwen_runtime import dataset_image_to_pil
            sample=data.sample(*key)
            for role in ("src_image","tgt_image"):
                dataset_image_to_pil(sample[role]).save(folder/(role+".png"))
            with Image.open(spec["images"][1]["file"]["path"]) as im:
                im.save(folder/"pose.png")
            noise=None
            for arm,gains in ARMS.items():
                trace,report=Trace(),{}
                with residual_ablation(Split(gains),trace.record) if gains is not None else nullcontext():
                    image=generate_native(policy.pipe,policy.runtime,c.batch,c.pair,options=c.options,
                        base_options=c.base_options,poselink_strength=c.poselink_strength,seed=42,steps=40,
                        enabled=gains is not None,sampling_report=report,bind_control=policy._binder(c))
                noise=noise or report["initial_noise_sha256"]
                check(noise==report["initial_noise_sha256"] and len(report["timesteps"])==40,"sampling drift")
                path=folder/(arm+".png")
                image.save(path)
                rewards,detail=bank.score(*bound[key],image)
                stats=trace.finish(gains)
                write_json(folder/(arm+".json"),dict(arm=arm,gains=gains,seed=42,noise=noise,sha256=file_sha(path),
                    condition=ref["sha256"],rewards=rewards,detail=detail,stats=stats))
                print(case,arm,rewards,stats,flush=True)
            policy._condition_cache.clear()


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:])
