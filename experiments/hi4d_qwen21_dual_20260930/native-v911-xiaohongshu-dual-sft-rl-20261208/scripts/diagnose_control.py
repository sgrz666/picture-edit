"""Paired, inference-only gain and sampler probes on the original U100 validation group."""
from dataclasses import replace
from pathlib import Path
import sys

import torch
from paired_forty import VAL, SHA, setup, targets, read, check, file_sha, write_json
from rollout_u100 import SDPoseWorker, ImageRewardBank, evaluator_assets
from src.pose_control.qwen21_full.native_v62.generation import generate_native
from src.pose_control.qwen21_full.native_rl.objective import transition


@torch.no_grad()
def main(root):
    out = root / "diagnosis2"
    out.mkdir()
    policy, data, args, route, run = setup(out)
    c = policy.prepare_condition(*VAL, route)
    cfg = c.control_config
    check(all(getattr(cfg,k)==1 for k in ("pose_gain","interaction_gain","hand_gain","face_id_gain")), "defaults")
    design = {"off": None, "half": (.5,.5,.5), "no_global": (0,1,1),
              "full_ode": (1,1,1), "off_ode": None, "global_only": (1,0,0)}
    raw = root / "val40"
    rows = read(raw / "rollout.json")["groups"][0]["candidates"]
    check(read(raw / "manifest.json")["policy"]["sha256"] == SHA, "parent")
    check({str(p):file_sha(p) for p in evaluator_assets(args.models)} == run["evaluator_sha256"], "assets")
    with SDPoseWorker(args.pose_python, device="cuda:0") as pose:
        bank = ImageRewardBank(args.models, pose=pose)
        bound, meta = targets(data, bank, VAL, run)
        write_json(out/"plan.json", dict(parent=SHA, condition=data.conditions[VAL][0], target=meta,
                   evaluator=run["evaluator_sha256"], pose=pose.identity, design=design, indices=[0,3], steps=40))
        for i in (0,3):
            record = rows[i]
            seed = record["seed"]
            for arm, gains in {"full":(1,1,1), **design}.items():
                prior = root / "diagnosis" / f"{i}-{arm}.json"
                if prior.exists():
                    saved = read(prior)
                    pic = raw / f"00-{i:02d}.png" if arm == "full" else prior.with_suffix(".png")
                    check(saved["seed"] == seed and saved["noise"] == record["initial_noise_sha256"]
                          and saved["sha256"] == file_sha(pic) and saved["gains"] ==
                          (list(gains) if gains else None), "previous arm")
                    continue
                report = {}
                path = out / f"{i}-{arm}.png"
                if arm == "full":
                    from PIL import Image
                    path = raw / f"00-{i:02d}.png"
                    check(file_sha(path)==record["image_sha256"], "original")
                    image = Image.open(path).convert("RGB")
                    report["initial_noise_sha256"] = record["initial_noise_sha256"]
                else:
                    generator = torch.Generator(device=policy.device).manual_seed(seed ^ 0x53DE)
                    def sde(index, t, state, velocity, sigma, next_sigma):
                        if index == 1:
                            check(float(sigma)==record["sigma"] and float(next_sigma)==record["next_sigma"],"sigma")
                            return transition(state,velocity,float(sigma),float(next_sigma),
                                              generator=generator,noise_level=.7)[0]
                    opts = {}
                    if gains:
                        g,h,f = gains
                        ctrl = replace(cfg, pose_gain=g, interaction_gain=g, hand_gain=h, face_id_gain=f)
                        opts["bind_control"] = policy._binder(replace(c,control_config=ctrl))
                    image = generate_native(policy.pipe,policy.runtime,c.batch,c.pair,options=c.options,
                        base_options=c.base_options,poselink_strength=c.poselink_strength,seed=seed,steps=40,
                        enabled=gains is not None,sampling_report=report,
                        step_override=None if arm.endswith("_ode") else sde,**opts)
                    check(report["initial_noise_sha256"]==record["initial_noise_sha256"],"noise")
                    image.save(path)
                reward, detail = bank.score(*bound[VAL],image)
                write_json(out/f"{i}-{arm}.json",dict(arm=arm,seed=seed,gains=gains,sha256=file_sha(path),
                           noise=report["initial_noise_sha256"],reward=reward,detail=detail))
                print(i,arm,reward,flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
