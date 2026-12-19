"""Verify matching input/noise hashes before comparing ODE arms. Run in the experiment root."""
import hashlib
import json
import math
from pathlib import Path
import statistics


def read(p):
    return json.loads(p.read_bytes())


def main():
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    records = {}
    noise, sources, texts, schedules = {}, {}, {}, {}
    for root in [Path("seed-20261214"), Path("fixed/seed-20261214"), Path("fixed/seed-20261215")]:
        pins = read(root / "pins.json")
        assert pins["lora"]["sha256"] == "a155b7e8dc9b55c89ae7746ba076e077c5f751e718a23cd1c3f695505e793ce0"
        prompts = read(root / "prompts.json")
        for path in sorted(root.glob("groups/*/*.json")):
            data = read(path)
            trace = data["sampler"]
            key, seed = path.parent.name, pins["seed"]
            arm, steps = path.stem.split("-")
            assert trace["seed"] == seed and trace["steps"] == int(steps)
            assert trace["policy_version"] == pins["policy"] and trace["reference_roles"] == ["source", "pose"]
            prompt = trace["condition"]["prompt"]
            assert prompts[key][arm] == prompt == texts.setdefault((key, arm), prompt)
            assert hashlib.sha256(prompt.encode()).hexdigest() == data["prompt_sha"]
            if arm in ("clean", "replace"):
                assert "<image3>" not in prompt and "<image4>" not in prompt
            refs = [r["sha256"] for r in trace["condition"]["references"]]
            assert sources.setdefault(key, refs) == refs
            digest = trace["initial_noise_sha256"]
            assert noise.setdefault((key, seed), digest) == digest
            sched = trace["schedule"]
            assert not sched["sde_steps"] and len(sched["timesteps"]) == int(steps)
            assert schedules.setdefault(steps, sched["sigmas"]) == sched["sigmas"]
            for name in ("image", "canvas_image"):
                assert hashlib.sha256((root / data[name]["path"]).read_bytes()).hexdigest() == data[name]["sha256"]
            idx = (key, seed, arm, steps)
            assert idx not in records
            metrics = data["metrics"]
            records[idx] = dict(pair=key.split("_")[4], seed=seed, arm=arm, steps=int(steps),
                                seconds=data["elapsed"], path=str(root / data["image"]["path"]),
                                noise=digest, **{k: metrics[k] for k in ("pose_detections", "person_count",
                                "identity_cosine", "pose_oks", "hands_gesture", "hands_placement", "background")})
    assert len(noise) == 6 and len(records) == 48 and len(sources) == 3
    summary = {}
    for arm in ("original", "count", "clean", "replace"):
        for steps in ("10", "40"):
            rows = [records[key, seed, arm, steps] for key, seed in noise]
            summary[arm + "-" + steps] = {metric: dict(n=len(vals), mean=statistics.mean(vals) if vals else None)
                for metric in ("person_count", "identity_cosine", "pose_oks", "hands_gesture",
                               "hands_placement", "background", "seconds")
                for vals in [[row[metric] for row in rows if row[metric] is not None]]}
    mapping = []
    for i in (1, 2, 3):
        sigma = schedules["10"][i]
        j = min(range(1, 40), key=lambda j: abs(schedules["40"][j] - sigma))
        def scale(sigmas, step):
            s = sigmas[step]
            return .7 * math.sqrt(s / (1-s) * (s - sigmas[step+1]))
        mapping.append(dict(index10=i, index40=j, sigma10=sigma, sigma40=schedules["40"][j],
                            std10=scale(schedules["10"], i), std40=scale(schedules["40"], j)))
    print(json.dumps(dict(summary=summary, records=list(records.values()), sde_mapping=mapping), indent=2))


if __name__ == "__main__":
    main()
