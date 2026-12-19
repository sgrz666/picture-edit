"""Paired prompt and Euler step ablation on three frozen training cases."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

from pilot_pool import sd
from src.pose_control.qwen21_semantic_rl.correspondence import two_image_prompt
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.evaluation import (
    SDPoseWorker, _cases, _open_arm, _pinned_lora, _read_image, _score_arm,
    build_reward_target, load_reward_bank,
)

PIN = "a155b7e8dc9b55c89ae7746ba076e077c5f751e718a23cd1c3f695505e793ce0"
COUNT = "Show exactly the same two people from <image1>, each appearing once, with no additional people."
REPLACE = (
    "Move both people from <image1> into the poses in <image2>. " + COUNT +
    " Replace their original poses completely. Reconstruct the background wherever their original "
    "bodies, arms, hands, legs and feet have moved away. Each person has one head, two arms and two legs. "
    "Follow the skeleton for every shoulder, elbow, wrist, hip, knee and ankle. Preserve each person's "
    "face, hair, clothing, accessories, the camera viewpoint and the scene. Render a single natural photograph. "
)
POSE = {
    "1420": "Both dancers bend their knees. The dark-haired person stands in front on the left and the pink-haired person behind on the right. Each raises one fist above the head. Keep the fists separate.",
    "1354": "Both people stand with both feet on the ground, hold their inner hands together at waist height and wave with their outer hands near shoulder height. Allow natural finger occlusion.",
    "1374": "Both people balance on one leg with their other knee bent as shown in the skeleton. Match the hand locations and finger gestures in the guide.",
}


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def run(run_root, seed, variants=None):
    if not __debug__ or seed not in (20261214, 20261215):
        raise ValueError("Use an approved paired seed with assertions")
    cfg = load_config(run_root / "to-11/config.json")
    path = run_root / "to-11/checkpoint-000011/pytorch_lora_weights.safetensors"
    pinned = _pinned_lora(path, PIN, arm="u11", base_sha=cfg.base_manifest_sha256)
    assert pinned["checkpoint"]["step"] == 11 and json.loads((run_root / "completed.json").read_bytes())["sha256"] == PIN
    plan = json.loads((run_root / "plan.json").read_bytes())
    ids = plan["chosen"]
    cases = _cases(cfg, [run_root / "conditions" / g / "manifest.json" for g in ids], ids)
    out = Path(f"seed-{seed}").resolve()
    out.mkdir()
    prompts = {}
    for i, case in enumerate(cases, 10):
        pair = case.group_id.split("_")[4]
        for j in range(8):
            item = run_root / f"to-11/batch-{i:04d}" / case.group_id / f"{j:04d}/rollout.json"
            c = json.loads(item.read_bytes())["condition"]
            assert c["prompt"] == case.prompt and [r["role"] for r in c["references"]] == ["source", "pose"]
            assert [r["sha256"] for r in c["references"]] == [case.source.sha256, case.pose.sha256]
        prompts[case.group_id] = dict(original=case.prompt, count=COUNT + "\n" + case.prompt,
                                      clean=two_image_prompt(case.prompt),
                                      replace=REPLACE + POSE[pair] + " Keep the skeleton invisible.")
        if variants:
            prompts[case.group_id] = {k: prompts[case.group_id][k] for k in variants}
    write(out / "prompts.json", prompts)
    with SDPoseWorker(sd, device="cuda:0") as worker:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        targets = {c.group_id: build_reward_target(_read_image(c.source), c.target_people, bank, hw=c.hw,
                   foreground=c.foreground, person_mapping=c.person_mapping, target_canvas=c.target_canvas,
                   source_canvas=c.source_canvas) for c in cases}
        pipe, base_sha, policy, loading = _open_arm(cfg, pinned, device="cuda:0")
        write(out / "pins.json", dict(seed=seed, lora=pinned, evaluator=evaluator, policy=policy, base=base_sha))
        for case in cases:
            key = case.group_id
            noise = None
            for steps in (10, 40):
                for variant, text in prompts[key].items():
                    label = f"{variant}-{steps}"
                    arm = {key: {"arms": {}}}
                    start = time.monotonic()
                    _score_arm(cfg, label, pinned, [replace(case, prompt=text)], targets, bank, arm,
                               pipe=pipe, base_sha=base_sha, policy=policy, loading=loading,
                               output=out, seed=seed, steps=steps)
                    result = arm[key]["arms"][label]
                    elapsed = time.monotonic() - start
                    noise = noise or result["fairness"]["initial_noise_sha256"]
                    assert noise == result["fairness"]["initial_noise_sha256"]
                    write(out / "groups" / key / (label + ".json"), dict(**result, elapsed=elapsed,
                          prompt_sha=sha256_bytes(text.encode()), manifest_sha=case.manifest_sha256))
                    print(key, label, round(elapsed, 2), result["metrics"]["pose_detections"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3:])
