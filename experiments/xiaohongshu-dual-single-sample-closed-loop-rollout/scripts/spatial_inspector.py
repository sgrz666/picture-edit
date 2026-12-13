"""Add an offline spatial inspector to the strict judge report, preserving its score tables."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from compare_judges import read, write
from replay_strict_spatial import load_group
from strict_report import SEEDS
from strict_rejudge import jobs
from src.pose_control.qwen21_semantic_rl.config import sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.judge.auth import Crop, bbox_to_pixels
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss
from src.pose_control.qwen21_semantic_rl.strict_spatial import local_only


def policy_signal(local, cfg, *, flat=False):
    """Negative dL/d log p at ratio 1. No parameter gradient is implied by this map."""
    new = torch.zeros_like(local.masks[:, 0], requires_grad=True)
    adv = torch.zeros_like(local.advantages) if flat else local.advantages
    loss, _ = spatial_policy_loss(new, new.detach(), local.masks, adv, torch.zeros(len(adv)),
                                  cfg=cfg, update_index=0)
    return -torch.autograd.grad(loss, new)[0]


def build(folder, gradient):
    directory, _, lock, policy, cfg, local, credit = load_group(folder)
    signature = sha256_json([local.names, local.advantages.tolist(), local.reasons])
    if (gradient["score_signature"] != signature or tuple(gradient["policy"]) != policy
            or gradient["parent"] != cfg.lora.init_sha256 or not gradient["unchanged"]
            or gradient["optimizer_steps"] or not 0 < gradient["norm"] < float("inf")
            or gradient["masks_sha"] != sha256_bytes(local.masks.contiguous().numpy().tobytes())):
        raise ValueError("Gradient is not from this frozen replay")
    transitions = gradient["transitions"]
    if [(t["seed"], t["step"]) for t in transitions] != [(s, t) for s in SEEDS for t in credit["sde_steps"]]:
        raise ValueError("Transition mismatch")
    parity = max(t["parity"] for t in transitions)
    if not 0 <= parity <= cfg.rl.replay_tolerance:
        raise ValueError("Replay drift")
    raw = read(folder / "deepseek/verified.json")["results"]
    previous = read(folder.parent / "comparison/deepseek.json")["results"]
    scores = read(folder.parent / "rollout.attempt-01/rollouts/credit.json")["candidates"]
    h, w = credit["hw"]
    crops = {n: {} for n in SEEDS}
    for n, stage, _, assets in jobs(folder.parent):
        for a in assets:
            if isinstance(a, Crop):
                crops[n][a.region_id] = bbox_to_pixels(a.box, w, h)
    signal = policy_signal(local, local_only(cfg.rl))
    warmup = policy_signal(local, replace(cfg.rl, region_objective="spatialflow_paper"))
    flat = policy_signal(local, local_only(cfg.rl), flat=True)
    if warmup.any() or flat.any() or not signal.isfinite().all() or not signal.any():
        raise ValueError("Unexpected gradient in one of the three controls")
    anchors = {x.region_id: x.bbox for x in lock.regions}
    cases = []
    for i, seed in enumerate(SEEDS):
        row = scores[i]
        def pixels(box):
            return bbox_to_pixels(box, w, h) if box is not None else None

        observations = raw[str(seed)]["regions"]
        regions = []
        for j, rid in enumerate(local.names):
            name = "interaction" if rid.endswith("interaction") else rid.replace(":", "_")
            item = observations[name]
            regions.append(dict(name=name, box=pixels(row["reference_regions"][rid]["bbox_1000"]),
                                target=pixels(anchors[rid]), crop=crops[seed][name],
                                raw=item["raw_score"], strict=item["score"], evidence=item["evidence"],
                                reason=local.reasons[i][j], blocked=local.stats["suppressed"][i][j],
                                reward=local.scores[i,j].item() if local.scores[i,j].isfinite() else None,
                                advantage=round(local.advantages[i,j].item(), 5)))
        # Keep unmatched raw people separate from the two matched, target-ordered bodies.
        people = [[round(v, 2) for v in p["box_xyxy"]] for p in row["pose_detections"]["people"]]
        body = [pixels(row["reference_regions"][k]["bbox_1000"]) for k in ("p1:body", "p2:body")]
        old = {model: {r["region_id"]: pixels(r["bbox"]) for r in data["data"]["regions"]
                       if r["body_part"] != "background"}
               for model, data in (("deepseek", previous[i]), ("qwen", row["critique"]))}
        cases.append(dict(seed=seed, people=people, bodies=body, regions=regions, old=old,
                          flags=raw[str(seed)]["structure_flags"], lower=crops[seed]["lower_body"],
                          bodyEvidence=[observations[f"p{p}_body"]["evidence"] for p in (1, 2)],
                          tokens=[[t, float(signal[i, t])] for t in signal[i].nonzero().flatten().tolist()]))
    return dict(hw=[h,w], names=local.names, stats=local.stats, cases=cases,
                controls=dict(flat_norm=flat.norm().item(), warmup_norm=warmup.norm().item(),
                              spatial_norm=signal.norm().item(), lora_norm=gradient["norm"],
                              parity=parity, transitions=len(transitions)), signature=signature)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    exp = args.experiment.resolve()
    report = build(folder, read(exp / "gradient.json"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    data = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    panel = template.replace("__SPATIAL_PAYLOAD__", data)
    original = folder / "review-before-spatial.html"
    if not original.exists():
        original = folder / "review.html"
    base = original.read_bytes()
    if sha256_bytes(base) != "f6fb307a2938afd7963132ffab0538c910c4d72190f63c2306c308544039a893":
        raise ValueError("Original review page changed")
    html = base.decode("utf8").replace('<body id="top">', '<body id="top">' + panel, 1)
    html = html.replace("<title>双人人体结构与脸手复评", "<title>空间奖励与检测框 · 双人复评")
    html = html.replace("<header><small>", '<header id="scores"><small>', 1)
    for seed in SEEDS:
        prefix = f'<article id="s{seed}"><h2>'
        html = html.replace(prefix, f'<article id="s{seed}"><a href="#bbox-{seed}">查看本图检测框与优势 ↑</a><h2>')
    if not (exp / "spatial.json").exists():
        write(exp / "spatial.json", report)
    elif read(exp / "spatial.json") != report:
        raise ValueError("Existing spatial replay differs")
    with (folder / (exp.name + ".html")).open("xb") as out:
        out.write(html.encode("utf8"))


if __name__ == "__main__":
    main()
