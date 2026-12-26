#!/usr/bin/env python3
"""Re-score all six matched beach arms with SDPose in the SDPose environment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("/data/shangguanrz/pic-edit-experiments/two/workflow-v2/experiments/4.beach1123-foundhand-hand-refinement")
REPO = Path("/home/shangguanrz/project/pic-edit")
if not REPO.is_dir():  # Local source checkout for the contract tests.
    REPO = ROOT.parents[1]
historical = ARCHIVE if ARCHIVE.is_dir() else REPO / "experiments/beach1123-foundhand-hand-refinement"
sys.path[:0] = [str(REPO), str(historical / "scripts")]

import evaluate_foundhand_exp as old  # noqa: E402
from src.evaluation import sdpose  # noqa: E402
from src.pose_control.qwen21_full import region_rewards  # noqa: E402


ARM = "exp8_no_b_pose_depth"
SAMPLES = tuple(f"t{i:02d}" for i in range(1, 15))
STRENGTHS = ("040", "055", "075")
METHODS = ("baseline", "foundhand_B", "foundhand_C", *STRENGTHS)
EPS = 1e-6


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_frame(path, digest):
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == digest, f"SHA256 mismatch: {path}")
    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    require(frame is not None and frame.shape == (896, 669, 3), f"Unexpected canvas: {path}")
    return frame


def load_case(root, sid):
    manifest = root / "output" / sid / "result.json"
    row = read_json(manifest)
    require(row["sample"] == sid and set(row["outputs"]) == set(STRENGTHS), str(manifest))
    parent = old.SOURCE_EXP_DIR / sid / ARM / "seed_42/generation"
    gen = read_json(parent / "generation.json")
    base = parent / "final_image.png"
    sha = gen["final_image_sha256"]
    require((gen["sample"], gen["arm_name"], gen["seed"]) == (sid, ARM, 42), f"Wrong source: {sid}")
    require(Path(row["baseline"]).resolve() == base.resolve() and row["baseline_sha256"] == sha,
            f"Wrong baseline: {sid}")
    images = {"baseline": (base, sha)}
    evidence = {"result": old.sha256_file(manifest), "generation": old.sha256_file(parent / "generation.json")}
    for exp in ("B", "C"):
        dst = ARCHIVE / "output_i2i_0k" / old.EXP_DIRS[exp] / ARM / sid / "seed_42"
        meta = dst / "refinement_meta.json"
        hist = read_json(meta)
        require((hist["exp"], hist["engine_mode"], hist["arm"], hist["sample"], hist["seed"])
                == (exp, "i2i_0k", ARM, sid, 42), f"FoundHand run mismatch: {meta}")
        require(Path(hist["baseline_image"]).resolve() == base.resolve() and hist["baseline_sha256"] == sha,
                f"FoundHand parent mismatch: {meta}")
        images[f"foundhand_{exp}"] = (dst / "refined_image.png", hist["refined_sha256"])
        evidence[f"foundhand_{exp}"] = old.sha256_file(meta)
    for strength, item in row["outputs"].items():
        path = Path(item["path"])
        require(path.is_absolute(), f"Missing absolute path: {path}")
        images[strength] = (path, item["sha256"])

    pre = old.SOURCE_EXP_DIR / sid / "_inputs/source_preprocess.json"
    info = read_json(pre)
    evidence["preprocess"] = old.sha256_file(pre)
    maps = old.POSE_1123_DIR / sid / "maps_3d.npz"
    evidence["maps_3d"] = old.sha256_file(maps)
    require(info["sample"] == sid and evidence["maps_3d"] == info["maps_3d_npz"]["sha256"],
            f"Target mismatch: {maps}")
    return images, old.load_target_scene(sid, (669, 896)), evidence


def score_hands(frame, scene, matched):
    metrics = []
    for i, person in enumerate(matched):
        metrics.append(region_rewards.pose_metrics(
            scene["pts_final"][i], scene["valid_all"][i],
            None if person is None else person["pts"],
            None if person is None else person["val"], frame.shape[:2],
        ))
    hands = {}
    for hand in scene["visible_hands"]:
        i = hand["person_idx"]
        person = matched[i]
        reg = metrics[i][hand["side_key"]]
        require(reg["applicable"], f"Ineligible target: {hand['hand_id']}")
        detected = int(person["val"][hand["slots"]].sum()) if person is not None else 0
        hands[hand["hand_id"]] = {
            "hands42": reg["training_reward"], "placement": reg["placement_reward"],
            "gesture": reg["gesture_reward"], "pck_002": reg["pck_002"],
            "visible_px": hand["visible_px"], "gt_points": reg["gt_points"],
            "matched_points": reg["matched_points"], "detected_ge8": detected >= 8,
            "wrist_delta_e": old.compute_lab_wrist_delta_e(frame, hand["hmask"], hand["famask"]),
        }
    return hands


def summarize(rows):
    hands = [hand for row in rows for hand in row["hands"].values()]
    delta = [hand["delta_hands42"] for hand in hands]
    wins = sum(d > EPS for d in delta)
    losses = sum(d < -EPS for d in delta)
    scores = {}
    for key in ("hands42", "placement", "gesture", "pck_002", "wrist_delta_e", "delta_hands42"):
        vals = [hand[key] for hand in hands if hand[key] is not None]
        scores[key] = float(np.mean(vals)) if vals else None
        scores[f"n_{key}"] = len(vals)
    return {
        "n_images": len(rows), "n_hands": len(hands), **scores,
        "detected_rate": sum(h["detected_ge8"] for h in hands) / len(hands) if hands else None,
        "wins": wins, "ties": len(delta) - wins - losses, "losses": losses,
        "changed_images": sum(row["changed_pixels"] > 0 for row in rows),
        "changed_pixels": sum(row["changed_pixels"] for row in rows),
        "two_person_images": sum(row["fg_persons_detected"] == 2 for row in rows),
    }


def save_overlay(path, frame, scene, matched):
    preview = frame.copy()
    for i, person in enumerate(matched):
        slots = list(range(18))
        for hand in scene["visible_hands"]:
            if hand["person_idx"] == i:
                slots.extend(hand["slots"])
        for slot in slots:
            if not scene["valid_all"][i, slot]:
                continue
            xy = tuple(np.rint(scene["pts_final"][i, slot]).astype(int))
            cv2.circle(preview, xy, 4, (255, 255, 255), 1, cv2.LINE_AA)
            if person is not None and person["val"][slot]:
                xy = tuple(np.rint(person["pts"][slot]).astype(int))
                cv2.circle(preview, xy, 2, (0, 220, 0) if i == 0 else (255, 110, 0), -1, cv2.LINE_AA)
    ok, pixels = cv2.imencode(".png", preview)
    require(ok, f"Failed to encode overlay: {path}")
    with path.open("xb") as f:
        f.write(pixels.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-only", action="store_true", help="Validate all files without model inference")
    args = parser.parse_args()
    root = args.root.resolve()
    cases = {sid: load_case(root, sid) for sid in SAMPLES}
    visible = sum(len(scene["visible_hands"]) for _, scene, _ in cases.values())
    require(visible == 51, f"Expected 51 eligible hands across 14 templates, got {visible}")
    for images, _, _ in cases.values():
        for path, digest in images.values():
            checked_frame(path, digest)
    print(f"Verified {len(cases)} samples, {visible} target hands, {len(cases) * len(METHODS)} images", flush=True)
    if args.check_only:
        return

    output = root / "output/evaluation.json"
    if output.exists():
        raise FileExistsError(output)
    overlay = output.parent / "evaluation_overlay"
    report = {
        "arm": ARM, "seed": 42, "pose_backend": "sdpose", "min_area": 5000,
        "device": args.device, "scoring_identity": sdpose.scoring_identity(),
        "code_sha256": {p.name: old.sha256_file(p) for p in (
            Path(__file__), Path(old.__file__), Path(sdpose.__file__), Path(region_rewards.__file__),
        )},
        "input_sha256": {sid: evidence for sid, (_, _, evidence) in cases.items()},
        "tie_epsilon": EPS, "samples": {},
    }
    print(f"Loading SDPose-Wholebody + YOLO11x on {args.device}", flush=True)
    runtime = sdpose.load_scoring_runtime(device=args.device)
    overlay.mkdir(exist_ok=False)
    for sid, (images, scene, _) in cases.items():
        rows = report["samples"][sid] = {}
        base = checked_frame(*images["baseline"])
        for method in METHODS:
            path, digest = images[method]
            frame = base if method == "baseline" else checked_frame(path, digest)
            people, raw = sdpose.score_people(frame, runtime, sort_by="x_center", min_area=5000.0, return_stats=True)
            # Keep full precision for validity and score checks near the 0.30 threshold.
            matched = old.match_people_to_target(scene, people, (669, 896))
            hands = score_hands(frame, scene, matched)
            for hid, hand in hands.items():
                initial = hands if method == "baseline" else rows["baseline"]["hands"]
                hand["delta_hands42"] = hand["hands42"] - initial[hid]["hands42"]
            preview = overlay / f"{sid}_{method}.png"
            save_overlay(preview, frame, scene, matched)
            row = rows[method] = {
                "path": str(path), "sha256": digest, "overlay": str(preview.relative_to(root)),
                "raw_persons_detected": int(raw), "fg_persons_detected": len(people),
                "changed_pixels": int(np.any(frame != base, axis=2).sum()), "hands": hands,
            }
            row.update(summarize([row]))
        print(f"{sid} finished", flush=True)
    report["overall"] = {
        method: summarize([rows[method] for rows in report["samples"].values()]) for method in METHODS
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
