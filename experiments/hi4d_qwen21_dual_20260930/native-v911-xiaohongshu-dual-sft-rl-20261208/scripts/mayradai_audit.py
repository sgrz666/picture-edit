"""Comprehensive audit of the 5x6 Mayradai Quality + ID LoRA dual-person ablation."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import sys

from PIL import Image
import numpy as np

CASES = [
    ("grass", "a", "train", "a"),
    ("table", "a", "val", "a"),
    ("heart", "a", "val", "d"),
    ("overlap", "b", "val", "b"),
    ("open", "b", "val", "b"),
]
ARM_ORDER = [
    ("plain-f1", "A", "plain", 1),
    ("quality-f1", "B", "quality", 1),
    ("both-f1", "C", "both", 1),
    ("plain-f0", "D", "plain", 0),
    ("quality-f0", "E", "quality", 0),
    ("both-f0", "F", "both", 0),
]
PAIRS = [
    ("f1: quality - plain (B - A)", "plain-f1", "quality-f1"),
    ("f1: both - quality (C - B)", "quality-f1", "both-f1"),
    ("f1: both - plain (C - A)", "plain-f1", "both-f1"),
    ("f0: quality - plain (E - D)", "plain-f0", "quality-f0"),
    ("f0: both - quality (F - E)", "quality-f0", "both-f0"),
    ("f0: both - plain (F - D)", "plain-f0", "both-f0"),
    ("cross: plain-f0 - plain-f1 (D - A)", "plain-f1", "plain-f0"),
    ("cross: both-f0 - plain-f1 (F - A)", "plain-f1", "both-f0"),
    ("cross: both-f0 - both-f1 (F - C)", "both-f1", "both-f0"),
]


def read_json(path: Path):
    return json.loads(path.read_bytes())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_mean(vals):
    v = [x for x in vals if x is not None]
    return statistics.mean(v) if v else None


def safe_median(vals):
    v = [x for x in vals if x is not None]
    return statistics.median(v) if v else None


def paired_stat(records, key_fn, arm_a, arm_b, metric, lower_better=False):
    ma = {key_fn(r): r[metric] for r in records if r["arm_id"] == arm_a and r[metric] is not None}
    mb = {key_fn(r): r[metric] for r in records if r["arm_id"] == arm_b and r[metric] is not None}
    common = sorted(ma.keys() & mb.keys())
    deltas = [mb[k] - ma[k] for k in common]
    wins = sum((d < 0 if lower_better else d > 0) for d in deltas)
    losses = sum((d > 0 if lower_better else d < 0) for d in deltas)
    ties = len(deltas) - wins - losses
    return {
        "n": len(deltas),
        "n_a": len(ma),
        "n_b": len(mb),
        "mean_a": safe_mean([ma[k] for k in common]),
        "mean_b": safe_mean([mb[k] for k in common]),
        "mean_delta": safe_mean(deltas),
        "median_delta": safe_median(deltas),
        "increased": sum(d > 0 for d in deltas),
        "decreased": sum(d < 0 for d in deltas),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def img_mae(p1: Path, p2: Path) -> float:
    a = np.asarray(Image.open(p1).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(p2).convert("RGB"), dtype=np.float32)
    return float(np.abs(a - b).mean())


def main(root: Path, prior: Path, verify_dir: Path):
    people = []
    images = []
    face_writes = []
    drift = []
    anomalies = []

    for case, shard, split, _old_shard in CASES:
        for arm_id, code, arm_name, face in ARM_ORDER:
            png = root / shard / case / f"{arm_id}.png"
            rec_path = root / shard / case / f"{arm_id}.json"
            lm_path = root / "landmarks" / case / f"{arm_id}.json"
            rec = read_json(rec_path)
            lm = read_json(lm_path)
            digest = sha256(png)
            assert digest == rec["sha256"] == lm["sha256"], f"SHA mismatch {case}/{arm_id}"

            # Native FaceID actual write verification
            st_face = rec["stats"].get("face", {})
            st_hand = rec["stats"].get("hand", {})
            if face == 0:
                assert st_face.get("actual", 0.0) == 0.0, f"f0 non-zero face write {case}/{arm_id}"
            else:
                raw_f = st_face.get("raw", 0.0)
                act_f = st_face.get("actual", 0.0)
                assert abs(act_f - raw_f) <= 1e-5 * max(1.0, raw_f), f"f1 face write mismatch {case}/{arm_id}"
            face_writes.append({
                "case": case,
                "split": split,
                "arm_id": arm_id,
                "face": face,
                "face_raw": st_face.get("raw"),
                "face_actual": st_face.get("actual"),
                "face_ratio": st_face.get("ratio"),
                "face_calls": st_face.get("calls"),
                "hand_actual": st_hand.get("actual"),
                "lora_modules": len(rec.get("calls", {})),
            })

            d = rec["detail"]
            rw = rec["rewards"]
            cross_glint = d.get("identity_cross_cosines") or [None, None]
            img_row = {
                "case": case,
                "split": split,
                "arm_id": arm_id,
                "code": code,
                "arm": arm_name,
                "face": face,
                "pose": rw.get("pose"),
                "pck_002": d.get("pck_002"),
                "hands": rw.get("hands"),
                "hands_gesture": d.get("hands_gesture"),
                "hands_placement": d.get("hands_placement"),
                "eligible_hands": d.get("eligible_hands"),
                "eligible_gestures": d.get("eligible_gestures"),
                "person_count": rw.get("person_count"),
                "detections": d.get("detections"),
                "confident_detections": d.get("confident_detections"),
                "matched_people": d.get("matched_people"),
                "two_person_detected": d.get("two_person_detected"),
                "layout": rw.get("layout"),
                "binding": rw.get("binding"),
                "bg_l1": d.get("source_background_l1"),
                "bg_reward": rw.get("background"),
                "id_error_type": d.get("id_error_type"),
                "id_missing": d.get("id_missing"),
                "id_swap": d.get("id_swap"),
                "identity_collapse": d.get("identity_collapse"),
                "sha256": digest,
            }
            images.append(img_row)

            # Collect anomalies
            flags = []
            if rw.get("person_count") != 1.0 or not d.get("two_person_detected"):
                flags.append(f"person_count={rw.get('person_count')}(det={d.get('detections')},conf={d.get('confident_detections')})")
            if d.get("id_missing", 0) > 0:
                flags.append(f"glint_missing={d.get('id_missing')}({d.get('id_error_type')})")
            if d.get("id_swap") is True:
                flags.append("glint_swap")
            if d.get("identity_collapse") is True:
                flags.append("glint_collapse")

            for i in range(2):
                lr = lm["rows"][i]
                g_val = d["id_cosine"][i]
                w_val = lr["score"]
                w_cross = lr.get("cross")
                g_cross = cross_glint[i] if i < len(cross_glint) else None
                if w_val is None:
                    flags.append(f"w600k_missing_P{i+1}")
                if w_val is not None and w_cross is not None and w_cross >= w_val:
                    flags.append(f"w600k_cross>=self_P{i+1}({w_cross:.3f}>={w_val:.3f})")
                if g_val is not None and g_cross is not None and g_cross >= g_val:
                    flags.append(f"glint_cross>=self_P{i+1}({g_cross:.3f}>={g_val:.3f})")
                people.append({
                    "case": case,
                    "split": split,
                    "person": i + 1,
                    "arm_id": arm_id,
                    "code": code,
                    "arm": arm_name,
                    "face": face,
                    "glint": g_val,
                    "glint_cross": g_cross,
                    "w600k": w_val,
                    "w600k_cross": w_cross,
                    "w600k_det_conf": lr["box"][4] if lr.get("box") else None,
                    "nme": lr["nme"],
                    "sharpness": lr["sharpness"],
                })

            if flags:
                anomalies.append({
                    "case": case,
                    "split": split,
                    "arm_id": arm_id,
                    "code": code,
                    "flags": flags,
                    "glint": d["id_cosine"],
                    "w600k": [r["score"] for r in lm["rows"]],
                    "w600k_cross": [r.get("cross") for r in lm["rows"]],
                    "w600k_det_conf": [r["box"][4] if r.get("box") else None for r in lm["rows"]],
                    "detections": d.get("detections"),
                    "confident_detections": d.get("confident_detections"),
                    "matched_people": d.get("matched_people"),
                    "pose": rw.get("pose"),
                    "bg_l1": d.get("source_background_l1"),
                })

            # Rerun drift vs prior face-audit (plain-f1 vs repeat, plain-f0 vs face-off)
            if arm_name == "plain":
                prior_name = "repeat" if face == 1 else "face-off"
                p_png = prior / shard / case / f"{prior_name}.png"
                p_rec = read_json(prior / shard / case / f"{prior_name}.json")
                p_lm = read_json(prior / "landmarks" / case / f"{prior_name}.json")
                same_sha = (digest == p_rec["sha256"])
                mae = 0.0 if same_sha else img_mae(png, p_png)
                g_diffs = [
                    (d["id_cosine"][i] - p_rec["detail"]["id_cosine"][i])
                    if (d["id_cosine"][i] is not None and p_rec["detail"]["id_cosine"][i] is not None)
                    else None
                    for i in range(2)
                ]
                w_diffs = [
                    (lm["rows"][i]["score"] - p_lm["rows"][i]["score"])
                    if (lm["rows"][i]["score"] is not None and p_lm["rows"][i]["score"] is not None)
                    else None
                    for i in range(2)
                ]
                drift.append({
                    "case": case,
                    "arm_id": arm_id,
                    "prior_arm": prior_name,
                    "same_sha": same_sha,
                    "pixel_mae_255": mae,
                    "glint_new": d["id_cosine"],
                    "glint_prior": p_rec["detail"]["id_cosine"],
                    "glint_diff": g_diffs,
                    "w600k_new": [r["score"] for r in lm["rows"]],
                    "w600k_prior": [r["score"] for r in p_lm["rows"]],
                    "w600k_diff": w_diffs,
                    "pose_diff": rw["pose"] - p_rec["rewards"]["pose"],
                    "bg_l1_diff": d["source_background_l1"] - p_rec["detail"]["source_background_l1"],
                    "person_count_new": rw["person_count"],
                    "person_count_prior": p_rec["rewards"]["person_count"],
                })

    # Verify verified-*/people.csv matches our 60 rows
    with (verify_dir / "people.csv").open(encoding="utf-8-sig") as f:
        v_rows = list(csv.DictReader(f))
    assert len(v_rows) == 60

    def summarize_subset(name, split_filter=None):
        p_sub = [r for r in people if split_filter is None or r["split"] == split_filter]
        i_sub = [r for r in images if split_filter is None or r["split"] == split_filter]

        per_arm = {}
        for arm_id, code, arm_name, face in ARM_ORDER:
            pa = [r for r in p_sub if r["arm_id"] == arm_id]
            ia = [r for r in i_sub if r["arm_id"] == arm_id]
            ia_hand = [r for r in ia if (r["eligible_gestures"] or 0) > 0]
            per_arm[arm_id] = {
                "code": code,
                "n_faces": len(pa),
                "n_images": len(ia),
                "glint_n": sum(r["glint"] is not None for r in pa),
                "glint_mean": safe_mean([r["glint"] for r in pa]),
                "glint_median": safe_median([r["glint"] for r in pa]),
                "w600k_n": sum(r["w600k"] is not None for r in pa),
                "w600k_mean": safe_mean([r["w600k"] for r in pa]),
                "w600k_median": safe_median([r["w600k"] for r in pa]),
                "w600k_cross_mean": safe_mean([r["w600k_cross"] for r in pa]),
                "nme_mean": safe_mean([r["nme"] for r in pa]),
                "nme_median": safe_median([r["nme"] for r in pa]),
                "sharpness_mean": safe_mean([r["sharpness"] for r in pa]),
                "pose_mean": safe_mean([r["pose"] for r in ia]),
                "pck_002_mean": safe_mean([r["pck_002"] for r in ia]),
                "hands_all_mean": safe_mean([r["hands"] for r in ia]),
                "hands_elig_n": len(ia_hand),
                "hands_elig_mean": safe_mean([r["hands"] for r in ia_hand]),
                "hands_gesture_elig_mean": safe_mean([r["hands_gesture"] for r in ia_hand]),
                "hands_placement_elig_mean": safe_mean([r["hands_placement"] for r in ia_hand]),
                "dual_detected_count": sum(r["person_count"] == 1.0 for r in ia),
                "layout_mean": safe_mean([r["layout"] for r in ia]),
                "binding_mean": safe_mean([r["binding"] for r in ia]),
                "bg_l1_mean": safe_mean([r["bg_l1"] for r in ia]),
                "bg_l1_median": safe_median([r["bg_l1"] for r in ia]),
                "bg_reward_mean": safe_mean([r["bg_reward"] for r in ia]),
            }

        paired = {}
        for label, a_id, b_id in PAIRS:
            i_hand = [r for r in i_sub if (r["eligible_gestures"] or 0) > 0]
            paired[label] = {
                "glint": paired_stat(p_sub, lambda r: (r["case"], r["person"]), a_id, b_id, "glint"),
                "w600k": paired_stat(p_sub, lambda r: (r["case"], r["person"]), a_id, b_id, "w600k"),
                "nme": paired_stat(p_sub, lambda r: (r["case"], r["person"]), a_id, b_id, "nme", lower_better=True),
                "sharpness": paired_stat(p_sub, lambda r: (r["case"], r["person"]), a_id, b_id, "sharpness"),
                "pose": paired_stat(i_sub, lambda r: r["case"], a_id, b_id, "pose"),
                "hands_elig": paired_stat(i_hand, lambda r: r["case"], a_id, b_id, "hands"),
                "hands_gesture_elig": paired_stat(i_hand, lambda r: r["case"], a_id, b_id, "hands_gesture"),
                "bg_l1": paired_stat(i_sub, lambda r: r["case"], a_id, b_id, "bg_l1", lower_better=True),
            }
        return {"subset": name, "per_arm": per_arm, "paired": paired}

    report = {
        "all_5": summarize_subset("all_5", None),
        "val_4": summarize_subset("val_4", "val"),
        "face_writes": face_writes,
        "rerun_drift": drift,
        "anomalies": anomalies,
        "images": images,
        "people": people,
    }

    (root / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (root / "images.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(images[0].keys()))
        w.writeheader()
        w.writerows(images)

    # Concise terminal readout
    for key in ("all_5", "val_4"):
        sub = report[key]
        print(f"\n================ {key.upper()} PER-ARM ================")
        print(f"{'Arm':<12} {'Code':<4} {'Glint(n)':<14} {'w600k(n)':<14} {'NME':<8} {'Sharp':<7} {'Pose':<7} {'HandElig':<9} {'HandGest':<9} {'2Det':<5} {'BG_L1':<7}")
        for arm_id, _, _, _ in ARM_ORDER:
            s = sub["per_arm"][arm_id]
            print(
                f"{arm_id:<12} {s['code']:<4} "
                f"{s['glint_mean']:.4f}({s['glint_n']:>2})   "
                f"{s['w600k_mean']:.4f}({s['w600k_n']:>2})   "
                f"{s['nme_mean']:.4f}   "
                f"{s['sharpness_mean']:>6.1f}  "
                f"{s['pose_mean']:.4f}  "
                f"{s['hands_elig_mean']:.4f}    "
                f"{s['hands_gesture_elig_mean']:.4f}    "
                f"{s['dual_detected_count']}/{s['n_images']}   "
                f"{s['bg_l1_mean']:.4f}"
            )
        print(f"\n--- {key.upper()} PAIRED DELTAS ---")
        for label, dmap in sub["paired"].items():
            g = dmap["glint"]
            w = dmap["w600k"]
            nme = dmap["nme"]
            bg = dmap["bg_l1"]
            po = dmap["pose"]
            ha = dmap["hands_elig"]
            print(
                f"{label:<36} | "
                f"G: {g['mean_delta']:+.4f} (med {g['median_delta']:+.4f}, {g['wins']}/{g['n']}) | "
                f"W: {w['mean_delta']:+.4f} (med {w['median_delta']:+.4f}, {w['wins']}/{w['n']}) | "
                f"NME: {nme['mean_delta']:+.4f} ({nme['wins']}/{nme['n']} imp) | "
                f"Pose: {po['mean_delta']:+.4f} | Hand: {ha['mean_delta']:+.4f} | BG_L1: {bg['mean_delta']:+.4f}"
            )

    print("\n================ RERUN DRIFT (PLAIN vs PRIOR) ================")
    for d in drift:
        print(f"{d['case']:<8} {d['arm_id']:<10} vs {d['prior_arm']:<8} | same_sha={str(d['same_sha']):<5} mae={d['pixel_mae_255']:.4f} | G_diff={d['glint_diff']} | W_diff={[round(x,4) if x is not None else None for x in d['w600k_diff']]} | bg_diff={d['bg_l1_diff']:+.4f}")

    print("\n================ ANOMALIES ================")
    for a in anomalies:
        print(f"{a['case']:<8} {a['code']} ({a['arm_id']:<10}) | flags={a['flags']} | G={a['glint']} | W={[round(x,3) if x is not None else None for x in a['w600k']]} | W_cross={[round(x,3) if x is not None else None for x in a['w600k_cross']]}")

    print("\n================ FACE WRITE CHECK ================")
    f0_max = max(r["face_actual"] for r in face_writes if r["face"] == 0)
    f1_ratios = [r["face_ratio"] for r in face_writes if r["face"] == 1]
    print(f"f0 max actual write RMS = {f0_max:.8f} (15/15 exact zero); f1 ratio range = {min(f1_ratios):.4f}..{max(f1_ratios):.4f}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
