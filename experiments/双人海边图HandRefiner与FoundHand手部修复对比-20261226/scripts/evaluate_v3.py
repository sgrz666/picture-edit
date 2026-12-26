#!/usr/bin/env python3
"""Evaluate V3 cohort (14 images, 4 arms) with SDPose + unified appearance/seam/telemetry for Beach & V3.

Runs inside the SDPose venv:
  CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21 \
  /data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python evaluate_v3.py --root <run_dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("/data/shangguanrz/pic-edit-experiments/two/workflow-v2/experiments/4.beach1123-foundhand-hand-refinement")
REPO = Path("/home/shangguanrz/project/pic-edit")
if not REPO.is_dir():
    REPO = ROOT.parents[1]
sys.path[:0] = [str(REPO), str(ARCHIVE / "scripts")]

import evaluate_foundhand_exp as old  # noqa: E402
from src.evaluation import sdpose  # noqa: E402
from src.pose_control.qwen21_full import region_rewards  # noqa: E402

STRENGTHS = ("040", "055", "075")
METHODS_V3 = ("baseline", *STRENGTHS)
BEACH_SAMPLES = tuple(f"t{i:02d}" for i in range(1, 15))
EPS = 1e-6


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bgr_checked(path: Path, expected_sha: str | None = None) -> np.ndarray:
    raw = path.read_bytes()
    if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"SHA256 mismatch: {path}")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def finite_or_none(val: float | None) -> float | None:
    if val is None:
        return None
    v = float(val)
    return v if math.isfinite(v) else None


def mean_or_none(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(np.mean(clean)), 4) if clean else None


def bgr_to_cielab(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = lab[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab[..., 1] - 128.0
    lab[..., 2] = lab[..., 2] - 128.0
    return lab


def compute_roi_appearance(base_bgr: np.ndarray, ref_bgr: np.ndarray, alpha_u8: np.ndarray, box: list[int]) -> dict[str, Any]:
    """Compute CIELAB skin tone shift, boundary ring Delta-E, and seam gradient ratio inside an ROI."""
    x0, y0, x1, y1 = box
    h, w = base_bgr.shape[:2]
    pad = 24
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(w, x1 + pad), min(h, y1 + pad)
    a_sub = alpha_u8[py0:py1, px0:px1]
    b_sub = base_bgr[py0:py1, px0:px1]
    r_sub = ref_bgr[py0:py1, px0:px1]

    inner = a_sub >= 128
    any_a = a_sub > 0
    if int(inner.sum()) < 20:
        inner = any_a
    if int(inner.sum()) < 20:
        return {
            "skin_delta_e_vs_base": None,
            "ring_delta_e_base": None,
            "ring_delta_e_ref": None,
            "ring_delta_e_increase": None,
            "seam_grad_ratio": None,
        }

    lab_b = bgr_to_cielab(b_sub)
    lab_r = bgr_to_cielab(r_sub)
    skin_de = float(np.linalg.norm(np.median(lab_r[inner], axis=0) - np.median(lab_b[inner], axis=0)))

    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    any_u8 = any_a.astype(np.uint8)
    ring = (cv2.dilate(any_u8, k_outer) > 0) & (cv2.dilate(any_u8, k_inner) == 0)
    if int(ring.sum()) >= 20:
        rde_b = float(np.linalg.norm(np.median(lab_b[inner], axis=0) - np.median(lab_b[ring], axis=0)))
        rde_r = float(np.linalg.norm(np.median(lab_r[inner], axis=0) - np.median(lab_r[ring], axis=0)))
        rde_inc = rde_r - rde_b
    else:
        rde_b = rde_r = rde_inc = None

    boundary = (a_sub > 0) & (a_sub < 255)
    if int(boundary.sum()) >= 20:
        gb = cv2.cvtColor(b_sub, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gr = cv2.cvtColor(r_sub, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mb = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
        mr = np.hypot(cv2.Sobel(gr, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3))
        denom = float(np.mean(mb[boundary]))
        grad_ratio = float(np.mean(mr[boundary]) / denom) if denom > 1e-3 else None
    else:
        grad_ratio = None

    return {
        "skin_delta_e_vs_base": round(skin_de, 4),
        "ring_delta_e_base": round(rde_b, 4) if rde_b is not None else None,
        "ring_delta_e_ref": round(rde_r, 4) if rde_r is not None else None,
        "ring_delta_e_increase": round(rde_inc, 4) if rde_inc is not None else None,
        "seam_grad_ratio": round(grad_ratio, 4) if grad_ratio is not None else None,
    }


def build_v3_target_scene(rec: dict[str, Any]) -> dict[str, Any]:
    cond = read_json(Path(rec["condition_manifest"]))
    group = cond["groups"][0]
    tp_list = group["target_people"]
    x0, y0, x1, y1 = rec["valid_rect"]

    pts_list, val_list, box_list = [], [], []
    visible_hands = []
    target_ids = {t["id"] for t in rec["targets"]}

    for i, tp in enumerate(tp_list):
        pts = np.asarray(tp["points"], dtype=np.float64)
        sc = np.asarray(tp["scores"], dtype=np.float64)
        if pts.shape != (134, 2) or sc.shape != (134,):
            raise ValueError(f"Expected 134 geometry slots in {rec['condition_manifest']}")
        val = (
            np.isfinite(pts).all(axis=1)
            & np.isfinite(sc)
            & (sc >= 0.30)
            & (pts[:, 0] >= x0)
            & (pts[:, 0] < x1)
            & (pts[:, 1] >= y0)
            & (pts[:, 1] < y1)
        )
        pts_list.append(pts)
        val_list.append(val)
        box_list.append(np.asarray(tp["box_xyxy"], dtype=np.float64))

        for side_key, region_suffix, slots in (
            ("left_hand", "left_hand", list(range(92, 113))),
            ("right_hand", "right_hand", list(range(113, 134))),
        ):
            if int(val[slots].sum()) >= 8:
                hid = f"p{i+1}:{region_suffix}"
                visible_hands.append({
                    "person_idx": i,
                    "side_key": side_key,
                    "hand_id": hid,
                    "slots": slots,
                    "is_v3_defect_target": hid in target_ids,
                })

    return {
        "pts_final": np.stack(pts_list, axis=0),
        "valid_all": np.stack(val_list, axis=0),
        "person_boxes": np.stack(box_list, axis=0),
        "visible_hands": visible_hands,
    }


def score_v3_hands(frame_bgr: np.ndarray, scene: dict[str, Any], matched: list[dict | None]) -> dict[str, Any]:
    metrics = []
    for i, person in enumerate(matched):
        metrics.append(region_rewards.pose_metrics(
            scene["pts_final"][i], scene["valid_all"][i],
            None if person is None else person["pts"],
            None if person is None else person["val"],
            frame_bgr.shape[:2],
        ))
    hands = {}
    for hand in scene["visible_hands"]:
        i = hand["person_idx"]
        person = matched[i]
        reg = metrics[i][hand["side_key"]]
        if not reg["applicable"]:
            continue
        detected = int(person["val"][hand["slots"]].sum()) if person is not None else 0
        hands[hand["hand_id"]] = {
            "is_v3_defect_target": hand["is_v3_defect_target"],
            "hands42": finite_or_none(reg["training_reward"]),
            "placement": finite_or_none(reg["placement_reward"]),
            "gesture": finite_or_none(reg["gesture_reward"]),
            "pck_002": finite_or_none(reg["pck_002"]),
            "gt_points": int(reg["gt_points"]),
            "matched_points": int(reg["matched_points"]),
            "detected_ge8": detected >= 8,
        }
    return hands


def save_overlay(path: Path, frame: np.ndarray, scene: dict[str, Any], matched: list[dict | None]) -> None:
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
    ok, buf = cv2.imencode(".png", preview)
    if not ok:
        raise RuntimeError(f"Failed to encode overlay: {path}")
    path.write_bytes(buf.tobytes())


def summarize_v3(rows: list[dict[str, Any]], only_targets: bool = False) -> dict[str, Any]:
    hands = [
        h for r in rows for h in r["hands"].values()
        if (not only_targets or h["is_v3_defect_target"])
    ]
    deltas = [h["delta_hands42"] for h in hands if h.get("delta_hands42") is not None]
    wins = sum(d > EPS for d in deltas)
    losses = sum(d < -EPS for d in deltas)
    out: dict[str, Any] = {
        "n_images": len(rows),
        "n_hands": len(hands),
        "detected_rate": round(sum(h["detected_ge8"] for h in hands) / len(hands), 4) if hands else None,
        "wins": wins,
        "ties": len(deltas) - wins - losses,
        "losses": losses,
        "changed_images": sum(r["changed_pixels"] > 0 for r in rows),
        "changed_pixels": sum(r["changed_pixels"] for r in rows),
        "outside_mask_changed_pixels": sum(r.get("outside_mask_changed_pixels", 0) for r in rows),
        "two_person_images": sum(r["fg_persons_detected"] == 2 for r in rows),
    }
    for key in ("hands42", "placement", "gesture", "pck_002", "delta_hands42"):
        vals = [h.get(key) for h in hands if h.get(key) is not None]
        out[key] = round(float(np.mean(vals)), 4) if vals else None
        out[f"n_{key}"] = len(vals)
    return out


def collect_telemetry_and_appearance(run_root: Path, cohort_samples: dict[str, list[str]]) -> dict[str, Any]:
    """Verify outside-mask zero-change, compute ROI appearance/seam metrics, runtime, VRAM & coverage."""
    summary: dict[str, Any] = {"cohorts": {}, "by_sample": {}}
    all_secs, all_vram = [], []
    total_rois_planned, total_rois_ok = 0, 0
    outside_total = 0

    for cohort, sids in cohort_samples.items():
        c_secs, c_vram = [], []
        c_planned, c_ok, c_skipped, c_depth_fail, c_face_prot = 0, 0, 0, 0, 0
        c_outside = 0
        c_arm_app: dict[str, dict[str, list[float]]] = {
            a: {"skin_de": [], "ring_de_inc": [], "seam_ratio": []} for a in STRENGTHS
        }
        c_tags: dict[str, int] = {"near_face": 0, "hands_overlap": 0}

        for sid in sids:
            sdir = run_root / "output" / sid
            res = read_json(sdir / "result.json")
            base_bgr = load_bgr_checked(Path(res["baseline"]), res["baseline_sha256"])
            alpha_u8 = cv2.imread(str(sdir / "alpha.png"), cv2.IMREAD_GRAYSCALE)
            if alpha_u8 is None:
                raise FileNotFoundError(sdir / "alpha.png")

            c_skipped += len(res.get("skipped", []))
            rois_info = []
            for r in res["rois"]:
                c_planned += 1
                total_rois_planned += 1
                st = r["status"]
                if st == "ok":
                    c_ok += 1
                    total_rois_ok += 1
                    if r.get("seconds") is not None:
                        c_secs.append(float(r["seconds"]))
                        all_secs.append(float(r["seconds"]))
                    if r.get("peak_vram_mb") is not None:
                        c_vram.append(float(r["peak_vram_mb"]))
                        all_vram.append(float(r["peak_vram_mb"]))
                elif st == "depth_failed":
                    c_depth_fail += 1
                elif st == "face_protected":
                    c_face_prot += 1
                for t in r.get("tags", []):
                    c_tags[t] = c_tags.get(t, 0) + 1
                rois_info.append({
                    "id": r["id"], "target": r.get("target"), "box": r["box"],
                    "status": st, "tags": r.get("tags", []), "seconds": r.get("seconds"),
                    "peak_vram_mb": r.get("peak_vram_mb"), "appearance": {},
                })

            arm_checks = {}
            for a in STRENGTHS:
                item = res["outputs"][a]
                ref_bgr = load_bgr_checked(Path(item["path"]), item["sha256"])
                delta = np.any(ref_bgr != base_bgr, axis=2)
                out_px = int((delta & (alpha_u8 == 0)).sum())
                c_outside += out_px
                outside_total += out_px
                arm_checks[a] = {
                    "changed_pixels": int(delta.sum()),
                    "outside_mask_changed_pixels": out_px,
                    "recorded_outside": item.get("outside_mask_changed_pixels", 0),
                    "recorded_face_protected": item.get("face_protected_changed_pixels", 0),
                }
                for ri in rois_info:
                    if ri["status"] == "ok":
                        app = compute_roi_appearance(base_bgr, ref_bgr, alpha_u8, ri["box"])
                        ri["appearance"][a] = app
                        if app["skin_delta_e_vs_base"] is not None:
                            c_arm_app[a]["skin_de"].append(app["skin_delta_e_vs_base"])
                        if app["ring_delta_e_increase"] is not None:
                            c_arm_app[a]["ring_de_inc"].append(app["ring_delta_e_increase"])
                        if app["seam_grad_ratio"] is not None:
                            c_arm_app[a]["seam_ratio"].append(app["seam_grad_ratio"])

            summary["by_sample"][sid] = {
                "cohort": cohort,
                "image_wh": res["image_wh"],
                "skipped": res.get("skipped", []),
                "unmatched": res.get("unmatched", []),
                "arm_checks": arm_checks,
                "rois": rois_info,
            }

        summary["cohorts"][cohort] = {
            "n_images": len(sids),
            "rois_planned": c_planned,
            "rois_ok": c_ok,
            "rois_depth_failed": c_depth_fail,
            "rois_face_protected": c_face_prot,
            "rois_skipped_sdpose": c_skipped,
            "coverage_of_planned": round(c_ok / c_planned, 4) if c_planned else None,
            "mean_seconds_per_hand_3arms": mean_or_none(c_secs),
            "mean_seconds_per_hand_1arm_est": round(float(np.mean(c_secs)) / 3.0, 3) if c_secs else None,
            "max_peak_vram_mb": round(max(c_vram), 1) if c_vram else None,
            "outside_mask_changed_pixels_total": c_outside,
            "tags_count": c_tags,
            "appearance_by_arm": {
                a: {
                    "mean_skin_delta_e_vs_base": mean_or_none(v["skin_de"]),
                    "mean_ring_delta_e_increase": mean_or_none(v["ring_de_inc"]),
                    "mean_seam_grad_ratio": mean_or_none(v["seam_ratio"]),
                    "n_rois": len(v["skin_de"]),
                }
                for a, v in c_arm_app.items()
            },
        }

    summary["overall"] = {
        "n_images": sum(len(v) for v in cohort_samples.values()),
        "rois_planned": total_rois_planned,
        "rois_ok": total_rois_ok,
        "coverage_of_planned": round(total_rois_ok / total_rois_planned, 4) if total_rois_planned else None,
        "mean_seconds_per_hand_3arms": mean_or_none(all_secs),
        "mean_seconds_per_hand_1arm_est": round(float(np.mean(all_secs)) / 3.0, 3) if all_secs else None,
        "max_peak_vram_mb": round(max(all_vram), 1) if all_vram else None,
        "outside_mask_changed_pixels_total": outside_total,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = args.root.resolve()

    v3_cache = read_json(root / "data/v3.json")
    v3_records = v3_cache["records"]
    v3_sids = list(v3_records.keys())
    if len(v3_sids) != 14:
        raise ValueError(f"Expected 14 V3 records, got {len(v3_sids)}")

    # 1. Unified telemetry & appearance check for both Beach & V3
    telemetry = collect_telemetry_and_appearance(root, {"beach": list(BEACH_SAMPLES), "v3": v3_sids})
    (root / "output/telemetry_all.json").write_text(
        json.dumps(telemetry, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Telemetry overall:", json.dumps(telemetry["overall"], ensure_ascii=False), flush=True)

    # 2. SDPose evaluation on V3 (14 images x 4 arms)
    out_path = root / "output/evaluation_v3.json"
    if out_path.exists():
        raise FileExistsError(out_path)
    overlay_dir = root / "output/evaluation_v3_overlay"
    overlay_dir.mkdir(exist_ok=False)

    print(f"Loading SDPose-Wholebody + YOLO11x on {args.device} for V3...", flush=True)
    runtime = sdpose.load_scoring_runtime(device=args.device)
    report: dict[str, Any] = {
        "cohort": "v3",
        "pose_backend": "sdpose",
        "min_area": 5000.0,
        "device": args.device,
        "scoring_identity": sdpose.scoring_identity(),
        "tie_epsilon": EPS,
        "samples": {},
    }

    for sid in v3_sids:
        rec = v3_records[sid]
        res = read_json(root / "output" / sid / "result.json")
        scene = build_v3_target_scene(rec)
        w, h = rec["image_wh"]
        base_path = Path(res["baseline"])
        base_bgr = load_bgr_checked(base_path, res["baseline_sha256"])
        alpha_u8 = cv2.imread(str(root / "output" / sid / "alpha.png"), cv2.IMREAD_GRAYSCALE)

        rows = report["samples"][sid] = {}
        for method in METHODS_V3:
            if method == "baseline":
                path, digest, frame = base_path, res["baseline_sha256"], base_bgr
            else:
                item = res["outputs"][method]
                path, digest = Path(item["path"]), item["sha256"]
                frame = load_bgr_checked(path, digest)

            people, raw_cnt = sdpose.score_people(
                frame, runtime, sort_by="x_center", min_area=5000.0, return_stats=True
            )
            matched = old.match_people_to_target(scene, people, (w, h))
            hands = score_v3_hands(frame, scene, matched)
            for hid, hdata in hands.items():
                init_val = hdata["hands42"] if method == "baseline" else rows["baseline"]["hands"].get(hid, {}).get("hands42")
                hdata["delta_hands42"] = (
                    round(hdata["hands42"] - init_val, 6)
                    if (hdata["hands42"] is not None and init_val is not None)
                    else None
                )
            ov_path = overlay_dir / f"{sid}_{method}.png"
            save_overlay(ov_path, frame, scene, matched)
            delta_px = np.any(frame != base_bgr, axis=2)
            out_px = int((delta_px & (alpha_u8 == 0)).sum())
            row = rows[method] = {
                "path": str(path),
                "sha256": digest,
                "overlay": str(ov_path.relative_to(root)),
                "raw_persons_detected": int(raw_cnt),
                "fg_persons_detected": len(people),
                "changed_pixels": int(delta_px.sum()),
                "outside_mask_changed_pixels": out_px,
                "hands": hands,
            }
            row.update(summarize_v3([row], only_targets=False))
        print(f"V3 {sid} finished", flush=True)

    report["overall_all_hands"] = {
        m: summarize_v3([rows[m] for rows in report["samples"].values()], only_targets=False)
        for m in METHODS_V3
    }
    report["overall_target_defect_hands"] = {
        m: summarize_v3([rows[m] for rows in report["samples"].values()], only_targets=True)
        for m in METHODS_V3
    }
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("V3 ALL HANDS:", json.dumps(report["overall_all_hands"], indent=2))
    print("V3 TARGET DEFECT HANDS:", json.dumps(report["overall_target_defect_hands"], indent=2))


if __name__ == "__main__":
    main()
