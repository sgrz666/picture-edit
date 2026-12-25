#!/usr/bin/env python3
"""Compare SCRFD + glintr100 vs SCRFD + AdaFace-KPRPE on all 80 V3 frozen candidates.

Follows src/pose_control/qwen21_full/native_rl/rewards.py and src/evaluation/native_kprpe.py:
- Locks person slots (p1, p2) via V3 task_manifest_anon.json crop_xyxy with Hungarian IoU >= 0.10 matching.
- Computes 2x2 cosine similarity matrix [src_p1, src_p2] x [cand_p1, cand_p2], cross-swap, collapse, worst-person,
  and candidate missing-face failures.
- Respects missing source faces (Task_008 & Task_009 = 32 slots -> marked src_face_unavailable).
- Compares both backends on identical scorable pairs against V2 blind identity rankings (Tasks 001-005).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

V3_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
V2_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人RL奖励机制V2六组离线评分实验-20261222")
EXP_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人手脸畸形检测与身份保持离线对照-20261225")
MODELS_ROOT = Path("/data/shangguanrz/pic-edit-models/repo-models")
ADAFACE_MODEL = Path("/data/shangguanrz/models/face/cvlface_adaface_vit_base_kprpe_webface4m")
ADAFACE_RPE_SO = Path("/data/shangguanrz/pic-edit-experiments/姿态估计/face/build/rpe/rpe_index_cpp.cpython-312-x86_64-linux-gnu.so")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def box_iou(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    d = aa + ab - inter
    return float(inter / d) if d > 0.0 else 0.0


def assign_boxes(scores: np.ndarray, threshold: float = 0.10) -> list[int | None]:
    if scores.size == 0:
        return [None] * scores.shape[0]
    r_idx, c_idx = linear_sum_assignment(-scores)
    out: list[int | None] = [None] * scores.shape[0]
    for r, c in zip(r_idx, c_idx):
        if scores[r, c] >= threshold:
            out[int(r)] = int(c)
    return out


def l2_norm(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= 0.0:
        raise ValueError("Invalid face embedding norm")
    return v / n


def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def load_module(name: str, file_path: Path, package: bool = False):
    spec = importlib.util.spec_from_file_location(
        name, str(file_path), submodule_search_locations=[str(file_path.parent)] if package else None
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class DualFaceEncoders:
    def __init__(self) -> None:
        import torch
        from insightface import model_zoo
        from insightface.utils import face_align
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        self.torch = torch
        self.face_align = face_align

        t0 = time.perf_counter()
        self.det = model_zoo.get_model(
            str(MODELS_ROOT / "antelopev2" / "scrfd_10g_bnkps.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.det.prepare(ctx_id=-1, input_size=(640, 640))
        self.glint = model_zoo.get_model(
            str(MODELS_ROOT / "antelopev2" / "glintr100.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.glint.prepare(ctx_id=-1)
        self.glint_load_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        ext = load_module("rpe_index_cpp", ADAFACE_RPE_SO.resolve())
        if ext.version() != "1.2.0":
            raise RuntimeError(f"Unexpected RPE version: {ext.version()}")
        pkg = load_module("_native_cvlface_models", (ADAFACE_MODEL / "models/__init__.py").resolve(), package=True)
        cfg = OmegaConf.create(json.loads((ADAFACE_MODEL / "config.json").read_text(encoding="utf-8"))["conf"])
        with torch.random.fork_rng(devices=[]):
            self.ada_model = pkg.get_model(cfg)
        state = load_file(str(ADAFACE_MODEL / "model.safetensors"))
        if all(k.startswith("model.") for k in state):
            state = {k.removeprefix("model."): v for k, v in state.items()}
        self.ada_model.load_state_dict(state, strict=True)
        self.ada_model.eval().requires_grad_(False)
        self.ada_load_s = time.perf_counter() - t1

    def encode_matched_faces(self, img_path: Path, slot_boxes: list[list[int] | None]) -> dict[str, Any]:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"cv2.imread failed: {img_path}")
        t_det0 = time.perf_counter()
        detected, landmarks = self.det.detect(bgr)
        det_s = time.perf_counter() - t_det0

        n_det = int(len(detected)) if detected is not None else 0
        if n_det == 0:
            return {
                "n_detected": 0,
                "det_s": det_s,
                "glint_s": 0.0,
                "ada_s": 0.0,
                "glint_embs": [None] * len(slot_boxes),
                "ada_embs": [None] * len(slot_boxes),
                "matched_ious": [None] * len(slot_boxes),
                "matched_det_scores": [None] * len(slot_boxes),
            }

        scores = np.array(
            [[box_iou(b, face[:4]) if b is not None else 0.0 for face in detected] for b in slot_boxes],
            dtype=np.float64,
        )
        matched = assign_boxes(scores, threshold=0.10)

        glint_embs: list[np.ndarray | None] = []
        ada_embs: list[np.ndarray | None] = []
        matched_ious: list[float | None] = []
        matched_det_scores: list[float | None] = []
        glint_s = 0.0
        ada_s = 0.0

        for s_idx, d_idx in enumerate(matched):
            if d_idx is None:
                glint_embs.append(None)
                ada_embs.append(None)
                matched_ious.append(None)
                matched_det_scores.append(None)
                continue
            lmk = landmarks[d_idx]
            matched_ious.append(round(float(scores[s_idx, d_idx]), 4))
            matched_det_scores.append(round(float(detected[d_idx][4]), 4))

            tg0 = time.perf_counter()
            crop = self.face_align.norm_crop(bgr, landmark=lmk)
            gfeat = self.glint.get_feat(crop).reshape(-1).astype(np.float32)
            glint_embs.append(l2_norm(gfeat))
            glint_s += time.perf_counter() - tg0

            ta0 = time.perf_counter()
            mat = self.face_align.estimate_norm(lmk)
            aligned = cv2.warpAffine(bgr, mat, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pts = ((np.asarray(lmk) @ mat[:, :2].T + mat[:, 2]) / 112.0).astype(np.float32)
            rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
            inp = self.torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
            with self.torch.inference_mode():
                afeat = self.ada_model(inp, self.torch.from_numpy(pts)[None]).float().cpu().numpy().reshape(-1)
            ada_embs.append(l2_norm(afeat))
            ada_s += time.perf_counter() - ta0

        return {
            "n_detected": n_det,
            "det_s": det_s,
            "glint_s": glint_s,
            "ada_s": ada_s,
            "glint_embs": glint_embs,
            "ada_embs": ada_embs,
            "matched_ious": matched_ious,
            "matched_det_scores": matched_det_scores,
        }


def analyze_matrix(src_embs: list[np.ndarray | None], cand_embs: list[np.ndarray | None], src_avail: list[bool]) -> dict[str, Any]:
    s11 = cosine(src_embs[0], cand_embs[0]) if src_avail[0] else None
    s22 = cosine(src_embs[1], cand_embs[1]) if src_avail[1] else None
    s12 = cosine(src_embs[0], cand_embs[1]) if src_avail[0] else None
    s21 = cosine(src_embs[1], cand_embs[0]) if src_avail[1] else None
    src_self = cosine(src_embs[0], src_embs[1]) if (src_avail[0] and src_avail[1]) else None
    cand_self = cosine(cand_embs[0], cand_embs[1])

    diag = [x for x in (s11, s22) if x is not None]
    mean_diag = float(np.mean(diag)) if diag else None
    worst_person = float(min(diag)) if len(diag) == 2 else (diag[0] if diag else None)

    # Swap & collapse diagnostics following Native RL protocol (src_self < 0.70, margin >= 0.20)
    raw_swap_p1 = (s11 is not None and s21 is not None and s21 > s11)
    raw_swap_p2 = (s22 is not None and s12 is not None and s12 > s22)
    both_swapped_raw = bool(raw_swap_p1 and raw_swap_p2)
    distinct_sources = (src_self is not None and src_self < 0.70)
    strict_swap = bool(
        distinct_sources
        and s11 is not None
        and s22 is not None
        and s12 is not None
        and s21 is not None
        and ((s21 - s11 >= 0.20) or (s12 - s22 >= 0.20))
    )
    identity_collapse = bool(
        distinct_sources
        and cand_self is not None
        and cand_self >= 0.75
        and ((raw_swap_p1 and not raw_swap_p2) or (raw_swap_p2 and not raw_swap_p1))
    )

    return {
        "matrix_2x2": {
            "s1_c1": round(s11, 6) if s11 is not None else None,
            "s1_c2": round(s12, 6) if s12 is not None else None,
            "s2_c1": round(s21, 6) if s21 is not None else None,
            "s2_c2": round(s22, 6) if s22 is not None else None,
        },
        "src_self_cos": round(src_self, 6) if src_self is not None else None,
        "cand_self_cos": round(cand_self, 6) if cand_self is not None else None,
        "mean_diag_cos": round(mean_diag, 6) if mean_diag is not None else None,
        "worst_person_cos": round(worst_person, 6) if worst_person is not None else None,
        "p1_scorable": s11 is not None,
        "p2_scorable": s22 is not None,
        "p1_cand_missing": bool(src_avail[0] and cand_embs[0] is None),
        "p2_cand_missing": bool(src_avail[1] and cand_embs[1] is None),
        "raw_swap_any": bool(raw_swap_p1 or raw_swap_p2),
        "raw_swap_both": both_swapped_raw,
        "strict_swap_margin_020": strict_swap,
        "identity_collapse": identity_collapse,
    }


def locate_crop_in_image(full_path: Path, crop_path: Path) -> list[int] | None:
    full_bgr = cv2.imread(str(full_path))
    crop_bgr = cv2.imread(str(crop_path))
    if full_bgr is None or crop_bgr is None:
        return None
    ch, cw = crop_bgr.shape[:2]
    fh, fw = full_bgr.shape[:2]
    if ch > fh or cw > fw:
        return None
    res = cv2.matchTemplate(full_bgr, crop_bgr, cv2.TM_SQDIFF_NORMED)
    min_val, _, min_loc, _ = cv2.minMaxLoc(res)
    if min_val > 1e-4:
        return None
    x0, y0 = int(min_loc[0]), int(min_loc[1])
    return [x0, y0, x0 + cw, y0 + ch]


def evaluate_v2_blind_identity_agreement(per_cand: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare glintr100 vs AdaFace-KPRPE against V2 human blind identity rankings on Tasks 001-005."""
    v2_ref_path = V2_ROOT / "data/blind_visual_reference.json"
    amap_path = V3_ROOT / "private/task_anonymization_map.json"
    if not v2_ref_path.is_file() or not amap_path.is_file():
        return {"available": False, "reason": "v2_blind_ref_or_amap_missing"}

    v2_ref = json.loads(v2_ref_path.read_text(encoding="utf-8"))
    amap = json.loads(amap_path.read_text(encoding="utf-8"))

    # Match V2 candidate IDs to V3 candidate IDs by exact full_sha256!
    sha_to_v3 = {v["full_sha256"]: (v["task_id"], v["candidate_id"]) for v in per_cand.values()}

    pairs_tested = {
        "glintr100": {"agree": 0, "disagree": 0, "tie": 0, "missing": 0},
        "adaface_kprpe": {"agree": 0, "disagree": 0, "tie": 0, "missing": 0},
    }
    both_valid_pairs = {
        "total": 0,
        "glint_agree": 0,
        "ada_agree": 0,
        "both_agree": 0,
        "glint_only": 0,
        "ada_only": 0,
        "neither": 0,
    }
    by_task_detail: dict[str, Any] = {}

    for tid, tinfo in sorted(amap.get("by_anon_id", {}).items()):
        if tinfo.get("source_split") != "v2_core_5tasks":
            continue
        orig_tid = tinfo.get("orig_task_id")
        v2_t = v2_ref.get(orig_tid)
        if not v2_t:
            continue
        v2_src_dir = Path(tinfo["v2_source_dir"])
        v2_manifest_path = v2_src_dir / "task_manifest.json"
        v2_to_v3: dict[str, str] = {}
        if v2_manifest_path.is_file():
            v2m = json.loads(v2_manifest_path.read_text(encoding="utf-8"))
            for v2_cid, v2_c in v2m.get("candidates", {}).items():
                fp = v2_c.get("full_path") or v2_c.get("path")
                fsha = v2_c.get("full_sha256")
                if not fsha and fp and Path(fp).is_file():
                    fsha = sha256_file(Path(fp))
                if fsha and fsha in sha_to_v3 and sha_to_v3[fsha][0] == tid:
                    v2_to_v3[v2_cid] = sha_to_v3[fsha][1]
        if not v2_to_v3:
            # Fallback: scan C01..C08 pngs directly in v2_src_dir/candidates/
            for cdir in sorted((v2_src_dir / "candidates").glob("C*")):
                for cand_img in (cdir / "02_candidate_full.png", cdir / "full.png"):
                    if cand_img.is_file():
                        fsha = sha256_file(cand_img)
                        if fsha in sha_to_v3 and sha_to_v3[fsha][0] == tid:
                            v2_to_v3[cdir.name] = sha_to_v3[fsha][1]
                            break

        t_rec = {"orig_task_id": orig_tid, "mapped_cands": len(v2_to_v3), "total_pairs": 0, "valid_pairs": 0, "glint_agree": 0, "ada_agree": 0}
        faces_ref = v2_t.get("faces", {})
        for region_key, f_info in faces_ref.items():
            rank_groups = f_info.get("identity_rank_groups", [])
            if not rank_groups:
                continue
            slot = "s1_c1" if region_key.startswith("p1") else "s2_c2"
            # rank_groups[0] is BEST identity, rank_groups[-1] is WORST identity
            for r_best in range(len(rank_groups)):
                for r_worse in range(r_best + 1, len(rank_groups)):
                    for c_best in rank_groups[r_best]:
                        for c_worse in rank_groups[r_worse]:
                            t_rec["total_pairs"] += 1
                            v3_best = v2_to_v3.get(c_best, c_best)
                            v3_worse = v2_to_v3.get(c_worse, c_worse)
                            k_best = f"{tid}:{v3_best}"
                            k_worse = f"{tid}:{v3_worse}"
                            if k_best not in per_cand or k_worse not in per_cand:
                                continue
                            gb = per_cand[k_best]["glintr100"]["matrix_2x2"][slot]
                            gw = per_cand[k_worse]["glintr100"]["matrix_2x2"][slot]
                            ab = per_cand[k_best]["adaface_kprpe"]["matrix_2x2"][slot]
                            aw = per_cand[k_worse]["adaface_kprpe"]["matrix_2x2"][slot]

                            g_ok = None
                            if gb is None or gw is None:
                                pairs_tested["glintr100"]["missing"] += 1
                            elif gb == gw:
                                pairs_tested["glintr100"]["tie"] += 1
                            else:
                                g_ok = gb > gw
                                pairs_tested["glintr100"]["agree" if g_ok else "disagree"] += 1

                            a_ok = None
                            if ab is None or aw is None:
                                pairs_tested["adaface_kprpe"]["missing"] += 1
                            elif ab == aw:
                                pairs_tested["adaface_kprpe"]["tie"] += 1
                            else:
                                a_ok = ab > aw
                                pairs_tested["adaface_kprpe"]["agree" if a_ok else "disagree"] += 1

                            if g_ok is not None and a_ok is not None:
                                both_valid_pairs["total"] += 1
                                t_rec["valid_pairs"] += 1
                                if g_ok:
                                    both_valid_pairs["glint_agree"] += 1
                                    t_rec["glint_agree"] += 1
                                if a_ok:
                                    both_valid_pairs["ada_agree"] += 1
                                    t_rec["ada_agree"] += 1
                                if g_ok and a_ok:
                                    both_valid_pairs["both_agree"] += 1
                                elif g_ok:
                                    both_valid_pairs["glint_only"] += 1
                                elif a_ok:
                                    both_valid_pairs["ada_only"] += 1
                                else:
                                    both_valid_pairs["neither"] += 1
        by_task_detail[tid] = t_rec

    return {
        "available": True,
        "v2_ref_sha256": sha256_file(v2_ref_path),
        "pairs_tested": pairs_tested,
        "matched_scorable_pairs": both_valid_pairs,
        "glintr100_rate": round(both_valid_pairs["glint_agree"] / max(1, both_valid_pairs["total"]), 4),
        "adaface_kprpe_rate": round(both_valid_pairs["ada_agree"] / max(1, both_valid_pairs["total"]), 4),
        "by_task": by_task_detail,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=EXP_ROOT / "output/face_id_comparison")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    encoders = DualFaceEncoders()
    print(f"Loaded glintr100 in {encoders.glint_load_s:.2f}s, AdaFace-KPRPE in {encoders.ada_load_s:.2f}s", flush=True)

    index_data = json.loads((V3_ROOT / "dataset/index_anon.json").read_text(encoding="utf-8"))
    per_cand: dict[str, dict[str, Any]] = {}
    totals = {
        "glintr100": {"det_s": 0.0, "enc_s": 0.0, "scorable_slots": 0, "missing_cand_face": 0, "missing_src_face": 0, "strict_swap": 0, "raw_swap_any": 0, "collapse": 0, "diag_vals": [], "worst_vals": []},
        "adaface_kprpe": {"det_s": 0.0, "enc_s": 0.0, "scorable_slots": 0, "missing_cand_face": 0, "missing_src_face": 0, "strict_swap": 0, "raw_swap_any": 0, "collapse": 0, "diag_vals": [], "worst_vals": []},
    }

    for t_entry in index_data["tasks"]:
        tid = t_entry["anon_task_id"]
        t_manifest = json.loads(Path(t_entry["manifest_path"]).read_text(encoding="utf-8"))
        src_img_path = Path(t_manifest["references"]["source_path"])
        c1 = t_manifest["candidates"][t_manifest["read_order"][0]]
        src_avail = [
            bool(c1["rois"]["03_src_p1_face"].get("available")),
            bool(c1["rois"]["05_src_p2_face"].get("available")),
        ]
        src_boxes = []
        for idx_s, src_key in enumerate(("03_src_p1_face", "05_src_p2_face")):
            if not src_avail[idx_s]:
                src_boxes.append(None)
                continue
            box = c1["rois"][src_key].get("crop_xyxy")
            if box is None:
                box = locate_crop_in_image(src_img_path, Path(c1["rois"][src_key]["path"]))
            src_boxes.append(box)
        if any(src_avail):
            src_res = encoders.encode_matched_faces(src_img_path, src_boxes)
        else:
            src_res = {"n_detected": 0, "det_s": 0.0, "glint_s": 0.0, "ada_s": 0.0, "glint_embs": [None, None], "ada_embs": [None, None], "matched_ious": [None, None], "matched_det_scores": [None, None]}

        for cid in t_manifest["read_order"]:
            c = t_manifest["candidates"][cid]
            cand_boxes = [
                c["rois"]["04_cand_p1_face"]["crop_xyxy"],
                c["rois"]["06_cand_p2_face"]["crop_xyxy"],
            ]
            cand_res = encoders.encode_matched_faces(Path(c["full_path"]), cand_boxes)
            g_mat = analyze_matrix(src_res["glint_embs"], cand_res["glint_embs"], src_avail)
            a_mat = analyze_matrix(src_res["ada_embs"], cand_res["ada_embs"], src_avail)

            key = f"{tid}:{cid}"
            per_cand[key] = {
                "task_id": tid,
                "candidate_id": cid,
                "full_sha256": c["full_sha256"],
                "src_face_available": {"p1": src_avail[0], "p2": src_avail[1]},
                "scrfd_n_detected": cand_res["n_detected"],
                "scrfd_matched_ious": {"p1": cand_res["matched_ious"][0], "p2": cand_res["matched_ious"][1]},
                "scrfd_det_scores": {"p1": cand_res["matched_det_scores"][0], "p2": cand_res["matched_det_scores"][1]},
                "timing_s": {
                    "scrfd_det": round(cand_res["det_s"], 4),
                    "glintr100_enc": round(cand_res["glint_s"], 4),
                    "adaface_kprpe_enc": round(cand_res["ada_s"], 4),
                },
                "glintr100": g_mat,
                "adaface_kprpe": a_mat,
            }

            for bname, mat, enc_s in (("glintr100", g_mat, cand_res["glint_s"]), ("adaface_kprpe", a_mat, cand_res["ada_s"])):
                tb = totals[bname]
                tb["det_s"] += cand_res["det_s"]
                tb["enc_s"] += enc_s
                for p_i, s_key in enumerate(("p1", "p2")):
                    if not src_avail[p_i]:
                        tb["missing_src_face"] += 1
                    elif mat[f"{s_key}_scorable"]:
                        tb["scorable_slots"] += 1
                    else:
                        tb["missing_cand_face"] += 1
                if mat["matrix_2x2"]["s1_c1"] is not None:
                    tb["diag_vals"].append(mat["matrix_2x2"]["s1_c1"])
                if mat["matrix_2x2"]["s2_c2"] is not None:
                    tb["diag_vals"].append(mat["matrix_2x2"]["s2_c2"])
                if mat["worst_person_cos"] is not None:
                    tb["worst_vals"].append(mat["worst_person_cos"])
                if mat["strict_swap_margin_020"]:
                    tb["strict_swap"] += 1
                if mat["raw_swap_any"]:
                    tb["raw_swap_any"] += 1
                if mat["identity_collapse"]:
                    tb["collapse"] += 1
        print(f"  {tid} done (src_avail={src_avail})", flush=True)

    summary = {}
    for bname, tb in totals.items():
        summary[bname] = {
            "load_seconds": round(encoders.glint_load_s if bname == "glintr100" else encoders.ada_load_s, 3),
            "total_det_seconds": round(tb["det_s"], 3),
            "total_enc_seconds": round(tb["enc_s"], 3),
            "mean_ms_per_candidate": round(1000.0 * (tb["det_s"] + tb["enc_s"]) / 80.0, 2),
            "scorable_face_slots": tb["scorable_slots"],
            "missing_src_face_slots": tb["missing_src_face"],
            "missing_cand_face_slots": tb["missing_cand_face"],
            "coverage_on_available_src": round(tb["scorable_slots"] / max(1, tb["scorable_slots"] + tb["missing_cand_face"]), 4),
            "mean_diag_cosine": round(float(np.mean(tb["diag_vals"])), 4) if tb["diag_vals"] else None,
            "mean_worst_person_cosine": round(float(np.mean(tb["worst_vals"])), 4) if tb["worst_vals"] else None,
            "strict_swap_count": tb["strict_swap"],
            "raw_swap_any_count": tb["raw_swap_any"],
            "identity_collapse_count": tb["collapse"],
        }

    v2_cmp = evaluate_v2_blind_identity_agreement(per_cand)
    out = {
        "schema": "dual_v3_face_id_comparison_v1",
        "script_sha256": sha256_file(Path(__file__)),
        "assets": {
            "scrfd_sha256": sha256_file(MODELS_ROOT / "antelopev2/scrfd_10g_bnkps.onnx"),
            "glintr100_sha256": sha256_file(MODELS_ROOT / "antelopev2/glintr100.onnx"),
            "adaface_kprpe_sha256": sha256_file(ADAFACE_MODEL / "model.safetensors"),
            "adaface_rpe_so_sha256": sha256_file(ADAFACE_RPE_SO),
        },
        "summary": summary,
        "v2_blind_identity_agreement": v2_cmp,
        "per_candidate": per_cand,
    }
    out_path = args.out_dir / "face_id_comparison_80.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "v2_blind_identity_agreement": v2_cmp}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
