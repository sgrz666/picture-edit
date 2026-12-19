"""Stage 2 (qwen21 env, GPU): Run all 6 arms x 2 scenes (12 renders) and score with SDPose + GlintR100 + w600k_r50."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from insightface import model_zoo
from insightface.utils.face_align import norm_crop

from mayradai_sweep import adapters, inject
from split_global import (
    ImageRewardBank,
    SDPoseWorker,
    SHA,
    attach,
    check,
    evaluator_assets,
    file_sha,
    generate_native,
    setup,
    targets,
    write_json,
)
from src.pose_control.native_faceid.contracts import FaceIDCondition, SourceFaceFeatures
from src.pose_control.qwen21_full.native_rl.rewards import _assign, _iou
from src.pose_control.qwen21_full.native_v5 import conditioning as v5_cond
from src.pose_control.qwen21_full.native_v6 import pose_layout as v6_layout
from src.pose_control.residual_ablation import ResidualScales, residual_ablation

LORA_WEIGHTS_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/"
    "native-v911-xiaohongshu-dual-sft-rl-20261208-v1/probe-20261219T0800Z/mayradai-20261219T1346Z/weights"
)
W600K_ONNX = Path("/data/shangguanrz/models/insightface/models/buffalo_l/w600k_r50.onnx")
W600K_SHA = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
DETECTOR_ONNX = Path("/data/shangguanrz/pic-edit-models/repo-models/antelopev2/scrfd_10g_bnkps.onnx")

ARMS = [
    ("1_基线_纯Qwen无超分", "2ref", (0.0, 0.0), False, "none"),
    ("2_基线加AB面部超分给Qwen", "4ref_sr", (0.0, 0.0), False, "none"),
    ("3_基线加双面部LoRA", "2ref", (1.0, 0.6), False, "none"),
    ("4_基线加原生FaceID_无超分", "2ref", (0.0, 0.0), True, "orig"),
    ("5_基线加原生FaceID_AB超分给Qwen与Adapter", "4ref_sr", (0.0, 0.0), True, "sr"),
    ("6_基线加原生FaceID_AB超分仅给Adapter", "2ref", (0.0, 0.0), True, "sr"),
]


def register_dual_4ref_faces() -> None:
    roles = ("source", "combined_pose", "source_face", "source_face")
    v5_cond.ROLES["dual_4ref_faces"] = roles
    if roles not in v6_layout.REFERENCE_ROLE_LAYOUTS:
        v6_layout.REFERENCE_ROLE_LAYOUTS = (*v6_layout.REFERENCE_ROLE_LAYOUTS, roles)


class AllBranchTrace:
    def __init__(self):
        self.values = defaultdict(list)

    def record(self, branch, layer, raw, actual, hidden, positions):
        if raw is None or not raw.numel():
            return
        self.values[branch].append(torch.stack([v.float().square().mean() for v in (raw, actual, hidden)]))

    def finish(self, scales: ResidualScales) -> dict:
        out = {}
        for name, seq in self.values.items():
            raw, applied, hidden = torch.stack(seq).mean(0).sqrt().tolist()
            factor = scales.for_branch(name)
            check(abs(applied - raw * factor) < 1e-5 * max(1.0, raw), f"scale mismatch {name}")
            out[name] = {
                "raw": raw,
                "actual": applied,
                "ratio": applied / max(hidden, 1e-12),
                "calls": len(seq),
            }
        return out


def build_dual_sr_faceid(orig_fid: FaceIDCondition, sr_pt: Path, pair_id: str) -> tuple[FaceIDCondition, list[float]]:
    sr_data = torch.load(sr_pt, map_location="cpu", weights_only=True)
    people = sr_data["people"]
    routing = orig_fid.routing
    of = orig_fid.features
    g_t = torch.zeros_like(of.global_id)
    l_t = torch.zeros_like(of.local_features)
    v_t = torch.zeros_like(of.valid)
    q_t = torch.zeros_like(of.quality)
    cos_vs_cached = []
    shas = []
    for p in range(2):
        g_sr = people[p]["global_id"].float()
        g_orig = of.global_id[0, p].float()
        cos_val = float(
            torch.dot(g_sr / g_sr.norm().clamp_min(1e-8), g_orig / g_orig.norm().clamp_min(1e-8)).item()
        )
        cos_vs_cached.append(cos_val)
        check(cos_val > 0.65, f"SR vs cached FaceID mismatch on person {p}: {cos_val}")
        g_t[0, p] = g_sr
        l_t[0, p] = people[p]["local_features"].float()
        v_t[0, p] = bool(people[p]["valid"])
        q_t[0, p] = float(people[p]["quality"])
        shas.append(str(people[p]["rgb_sha256"]))
    p_count = routing.person_weights.shape[1]
    shas_tuple = tuple(shas) + (None,) * max(0, p_count - len(shas))
    feats = SourceFaceFeatures(
        global_id=g_t,
        local_features=l_t,
        valid=v_t,
        quality=q_t,
        person_ids=routing.person_ids,
        source_sha256s=(shas_tuple,),
        metadata=({"pair_id": pair_id, "cache_schema": "native_faceid_feature_cache_v2", "sr": True},),
    ).validate()
    return FaceIDCondition(features=feats, routing=routing).validate(), cos_vs_cached


class W600kScorer:
    def __init__(self):
        check(file_sha(W600K_ONNX) == W600K_SHA, "w600k sha")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.det = model_zoo.get_model(str(DETECTOR_ONNX), providers=["CPUExecutionProvider"], sess_options=opts)
        self.det.prepare(ctx_id=-1, input_size=(640, 640))
        self.sess = ort.InferenceSession(str(W600K_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])

    def embed(self, img_path: Path, ref_boxes: list[list[float]]):
        pixels = cv2.imread(str(img_path))
        boxes, landmarks = self.det.detect(pixels)
        if len(boxes) == 0:
            return [(None, None, None, None) for _ in ref_boxes]
        scores = np.array([[_iou(np.array(b[:4]), p[:4]) for p in boxes] for b in ref_boxes])
        res = []
        for j in _assign(scores, 0.1):
            if j is None:
                res.append((None, None, None, None))
                continue
            face = norm_crop(pixels, landmark=landmarks[j])
            x = ((face[:, :, ::-1].astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
            vec = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32)
            lap = (
                gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
            )
            res.append((vec / np.linalg.norm(vec), float(lap.var()), boxes[j].tolist(), landmarks[j]))
        return res

    def score_image(self, img_path: Path, src_refs, tgt_truth, tgt_boxes):
        found = self.embed(img_path, tgt_boxes)
        rows = []
        for i, (v, sharp, box, lm) in enumerate(found):
            rows.append({
                "score": float(src_refs[i][0] @ v) if v is not None else None,
                "cross": float(src_refs[1 - i][0] @ v) if v is not None else None,
                "sharpness": sharp,
                "box": box,
                "nme": float(
                    np.linalg.norm(lm - tgt_truth[i][3], axis=1).mean()
                    / max(1.0, np.hypot(tgt_boxes[i][2] - tgt_boxes[i][0], tgt_boxes[i][3] - tgt_boxes[i][1]))
                )
                if lm is not None and tgt_truth[i][3] is not None
                else None,
            })
        return rows


@torch.no_grad()
def main(exp_dir: Path) -> None:
    register_dual_4ref_faces()
    data_dir = exp_dir / "data"
    out_dir = exp_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_meta = json.loads((data_dir / "scenes.json").read_text(encoding="utf-8"))
    cond_meta = json.loads((data_dir / "cond_summary.json").read_text(encoding="utf-8"))
    fid_meta = json.loads((data_dir / "sr_faceid_summary.json").read_text(encoding="utf-8"))

    # Setup U100 + Qwen2.1
    run_tmp = exp_dir / "data" / "_u100_setup"
    run_tmp.mkdir(exist_ok=True)
    policy, data, args, route, run = setup(run_tmp)
    transformer = policy.pipe.transformer
    versions = [p._version for p in transformer.parameters()]
    banks = adapters(transformer, LORA_WEIGHTS_DIR)
    print("Loaded Mayradai LoRA modules:", len(banks[0]), len(banks[1]), flush=True)
    policy.pipe.vae.to(policy.device)

    w600k = W600kScorer()
    assets = {str(p): file_sha(p) for p in evaluator_assets(args.models)}

    lock_info = {
        "parent_u100_sha256": SHA,
        "policy": policy.identity,
        "pose_backend": "sdpose",
        "slots": "geometry134",
        "threshold": 0.30,
        "evaluators": assets,
        "w600k_sha256": W600K_SHA,
        "seed": 42,
        "steps": 40,
        "sampler": "ODE",
        "arms": [a[0] for a in ARMS],
    }

    with SDPoseWorker(args.pose_python, device="cuda:0") as pose:
        lock_info["pose"] = pose.identity
        bank = ImageRewardBank(args.models, pose=pose)
        write_json(out_dir / "lock.json", lock_info)

        all_records = []
        for scene_name, info in scenes_meta["scenes"].items():
            sc_out = out_dir / scene_name
            sc_out.mkdir(parents=True, exist_ok=True)
            key = ("validation", int(info["val_index"]))
            attach(data, policy.config, key, sc_out)
            bound, meta = targets(data, bank, key, run)
            c_orig = policy.prepare_condition(*key, route)

            # Build SR FaceID condition aligned to U100's original routing
            sr_fid_cond, sr_cos_cached = build_dual_sr_faceid(
                c_orig.faceid_condition, Path(fid_meta[scene_name]["pt_path"]), info["pair_id"]
            )
            print(f"{scene_name}: SR FaceID cos vs U100 cached = {[round(x,4) for x in sr_cos_cached]}", flush=True)

            pair_2ref = torch.load(cond_meta[scene_name]["cond_2ref"], map_location="cpu", weights_only=True)
            pair_4ref = torch.load(cond_meta[scene_name]["cond_4ref_sr"], map_location="cpu", weights_only=True)

            # Prepare w600k reference embeddings on locked 576x768 canvases
            src_boxes = [f["box"] for f in info["canvas_source_faces_lr"]]
            tgt_boxes = [f["box"] for f in info["canvas_target_faces_lr"]]
            src_refs = w600k.embed(Path(info["src_canvas_path"]), src_boxes)
            tgt_truth = w600k.embed(Path(info["tgt_canvas_path"]), tgt_boxes)
            check(all(r[0] is not None for r in src_refs), f"w600k source detection failed {scene_name}")
            tgt_w600k = w600k.score_image(Path(info["tgt_canvas_path"]), src_refs, tgt_truth, tgt_boxes)
            write_json(
                sc_out / "scene_refs.json",
                {
                    "scene_name": scene_name,
                    "pair_id": info["pair_id"],
                    "sr_cos_vs_u100_cached": sr_cos_cached,
                    "target_w600k_rows": tgt_w600k,
                    "meta": meta,
                },
            )

            seen_noise = set()
            seen_sha = set()
            for arm_name, qwen_mode, lora_scales, faceid_on, fid_source in ARMS:
                t0 = time.perf_counter()
                pair = pair_2ref if qwen_mode == "2ref" else pair_4ref
                report = {}
                scales = ResidualScales(
                    global_scale=0.0,
                    body_scale=0.0,
                    poselink_scale=0.0,
                    hand_scale=0.0,
                    face_scale=1.0 if faceid_on else 0.0,
                )
                trace = AllBranchTrace()

                if faceid_on:
                    c_use = c_orig if fid_source == "orig" else replace(c_orig, faceid_condition=sr_fid_cond)
                    with inject(transformer, banks, lora_scales) as (calls, energy), residual_ablation(scales, trace.record):
                        im = generate_native(
                            policy.pipe,
                            policy.runtime,
                            c_use.batch,
                            pair,
                            options=c_use.options,
                            base_options=c_use.base_options,
                            poselink_strength=0.0,
                            seed=42,
                            steps=40,
                            enabled=True,
                            sampling_report=report,
                            bind_control=policy._binder(c_use),
                        )
                    branch_stats = trace.finish(scales)
                    # Verify ONLY face wrote, all other branches strictly 0
                    for bname, st in branch_stats.items():
                        if bname == "face":
                            check(st["actual"] > 0 and abs(st["actual"] - st["raw"]) < 1e-5 * max(1.0, st["raw"]), "face inactive")
                        else:
                            check(st["actual"] == 0.0, f"non-face branch {bname} leaked: {st['actual']}")
                else:
                    with inject(transformer, banks, lora_scales) as (calls, energy):
                        im = generate_native(
                            policy.pipe,
                            policy.runtime,
                            c_orig.batch,
                            pair,
                            options=c_orig.options,
                            base_options=c_orig.base_options,
                            poselink_strength=0.0,
                            seed=42,
                            steps=40,
                            enabled=False,
                            sampling_report=report,
                            bind_control=None,
                        )
                    branch_stats = {}

                delta = {k: v.item() for k, v in energy.items()}
                if any(lora_scales):
                    check(len(calls) == 176 and min(calls.values()) >= 40, "inactive LoRA")
                    check(all(0 < v < float("inf") for v in delta.values()), "invalid LoRA delta")
                else:
                    check(not calls, "unexpected LoRA calls")
                check(versions == [p._version for p in transformer.parameters()], "weight mutation")
                check(len(report["timesteps"]) == 40, "steps")
                seen_noise.add(report["initial_noise_sha256"])

                png_path = sc_out / f"{arm_name}.png"
                im.save(png_path)
                digest = file_sha(png_path)
                check(digest not in seen_sha, f"duplicate render {scene_name}/{arm_name}")
                seen_sha.add(digest)

                rewards, detail = bank.score(*bound[key], im)
                w600k_rows = w600k.score_image(png_path, src_refs, tgt_truth, tgt_boxes)
                dt = time.perf_counter() - t0

                rec = {
                    "scene": scene_name,
                    "pair_id": info["pair_id"],
                    "arm": arm_name,
                    "qwen_mode": qwen_mode,
                    "lora_scales": list(lora_scales),
                    "faceid_on": faceid_on,
                    "faceid_source": fid_source,
                    "seed": 42,
                    "steps": 40,
                    "noise": report["initial_noise_sha256"],
                    "sha256": digest,
                    "seconds": round(dt, 1),
                    "rewards": rewards,
                    "detail": detail,
                    "w600k_rows": w600k_rows,
                    "branch_stats": branch_stats,
                    "lora_modules": len(calls),
                }
                write_json(sc_out / f"{arm_name}.json", rec)
                all_records.append(rec)
                g_vals = [round(x, 3) if x is not None else None for x in detail["id_cosine"]]
                w_vals = [round(r["score"], 3) if r["score"] is not None else None for r in w600k_rows]
                print(
                    f"[{scene_name}] {arm_name} ({dt:.1f}s) | G={g_vals} W={w_vals} "
                    f"Pose={rewards['pose']:.4f} Hands={rewards.get('hands',0):.3f} "
                    f"BG_L1={detail.get('source_background_l1',0):.4f} Det={detail.get('detections')}",
                    flush=True,
                )

            check(len(seen_noise) == 1, f"noise mismatch within {scene_name}: {seen_noise}")
            policy._condition_cache.clear()

        write_json(out_dir / "all_results.json", all_records)
        print("ALL 12 RENDERS AND SCORES COMPLETE.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
