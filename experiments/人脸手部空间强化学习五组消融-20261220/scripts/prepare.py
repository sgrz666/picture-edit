"""Audit native-size pairs without new detections. Materialization rechecks SDPose on both canvases."""
from collections import Counter
from html import escape
from pathlib import Path
import argparse
import hashlib
import json
import math
import random
import re
import shutil

DATA = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)")
KP = Path("/data/shangguanrz/datasets/xiaohongshu(two)/frames/geometry/skeleton/sdpose_2d_kp")
HISTORY = Path("/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z")
VALIDATION = {"both": 4, "interaction": 4, "hand": 6, "face": 6}
TEST = {"both": 4, "interaction": 4, "hand": 6, "face": 6}
TRAIN = {"near": 70, "full": 30}
TRAIN_NEAR_PURPOSES = {"interaction": 15, "hand": 20, "face": 20, "both": 15}
EXCLUDED_TEST_PAIRS = frozenset({"author3_video_rl_vpair_1345_6a4b906b"})
YOLO_SEG_PATH = Path("/data/shangguanrz/models/home-models/ultralytics/yolo11x-seg.pt")
YOLO_SEG_SHA256 = "4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c"

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_THINK_RE = re.compile(r"\b(?:wait|let me|re-examine|double check)\b|\(\d+\s+words?\)", re.I)
_GENDER_AGE_RE = re.compile(
    r"\b(?:man|woman|men|women|male|female|boy|girl|boys|girls|lady|gentleman|"
    r"teen|teenager|elderly|younger|older|child|kid|husband|wife|boyfriend|girlfriend)\b",
    re.I,
)
_BOILERPLATE_RE = re.compile(
    r"(?:^|\.\s+)(?:Keep|Leave|Preserve)\s+(?:all|every)\s+(?:other|non-hand|remaining)\b|"
    r"(?:^|\.\s+)Do\s+not\s+(?:alter|change|modify|describe|mention|include)\b",
    re.I,
)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha256(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_q4km_text_gates(desc: str) -> list[str]:
    """Check the official Q4_K_M v2.1 six-item text gates (aligned with xhs_full_v2.validate_description)."""
    errors = []
    text = (desc or "").strip()
    if not text:
        return ["empty_description"]
    if "\n" in text or "\r" in text:
        errors.append("not_single_paragraph")
    if _CJK_RE.search(text):
        errors.append("non_english_chars")
    if _THINK_RE.search(text):
        errors.append("thinking_or_wordcount_leak")
    if _GENDER_AGE_RE.search(text):
        errors.append("gender_or_age_term")
    if _BOILERPLATE_RE.search(text):
        errors.append("trailing_boilerplate")
    words = text.split()
    if not 50 <= len(words) <= 240:
        errors.append(f"word_count_out_of_range:{len(words)}")
    if not text.endswith((".", "!", "?")):
        errors.append("unterminated_sentence")
    if text.count('"') % 2 != 0:
        errors.append("unclosed_quotes")
    lower = text.lower().split()
    if len(lower) >= 24:
        counts = Counter()
        for i in range(len(lower) - 7):
            gram = tuple(lower[i:i + 8])
            counts[gram] += 1
            if counts[gram] >= 3:
                errors.append("8gram_repeat")
                break
    return errors


def shot(palm, face, full):
    if palm >= 60 or face >= 96:
        return "near"
    return "full" if full else None


def extract_identifiers(row):
    """Extract note, video, frame and RGB asset identifiers for strict cross-split deduplication."""
    pair = row.get("pair") or {}
    notes = set(row.get("notes") or ([row["note"]] if row.get("note") else []))
    frames = set()
    videos = set()
    for role in ("source", "target"):
        fid = pair.get(f"{role}_frame_id")
        if fid:
            frames.add(str(fid))
        vid = pair.get(f"{role}_video_id") or pair.get("video_id")
        if vid:
            videos.add(str(vid))
        rgb = pair.get(f"{role}_rgb_path")
        if rgb:
            p = Path(rgb)
            notes.add(p.parent.name)
            frames.add(f"{p.parent.name}/{p.name}")
    shas = set(row.get("sha") or ())
    return {"notes": notes, "videos": videos, "frames": frames, "shas": shas}


def split(pool, validation, train, excluded):
    result = {"validation": [], "train": []}
    seen = set()
    reserved = set(excluded)
    missing = {}
    for role, quotas in (("validation", validation), ("train", train)):
        for key, limit in quotas.items():
            count = 0
            for r in pool:
                notes = set(r.get("notes", [r["note"]]))
                if count >= limit:
                    break
                if notes & reserved or seen.intersection(r["sha"]) or len(set(r["sha"])) != 2:
                    continue
                if role == "validation":
                    if key not in r.get("eligible", [r["category"]]):
                        continue
                    reserved.update(notes)
                elif r["shot"] != key:
                    continue
                result[role].append(dict(r, stratum=key))
                seen.update(r["sha"])
                count += 1
            if count < limit:
                missing[key] = limit - count
    return dict(result, ready=not missing, missing=missing)


def assign_near_purposes(train_rows, targets=None):
    """Assign each near training pair one primary purpose label without duplicating samples."""
    targets = dict(targets or TRAIN_NEAR_PURPOSES)
    near_indices = [i for i, r in enumerate(train_rows) if r["shot"] == "near"]
    counts = Counter()
    assigned = {}
    # Order from most selective eligibility to broadest so scarce buckets fill first.
    order = ("interaction", "hand", "face", "both")
    for purpose in order:
        quota = targets.get(purpose, 0)
        for idx in near_indices:
            if counts[purpose] >= quota:
                break
            if idx in assigned:
                continue
            elig = train_rows[idx].get("all_eligible") or train_rows[idx].get("eligible") or [train_rows[idx]["category"]]
            if purpose in elig:
                assigned[idx] = purpose
                counts[purpose] += 1
    # Assign any remaining near samples to their best available category.
    for idx in near_indices:
        if idx not in assigned:
            elig = train_rows[idx].get("all_eligible") or train_rows[idx].get("eligible") or [train_rows[idx]["category"]]
            pick = elig[0] if elig else "both"
            assigned[idx] = pick
            counts[pick] += 1
    for idx, purpose in assigned.items():
        train_rows[idx]["near_purpose"] = purpose
    for row in train_rows:
        if row["shot"] != "near":
            row["near_purpose"] = "full"
    gaps = {k: max(0, v - counts[k]) for k, v in targets.items() if counts[k] < v}
    return {"counts": dict(counts), "targets": targets, "gaps": gaps}


def build_splits_with_test(
    verified,
    *,
    locked_validation=(),
    locked_train=(),
    validation_quota=VALIDATION,
    test_quota=TEST,
    train_quota=TRAIN,
    blocked_notes=(),
    blocked_assets=(),
    prior_train_notes=(),
    prior_train_assets=(),
    excluded_test_ids=EXCLUDED_TEST_PAIRS,
):
    """Freeze validation first, then lock disjoint independent test, then top up train."""
    by_id = {r["id"]: r for r in verified}
    blocked_n = set(blocked_notes)
    blocked_a = set(blocked_assets)
    prior_n = set(prior_train_notes)
    prior_a = set(prior_train_assets)
    excl_test = set(excluded_test_ids)

    used_ids = set()
    used_notes_val_test = set(blocked_n)
    used_assets = set(blocked_a)
    used_frames = set()
    used_videos_val_test = set()

    validation_out = []
    val_counts = Counter()
    # 1. Preserve locked validation first.
    for row in locked_validation:
        rec = by_id.get(row["id"])
        if rec is None:
            continue
        ids_info = extract_identifiers(rec)
        if len(ids_info["shas"]) != 2:
            continue
        stratum = row.get("stratum") or rec["category"]
        if val_counts[stratum] >= validation_quota.get(stratum, 0):
            continue
        if (ids_info["notes"] & used_notes_val_test or ids_info["shas"] & used_assets
                or ids_info["frames"] & used_frames):
            continue
        validation_out.append(dict(rec, stratum=stratum, split="validation"))
        val_counts[stratum] += 1
        used_ids.add(rec["id"])
        used_notes_val_test.update(ids_info["notes"])
        used_assets.update(ids_info["shas"])
        used_frames.update(ids_info["frames"])
        used_videos_val_test.update(ids_info["videos"])

    # Fill any remaining validation slots if locked_validation was empty/partial.
    val_missing = {}
    for key, limit in validation_quota.items():
        for rec in verified:
            if val_counts[key] >= limit:
                break
            if rec["id"] in used_ids:
                continue
            if key not in rec.get("eligible", ()):
                continue
            ids_info = extract_identifiers(rec)
            if (len(ids_info["shas"]) != 2 or ids_info["notes"] & (used_notes_val_test | prior_n)
                    or ids_info["shas"] & (used_assets | prior_a) or ids_info["frames"] & used_frames):
                continue
            validation_out.append(dict(rec, stratum=key, split="validation"))
            val_counts[key] += 1
            used_ids.add(rec["id"])
            used_notes_val_test.update(ids_info["notes"])
            used_assets.update(ids_info["shas"])
            used_frames.update(ids_info["frames"])
            used_videos_val_test.update(ids_info["videos"])
        if val_counts[key] < limit:
            val_missing[f"val_{key}"] = limit - val_counts[key]

    # Reserve locked train notes/assets ONLY against test? No: task spec §2.2 item 2 says
    # "先锁 test 再补 train" — lock test BEFORE topping up train, while keeping test disjoint
    # from locked validation, locked_train (already selected 85 pairs), prior_train, and Pair 1345!
    locked_train_notes = set()
    locked_train_assets = set()
    locked_train_ids = set()
    for row in locked_train:
        rec = by_id.get(row["id"])
        if rec is None or rec["id"] in used_ids:
            continue
        ids_info = extract_identifiers(rec)
        if ids_info["notes"] & used_notes_val_test or ids_info["shas"] & used_assets:
            continue
        locked_train_ids.add(rec["id"])
        locked_train_notes.update(ids_info["notes"])
        locked_train_assets.update(ids_info["shas"])

    # 2. Lock independent test (disjoint from val, locked_train, prior_train, historical holdout, Pair 1345).
    test_out = []
    test_counts = Counter()
    test_missing = {}
    test_forbidden_notes = used_notes_val_test | prior_n | locked_train_notes
    test_forbidden_assets = used_assets | prior_a | locked_train_assets
    for key, limit in test_quota.items():
        for rec in verified:
            if test_counts[key] >= limit:
                break
            if rec["id"] in used_ids or rec["id"] in locked_train_ids or rec["id"] in excl_test:
                continue
            if key not in rec.get("eligible", ()):
                continue
            ids_info = extract_identifiers(rec)
            if (len(ids_info["shas"]) != 2 or ids_info["notes"] & test_forbidden_notes
                    or ids_info["shas"] & test_forbidden_assets or ids_info["frames"] & used_frames
                    or (ids_info["videos"] and ids_info["videos"] & used_videos_val_test)):
                continue
            test_out.append(dict(rec, stratum=key, split="test"))
            test_counts[key] += 1
            used_ids.add(rec["id"])
            used_notes_val_test.update(ids_info["notes"])
            test_forbidden_notes.update(ids_info["notes"])
            used_assets.update(ids_info["shas"])
            test_forbidden_assets.update(ids_info["shas"])
            used_frames.update(ids_info["frames"])
            used_videos_val_test.update(ids_info["videos"])
        if test_counts[key] < limit:
            test_missing[f"test_{key}"] = limit - test_counts[key]

    # 3. Preserve locked train pairs first (especially full-body), then top up train to 70 near / 30 full.
    train_out = []
    train_counts = Counter()
    train_missing = {}
    for row in locked_train:
        rec = by_id.get(row["id"])
        if rec is None or rec["id"] in used_ids:
            continue
        shot_key = rec["shot"]
        if train_counts[shot_key] >= train_quota.get(shot_key, 0):
            continue
        ids_info = extract_identifiers(rec)
        if (len(ids_info["shas"]) != 2 or ids_info["notes"] & used_notes_val_test
                or ids_info["shas"] & used_assets or ids_info["frames"] & used_frames):
            continue
        train_out.append(dict(rec, stratum=shot_key, split="train"))
        train_counts[shot_key] += 1
        used_ids.add(rec["id"])
        used_assets.update(ids_info["shas"])
        used_frames.update(ids_info["frames"])

    for key, limit in train_quota.items():
        for rec in verified:
            if train_counts[key] >= limit:
                break
            if rec["id"] in used_ids or rec["shot"] != key:
                continue
            ids_info = extract_identifiers(rec)
            if (len(ids_info["shas"]) != 2 or ids_info["notes"] & used_notes_val_test
                    or ids_info["shas"] & used_assets or ids_info["frames"] & used_frames):
                continue
            train_out.append(dict(rec, stratum=key, split="train"))
            train_counts[key] += 1
            used_ids.add(rec["id"])
            used_assets.update(ids_info["shas"])
            used_frames.update(ids_info["frames"])
        if train_counts[key] < limit:
            train_missing[key] = limit - train_counts[key]

    near_purposes = assign_near_purposes(train_out)
    missing = {**val_missing, **test_missing, **train_missing}
    return {
        "validation": validation_out,
        "test": test_out,
        "train": train_out,
        "ready": not missing,
        "missing": missing,
        "near_purpose_summary": near_purposes,
    }


def continuous(hand, palm):
    # A fingertip from another actor can inflate the palm estimate.
    import numpy as np
    points, valid = hand.points, hand.valid
    links = [(0, j) for j in (1, 5, 9, 13, 17)]
    links += [(i, i + 1) for i in range(1, 21) if i % 4]
    return all(float(np.linalg.norm(points[i] - points[j])) < (1.65 if i == 0 else .95) * palm
               for i, j in links if valid[i] and valid[j])


def classify(people, hw, region):
    import numpy as np
    from src.pose_control.qwen21_semantic_rl.study_pose import _read_people, _bind_hands, _hand_anatomy, build_anchors
    poses = _read_people(people, hw)
    if len(poses) != 2:
        return None
    palms = []
    hand_details = {}
    anomalies = []
    for pi, person in enumerate(poses, 1):
        for side, hand in _bind_hands(person, region).items():
            val, info = _hand_anatomy(hand)
            cont = bool(val is not None and continuous(hand, info["palm_px"]))
            entry = {
                "measurable": val is not None,
                "continuous": cont,
                "palm_px": round(float(info["palm_px"]), 2) if info and info.get("palm_px") is not None else None,
                "score": round(float(val), 4) if val is not None else None,
            }
            hand_details[f"p{pi}:{side}"] = entry
            if cont:
                palms.append(info["palm_px"])
                if info["palm_px"] >= 200.0:
                    anomalies.append(f"extreme_palm:{f'p{pi}:{side}'}:{info['palm_px']:.1f}px")
            elif val is not None:
                anomalies.append(f"discontinuous_hand:p{pi}:{side}:{info['palm_px']:.1f}px")
    anchors = build_anchors(people, hw=hw, cfg=region)
    face_boxes = {
        a.region_id: round(min((a.bbox[2] - a.bbox[0]) * hw[1], (a.bbox[3] - a.bbox[1]) * hw[0]) / 1000.0, 2)
        for a in anchors if a.body_part == "face" and a.bbox
    }
    faces = list(face_boxes.values())
    palm, face = max(palms, default=0), max(faces, default=0)
    # Full-body check: knees [9, 12] and ankles [10, 13] visibility + torso framing.
    ankles_ok = all(p.wholebody_valid[[10, 13]].all() for p in poses)
    knees_ok = all(p.wholebody_valid[[9, 12]].all() for p in poses)
    full = bool(ankles_ok and knees_ok)
    kind = shot(palm, face, full)
    if not kind:
        return None
    options = []
    if palm >= 60 and face >= 96:
        options.append("both")
    has_interaction = any(a.body_part == "interaction" for a in anchors)
    if palm >= 60 and has_interaction:
        options.append("interaction")
    if palm >= 60:
        options.append("hand")
    if face >= 96:
        options.append("face")
    # Compute minimum cross-person hand distance in normalized canvas diagonal for interaction audit.
    min_hand_dist = None
    p1_hands = [h.points[h.valid] for h in _bind_hands(poses[0], region).values() if h.valid.any()]
    p2_hands = [h.points[h.valid] for h in _bind_hands(poses[1], region).values() if h.valid.any()]
    if p1_hands and p2_hands:
        diag = math.hypot(hw[0], hw[1])
        dists = []
        for a_pts in p1_hands:
            for b_pts in p2_hands:
                d = float(np.linalg.norm(a_pts[:, None, :] - b_pts[None, :, :], axis=-1).min())
                dists.append(d / max(diag, 1.0))
        if dists:
            min_hand_dist = round(min(dists), 4)
    return dict(
        shot=kind,
        category=options[0] if options else "full",
        eligible=options,
        all_eligible=list(options),
        palm_px=round(float(palm), 2),
        face_box_px=round(float(face), 2),
        measurable_hands=len(palms),
        hand_details=hand_details,
        face_boxes_px=face_boxes,
        knees_and_ankles_visible=full,
        has_interaction_anchor=has_interaction,
        min_cross_hand_dist_norm=min_hand_dist,
        anomalies=anomalies,
    )


def verify_condition_dir(folder: Path, *, expected_manifest_sha: str | None = None):
    """Strictly verify an existing condition manifest and every internal asset SHA256."""
    mp = Path(folder) / "manifest.json"
    if not mp.is_file():
        return None, "missing_manifest"
    raw = mp.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    if expected_manifest_sha and file_sha != expected_manifest_sha:
        return None, "manifest_sha_mismatch"
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError:
        return None, "corrupt_manifest_json"
    declared_sha = doc.get("manifest_sha256")
    computed_sha = canonical_sha256({k: v for k, v in doc.items() if k != "manifest_sha256"})
    if declared_sha != computed_sha:
        return None, "manifest_internal_sha_mismatch"
    ev = doc.get("evaluator") or {}
    if (doc.get("pose_backend"), ev.get("estimator"), ev.get("detector"), ev.get("slot_layout"), ev.get("slot_count")) != (
        "sdpose", "SDPose-Wholebody", "YOLO11x", "geometry", 134
    ):
        return None, "evaluator_mismatch"
    bg = doc.get("background") or {}
    if bg.get("status") != "aligned":
        return None, f"background_not_aligned:{bg.get('status')}"
    groups = doc.get("groups") or []
    if len(groups) != 1:
        return None, "unexpected_group_count"
    grp = groups[0]
    if len(grp.get("target_people") or ()) != 2 or len(grp.get("source_people") or ()) != 2:
        return None, "person_count_not_two"
    # Verify every internal file asset digest.
    to_check = []
    for key in ("source", "pose", "target"):
        asset = grp.get(key)
        if not isinstance(asset, dict) or not asset.get("path") or not asset.get("sha256"):
            return None, f"missing_asset_meta:{key}"
        to_check.append((asset["path"], asset["sha256"]))
    fg = grp.get("foreground") or {}
    for key in ("source", "target"):
        asset = fg.get(key)
        if not isinstance(asset, dict) or not asset.get("path") or not asset.get("sha256"):
            return None, f"missing_foreground:{key}"
        to_check.append((asset["path"], asset["sha256"]))
    for key in ("support", "mapped_source"):
        asset = bg.get(key)
        if not isinstance(asset, dict) or not asset.get("path") or not asset.get("sha256"):
            return None, f"missing_background_asset:{key}"
        to_check.append((asset["path"], asset["sha256"]))
    for rel, expected in to_check:
        fp = Path(folder) / rel
        if not fp.is_file() or fp.is_symlink():
            return None, f"missing_or_symlink_file:{rel}"
        if digest(fp) != expected:
            return None, f"asset_sha_mismatch:{rel}"
    pm = (doc.get("provenance") or {}).get("prompt_meta") or {}
    if pm.get("geom_status") != "PASS" or "Q4_K_M" not in str(pm.get("model", "")):
        return None, "prompt_meta_unverified"
    return doc, "ok"


def audit(data, history, kp_dir, seed):
    from scripts.audit import sdpose_prompt_geom_audit as geom
    from src.pose_control.qwen21_semantic_rl.config import RegionConfigSpec
    from PIL import Image
    pool, counts = [], Counter()
    old = read(history / "plan.json")["pool"]
    blocked = set()
    prior_train = set()
    old_assets = set()
    for role, keys in old.items():
        for key in keys:
            doc = read(history / "conditions" / key / "manifest.json")
            pair = doc["provenance"]["pair"]
            bucket = blocked if role == "holdout" else prior_train
            bucket.update([pair["note_id"], *(Path(pair[k + "_rgb_path"]).parent.name for k in ("source", "target"))])
            old_assets.update(digest(Path(pair[k + "_rgb_path"])) for k in ("source", "target"))
    index = {r["pair_id"]: r for r in map(json.loads, (data / "pairs/pairs_index_geometry.jsonl").read_bytes().splitlines())}
    pairs = list(map(json.loads, (data / "pairs/pairs.jsonl").read_bytes().splitlines()))
    random.Random(seed).shuffle(pairs)
    for r in pairs:
        counts["input"] += 1
        s = r["screen"]
        key = r["pair_id"]
        if not (s.get("meets_rl_gates") or s.get("source") == "rl_std"):
            continue
        if (s.get("face_sim") or s.get("face_min") or 0) < .38 or (s.get("bg_sim") or 0) < .55 or s.get("l1_bg", 999) > 45:
            continue
        src, tgt = [Path(r[x + "_rgb_path"]) for x in ("source", "target")]
        notes = sorted({r["note_id"], src.parent.name, tgt.parent.name})
        if set(notes) & blocked or any(n.startswith(("6a7c69ac", "692ecf82")) for n in notes):
            continue
        counts["pair_gate"] += 1
        folder = data / "q4km_prompts_v2/results" / key / "prompt"
        if not all((folder / f).is_file() for f in ("prompt_meta.json", "generation_prompt.txt", "hand_description.txt")):
            continue
        m = read(folder / "prompt_meta.json")
        prompt = folder / "generation_prompt.txt"
        desc = (folder / "hand_description.txt").read_text("utf8").strip()
        if ("Q4_K_M" not in m["model"] or "nothink" not in m["inference_mode"] or m["target_rgb_path"] != str(tgt)
                or digest(prompt) != m["prompt_sha256"] or desc not in prompt.read_text("utf8")
                or verify_q4km_text_gates(desc)):
            continue
        counts["q4km"] += 1
        geo = index.get(key, {})
        kp = geom.resolve_kp_path(str(tgt), {}, kp_dir, data / "q4km_prompts_v2/sdpose_kp_backfill")
        if not kp or not src.is_file() or not tgt.is_file():
            continue
        k = read(kp)
        facts = geom.extract_pose_facts(k)
        if not facts or facts["ambiguous_lr"] or geom.check_prompt_geometry(desc, facts)["status"] != "PASS":
            continue
        counts["geom_pass"] += 1
        people = [dict(points=p["points134"], scores=p["scores134"], box_xyxy=p["bbox_xyxy"])
                  for p in k["people"].values()]
        if len(people) != 2:
            continue
        with Image.open(src) as im:
            if im.width * k["height"] != im.height * k["width"] or (im.width, im.height) != (k["width"], k["height"]):
                counts["aspect_mismatch"] += 1
                continue
        summary = classify(people, (k["height"], k["width"]), RegionConfigSpec())
        if not summary:
            continue
        sha = [digest(src), digest(tgt)]
        if sha[1] != m["target_sha256"] or sha[0] == sha[1]:
            counts["binding_error"] += 1
            continue
        val_ok = not (set(notes) & prior_train or set(sha) & old_assets)
        if not val_ok:
            summary["eligible"] = []
        pool.append(dict(id=key, note=r["note_id"], notes=notes, sha=sha, **summary,
                         pair=r, prompt=str(prompt), prompt_sha=digest(prompt), kp=str(kp), kp_sha=digest(kp),
                         geometry={k: geo.get(k, {}).get("smplx") for k in ("source", "target")}))
        counts[summary["category"]] += 1
    return dict(split(pool, VALIDATION, TRAIN, blocked), counts=dict(counts), seed=seed,
                pose_backend="sdpose", stage="screening", requires_recatalog=True,
                regression=read(history / "plan.json")["holdout"], history=str(history), candidates=pool)


def _history_exclusions(history_dir: Path):
    plan = read(history_dir / "plan.json")
    old = plan["pool"]
    blocked_notes, prior_train_notes, old_assets, holdout_assets = set(), set(), set(), set()
    for role, keys in old.items():
        for key in keys:
            doc = read(history_dir / "conditions" / key / "manifest.json")
            pair = doc["provenance"]["pair"]
            notes = [pair["note_id"], *(Path(pair[k + "_rgb_path"]).parent.name for k in ("source", "target"))]
            shas = [digest(Path(pair[k + "_rgb_path"])) for k in ("source", "target")]
            if role == "holdout":
                blocked_notes.update(notes)
                holdout_assets.update(shas)
            else:
                prior_train_notes.update(notes)
            old_assets.update(shas)
    return {
        "blocked_notes": blocked_notes,
        "blocked_assets": holdout_assets,
        "prior_train_notes": prior_train_notes,
        "prior_train_assets": old_assets,
        "regression": plan["holdout"],
    }


def _copy_verified_condition(src_dir: Path, dst_dir: Path, expected_manifest_sha: str | None = None):
    doc, status = verify_condition_dir(src_dir, expected_manifest_sha=expected_manifest_sha)
    if status != "ok":
        return None, status
    shutil.copytree(src_dir, dst_dir, symlinks=False)
    doc2, status2 = verify_condition_dir(dst_dir, expected_manifest_sha=digest(src_dir / "manifest.json"))
    if status2 != "ok":
        raise RuntimeError(f"Copied condition failed integrity recheck: {dst_dir} ({status2})")
    return doc2, "ok"


def _write_review_html(output: Path, result: dict, coverage: dict):
    rows_html = []
    for role in ("validation", "test", "train"):
        for idx, item in enumerate(result[role]):
            cid = item["id"]
            rel_src = f"conditions/{cid}/source.png"
            rel_pose = f"conditions/{cid}/pose.png"
            rel_tgt = f"conditions/{cid}/target.png"
            anoms = ", ".join(item.get("anomalies") or ()) or "—"
            rows_html.append(
                f"<tr data-split='{escape(role)}' data-shot='{escape(item['shot'])}' "
                f"data-stratum='{escape(item.get('stratum', ''))}' data-purpose='{escape(item.get('near_purpose', ''))}'>"
                f"<td>{escape(role)} #{idx+1}</td>"
                f"<td><code>{escape(cid)}</code><br><small>note={escape(item['note'])}</small><br>"
                f"<small>stratum={escape(item.get('stratum',''))} / purpose={escape(item.get('near_purpose',''))}</small></td>"
                f"<td>palm={item.get('palm_px')}px<br>face={item.get('face_box_px')}px<br>"
                f"hands={item.get('measurable_hands')}<br>dist={item.get('min_cross_hand_dist_norm')}<br>"
                f"<small>anom={escape(anoms)}</small></td>"
                f"<td><img loading='lazy' src='{escape(rel_src)}' style='max-height:180px'></td>"
                f"<td><img loading='lazy' src='{escape(rel_pose)}' style='max-height:180px'></td>"
                f"<td><img loading='lazy' src='{escape(rel_tgt)}' style='max-height:180px'></td>"
                f"</tr>"
            )
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Phase 1 数据池人工抽检页</title>
<style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#f7f8fa;color:#1b2430}}
table{{border-collapse:collapse;width:100%;background:#fff}}
th,td{{border:1px solid #d7dde5;padding:6px 8px;vertical-align:top;font-size:13px}}
th{{background:#eef2f7;position:sticky;top:0}}
.controls{{margin:12px 0;display:flex;gap:8px;flex-wrap:wrap}}
button{{padding:6px 12px;cursor:pointer}}
</style></head><body>
<h1>Face-Hand Spatial RL Phase 1 · 数据池人工抽检页</h1>
<p>ready={result['ready']} ｜ train={len(result['train'])} ｜ validation={len(result['validation'])} ｜ test={len(result['test'])} ｜ regression={len(result.get('regression', []))}</p>
<p>Coverage summary: <code>{escape(json.dumps(coverage['split_counts'], ensure_ascii=False))}</code></p>
<div class="controls">
  <button onclick="filt('all')">全部</button>
  <button onclick="filt('validation')">Validation (20)</button>
  <button onclick="filt('test')">Independent Test ({len(result['test'])})</button>
  <button onclick="filt('train')">Train ({len(result['train'])})</button>
</div>
<table><thead><tr><th>Split</th><th>Pair / Stratum</th><th>Metrics &amp; Anomalies</th><th>Source A</th><th>Target Pose</th><th>Target RGB (audit only)</th></tr></thead>
<tbody>{"".join(rows_html)}</tbody></table>
<script>
function filt(sp){{document.querySelectorAll('tbody tr').forEach(tr=>{{tr.style.display=(sp==='all'||tr.dataset.split===sp)?'':'none';}});}}
</script></body></html>"""
    (output / "review_page.html").write_text(html, encoding="utf-8")


def _build_coverage_and_lock(output: Path, result: dict, *, screen: Path, resume_from: Path | None,
                             history_info: dict, cfg, rejections: list[dict]):
    split_ids = {}
    coverage = {"split_counts": {}, "canvas_hw": {}, "palm_px": {}, "face_box_px": {},
                "measurable_hands": {}, "anomalies": {}, "interaction_audit": {},
                "near_purpose_summary": result.get("near_purpose_summary"),
                "rejection_reasons": dict(Counter(r["reason"] for r in rejections))}
    lock_entries = {}
    for role in ("validation", "test", "train"):
        rows = result[role]
        notes, videos, frames, shas = set(), set(), set(), set()
        hws = Counter()
        palms, faces, mhands = [], [], []
        anoms = []
        inter_rows = []
        entries = []
        for item in rows:
            info = extract_identifiers(item)
            notes.update(info["notes"])
            videos.update(info["videos"])
            frames.update(info["frames"])
            shas.update(info["shas"])
            doc = read(item["manifest"])
            hws[f"{doc['hw'][0]}x{doc['hw'][1]}"] += 1
            palms.append(item.get("palm_px", 0))
            faces.append(item.get("face_box_px", 0))
            mhands.append(item.get("measurable_hands", 0))
            if item.get("anomalies"):
                anoms.append({"id": item["id"], "palm_px": item.get("palm_px"), "anomalies": item["anomalies"]})
            if item.get("stratum") == "interaction" or item.get("near_purpose") == "interaction":
                inter_rows.append({
                    "id": item["id"],
                    "has_interaction_anchor": item.get("has_interaction_anchor"),
                    "min_cross_hand_dist_norm": item.get("min_cross_hand_dist_norm"),
                    "palm_px": item.get("palm_px"),
                })
            entries.append({
                "id": item["id"],
                "stratum": item.get("stratum"),
                "near_purpose": item.get("near_purpose"),
                "shot": item["shot"],
                "note": item["note"],
                "notes": sorted(info["notes"]),
                "frames": sorted(info["frames"]),
                "rgb_sha256": list(item["sha"]),
                "prompt_sha256": item["prompt_sha"],
                "kp_sha256": item["kp_sha"],
                "manifest": item["manifest"],
                "manifest_sha256": item["manifest_sha"],
                "hw": doc["hw"],
                "target_tokens": doc["canvas"]["target_tokens"],
            })
        split_ids[role] = {"notes": notes, "videos": videos, "frames": frames, "shas": shas}
        coverage["split_counts"][role] = {
            "total": len(rows),
            "by_stratum": dict(Counter(r.get("stratum") for r in rows)),
            "unique_notes": len(notes),
            "unique_rgb_sha": len(shas),
        }
        coverage["canvas_hw"][role] = dict(hws)
        coverage["palm_px"][role] = {
            "min": min(palms) if palms else None,
            "median": sorted(palms)[len(palms) // 2] if palms else None,
            "max": max(palms) if palms else None,
        }
        coverage["face_box_px"][role] = {
            "min": min(faces) if faces else None,
            "median": sorted(faces)[len(faces) // 2] if faces else None,
            "max": max(faces) if faces else None,
        }
        coverage["measurable_hands"][role] = dict(Counter(mhands))
        coverage["anomalies"][role] = anoms
        coverage["interaction_audit"][role] = inter_rows
        lock_entries[role] = entries

    # Compute pairwise zero-leakage matrix.
    overlaps = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlaps[f"{a}_vs_{b}"] = {
            field: len(split_ids[a][field] & split_ids[b][field])
            for field in ("notes", "videos", "frames", "shas")
        }
    for role in ("validation", "test"):
        overlaps[f"{role}_vs_prior_train"] = {
            "notes": len(split_ids[role]["notes"] & history_info["prior_train_notes"]),
            "shas": len(split_ids[role]["shas"] & history_info["prior_train_assets"]),
        }
    for role in ("train", "validation", "test"):
        overlaps[f"{role}_vs_history_holdout"] = {
            "notes": len(split_ids[role]["notes"] & history_info["blocked_notes"]),
            "shas": len(split_ids[role]["shas"] & history_info["blocked_assets"]),
        }
    overlaps["pair_1345_in_test"] = any(r["id"] in EXCLUDED_TEST_PAIRS for r in result["test"])
    coverage["overlaps"] = overlaps

    lock = {
        "schema": "face_hand_phase1_splits_lock_v1",
        "ready": result["ready"],
        "missing": result["missing"],
        "prepare_script_sha256": digest(Path(__file__)),
        "screen_path": str(screen),
        "screen_sha256": digest(screen),
        "resume_from": str(resume_from) if resume_from else None,
        "resume_pool_sha256": digest(resume_from / "pool.json") if resume_from and (resume_from / "pool.json").is_file() else None,
        "base_manifest_sha256": cfg.base_manifest_sha256,
        "yolo_seg_sha256": YOLO_SEG_SHA256,
        "pose_backend": "sdpose",
        "regression": result.get("regression", []),
        "overlaps": overlaps,
        "splits": lock_entries,
    }
    lock["lock_sha256"] = canonical_sha256(lock)
    return coverage, lock


def materialize(screen, output, python, device, limit, *, resume_from=None, history=HISTORY, with_test=True,
                test_quota=None):
    from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
    from src.pose_control.qwen21_semantic_rl.catalog import build_catalog, load_frame
    from src.pose_control.qwen21_semantic_rl.config import load_config
    from src.pose_control.qwen21_semantic_rl.source_foreground import PersonForegroundSegmenter

    cfg = load_config("configs/semantic_feedback_rl_group_reward.yaml")
    pool = read(screen)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    history_dir = Path(pool.get("history") or history)
    history_info = _history_exclusions(history_dir)

    candidates_by_id = {c["id"]: c for c in pool["candidates"]}
    locked_val_rows, locked_train_rows = [], []
    reusable_dirs = {}
    rejections = []
    resume_audit = {}

    if resume_from is not None:
        resume_from = Path(resume_from).resolve(strict=True)
        prev_pool = read(resume_from / "pool.json")
        locked_val_rows = list(prev_pool.get("validation") or ())
        locked_train_rows = list(prev_pool.get("train") or ())
        prev_cond_root = resume_from / "conditions"
        selected_val_ids = {r["id"]: r["manifest_sha"] for r in locked_val_rows}
        selected_train_ids = {r["id"]: r["manifest_sha"] for r in locked_train_rows}
        audit_counts = Counter()
        if prev_cond_root.is_dir():
            for d in sorted(x for x in prev_cond_root.iterdir() if x.is_dir()):
                expected_sha = selected_val_ids.get(d.name) or selected_train_ids.get(d.name)
                doc, status = verify_condition_dir(d, expected_manifest_sha=expected_sha)
                if status == "ok":
                    reusable_dirs[d.name] = d
                    tag = ("selected_val" if d.name in selected_val_ids
                           else "selected_train" if d.name in selected_train_ids
                           else "reusable_aligned")
                    audit_counts[tag] += 1
                else:
                    audit_counts[status] += 1
                    rejections.append({"id": d.name, "stage": "resume_audit", "reason": status})
        resume_audit = dict(audit_counts)
        print("Resume audit:", resume_audit, flush=True)

    verified = []
    done_keys = set()
    examined_count = 0
    result = None

    def try_verify_text(item):
        desc_path = Path(item["prompt"]).parent / "hand_description.txt"
        if not desc_path.is_file():
            return ["missing_hand_description"]
        return verify_q4km_text_gates(desc_path.read_text("utf-8").strip())

    def register_verified(item, folder, doc):
        nonlocal result
        new = classify(doc["groups"][0]["target_people"], tuple(doc["hw"]), cfg.region)
        if not new:
            rejections.append({"id": item["id"], "stage": "classify_post_sdpose", "reason": "classify_none"})
            return False
        if not item.get("eligible"):
            new["eligible"] = []
        verified.append({
            **item, **new,
            "manifest": str(folder / "manifest.json"),
            "manifest_sha": digest(folder / "manifest.json"),
        })
        if with_test:
            result = build_splits_with_test(
                verified,
                locked_validation=locked_val_rows,
                locked_train=locked_train_rows,
                test_quota=test_quota or TEST,
                blocked_notes=history_info["blocked_notes"],
                blocked_assets=history_info["blocked_assets"],
                prior_train_notes=history_info["prior_train_notes"],
                prior_train_assets=history_info["prior_train_assets"],
            )
        else:
            result = split(verified, VALIDATION, TRAIN, history_info["blocked_notes"])
        return True

    # Phase A: Reuse all verified existing directories from resume_from (ZERO GPU cost, read-only on old dir).
    priority_ids = [r["id"] for r in locked_val_rows] + [r["id"] for r in locked_train_rows]
    priority_ids += [k for k in sorted(reusable_dirs) if k not in set(priority_ids)]
    for key in priority_ids:
        if key not in reusable_dirs or key not in candidates_by_id:
            continue
        item = candidates_by_id[key]
        dedup_key = (key, tuple(item["sha"]), item["prompt_sha"], item["kp_sha"])
        if dedup_key in done_keys:
            continue
        done_keys.add(dedup_key)
        text_errs = try_verify_text(item)
        if text_errs and key not in {r["id"] for r in locked_val_rows}:
            rejections.append({"id": key, "stage": "q4km_text_gate", "reason": ",".join(text_errs)})
            continue
        dst = output / "conditions" / key
        doc, status = _copy_verified_condition(reusable_dirs[key], dst)
        if status != "ok":
            rejections.append({"id": key, "stage": "copy_reuse", "reason": status})
            continue
        register_verified(item, dst, doc)
    if result:
        print("After read-only reuse:", "ready=", result["ready"], "missing=", result["missing"],
              "verified=", len(verified), flush=True)

    # Phase B: Materialize only what is still missing on GPU, prioritizing missing shot types!
    if not result or not result["ready"]:
        segmenter = PersonForegroundSegmenter(YOLO_SEG_PATH, YOLO_SEG_SHA256, device=device)
        already_rejected_in_resume = {r["id"] for r in rejections if r["stage"] == "resume_audit"}
        ordered_candidates = list(pool.get("validation") or ()) + list(pool.get("train") or ()) + list(pool["candidates"])
        with SDPoseWorker(python, device=device) as worker:
            for item in ordered_candidates:
                if result and result["ready"]:
                    break
                key = item["id"]
                dedup_key = (key, tuple(item["sha"]), item["prompt_sha"], item["kp_sha"])
                if dedup_key in done_keys or key in already_rejected_in_resume:
                    continue
                if examined_count >= limit:
                    break
                # Smart shot & note pre-filter: skip candidates that cannot fill any currently-missing bucket.
                if result and result["missing"]:
                    miss_keys = set(result["missing"])
                    need_full = "full" in miss_keys
                    need_near_train = "near" in miss_keys
                    need_test = any(k.startswith("test_") for k in miss_keys)
                    if item["shot"] == "near" and not (need_near_train or need_test):
                        continue
                    if item["shot"] == "full" and not need_full:
                        continue
                    cand_ids = extract_identifiers(item)
                    val_test_notes = set(history_info["blocked_notes"])
                    val_test_notes.update(n for row in result["validation"] + result.get("test", [])
                                          for n in extract_identifiers(row)["notes"])
                    if cand_ids["notes"] & val_test_notes:
                        continue
                    if item["shot"] == "near" and not need_near_train and need_test:
                        # Only looking for test candidates now; must be disjoint from prior & current train.
                        train_notes = set(history_info["prior_train_notes"])
                        train_notes.update(n for row in result["train"] for n in extract_identifiers(row)["notes"])
                        if cand_ids["notes"] & train_notes or key in EXCLUDED_TEST_PAIRS:
                            continue
                        needed_strata = {k[5:] for k in miss_keys if k.startswith("test_")}
                        if not (set(item.get("eligible") or ()) & needed_strata):
                            continue
                done_keys.add(dedup_key)
                examined_count += 1
                text_errs = try_verify_text(item)
                if text_errs:
                    rejections.append({"id": key, "stage": "q4km_text_gate", "reason": ",".join(text_errs)})
                    continue
                r = item["pair"]
                prompt, kp = Path(item["prompt"]), Path(item["kp"])
                if digest(prompt) != item["prompt_sha"] or digest(kp) != item["kp_sha"]:
                    raise ValueError(f"Condition changed on disk: {key}")
                frames = [load_frame(r[role + "_rgb_path"], sha, r[role + "_frame_id"])
                          for role, sha in zip(("source", "target"), item["sha"])]
                meta = read(prompt.parent / "prompt_meta.json")
                meta.update(geom_status="PASS", geom_check_version="sdpose_geom_v22",
                            keypoints_json=str(kp), keypoints_sha256=item["kp_sha"])
                folder = output / "conditions" / key
                try:
                    doc = build_catalog(
                        folder, cfg=cfg, base_sha=cfg.base_manifest_sha256, group_id=key,
                        prompt=prompt.read_text("utf8").strip(), upload_class="xiaohongshu_real_person_rgb",
                        source=frames[0], target=frames[1], worker=worker, segmenter=segmenter,
                        provenance=dict(pair=r, prompt_meta=meta),
                    )
                except ValueError as exc:
                    if not str(exc).startswith(("A dual interaction", "Source and target frames",
                                                "The condition must identify at most two target SDPose people")):
                        raise
                    rejections.append({"id": key, "stage": "build_catalog", "reason": str(exc)})
                    print("excluded", key, str(exc), flush=True)
                    continue
                if doc["background"]["status"] != "aligned":
                    rejections.append({"id": key, "stage": "background", "reason": str(doc["background"]["status"])})
                    continue
                if register_verified(item, folder, doc):
                    print(f"new={examined_count} verified={len(verified)} {key} ({item['shot']}) missing={result['missing']}", flush=True)

    if not result:
        raise RuntimeError("No eligible conditions")

    result.update(
        stage="catalog",
        pose_backend="sdpose",
        screen_sha=digest(screen),
        regression=pool["regression"],
        history=pool["history"],
        examined_new=examined_count,
        reused_verified=len(reusable_dirs),
        resume_audit=resume_audit,
        examined=len(done_keys),
    )
    coverage, lock = _build_coverage_and_lock(
        output, result, screen=screen, resume_from=resume_from, history_info=history_info, cfg=cfg, rejections=rejections,
    )
    # Verify zero leakage across all splits before declaring ready!
    for pair_key, ov in coverage["overlaps"].items():
        if pair_key == "pair_1345_in_test":
            if ov:
                raise RuntimeError("Pair 1345 leaked into independent test split!")
        elif any(v > 0 for v in ov.values()):
            raise RuntimeError(f"Split leak detected in {pair_key}: {ov}")

    with (output / "pool.json").open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with (output / "splits.lock.json").open("x", encoding="utf8") as f:
        json.dump(lock, f, ensure_ascii=False, indent=2)
    with (output / "coverage.json").open("x", encoding="utf8") as f:
        json.dump(coverage, f, ensure_ascii=False, indent=2)
    with (output / "rejections.jsonl").open("x", encoding="utf8") as f:
        for row in rejections:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_review_html(output, result, coverage)

    print(
        f"DONE ready={result['ready']} train={len(result['train'])} val={len(result['validation'])} "
        f"test={len(result.get('test', []))} lock_sha={lock['lock_sha256']}",
        flush=True,
    )
    if not result["ready"]:
        raise RuntimeError("Incomplete pool: " + str(result["missing"]))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--history", type=Path, default=HISTORY)
    p.add_argument("--kp-dir", type=Path, default=KP)
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--materialize", type=Path)
    p.add_argument("--resume-from", type=Path, default=None,
                   help="Read-only previous materialized run dir (e.g. native-v1) to reuse verified conditions")
    p.add_argument("--no-test-split", action="store_true",
                   help="Disable independent test split locking (legacy behavior)")
    p.add_argument("--test-quota", type=str, default=None,
                   help='Optional JSON dict overriding test stratum quotas, e.g. \'{"both":5,"interaction":3,"hand":6,"face":6}\'')
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=450)
    p.add_argument("--sdpose-python", type=Path,
                   default=Path("/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"))
    a = p.parse_args()
    if a.materialize:
        tq = json.loads(a.test_quota) if a.test_quota else None
        return materialize(
            a.materialize, a.output.resolve(), a.sdpose_python, a.device, a.limit,
            resume_from=a.resume_from, history=a.history, with_test=not a.no_test_split,
            test_quota=tq,
        )
    result = audit(a.data, a.history, a.kp_dir, a.seed)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(result["counts"], result["missing"], len(result["candidates"]), flush=True)


if __name__ == "__main__":
    main()
