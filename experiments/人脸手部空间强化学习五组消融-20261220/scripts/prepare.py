"""Audit native-size pairs without new detections. Materialization rechecks SDPose on both canvases."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import math
import random

DATA = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)")
KP = Path("/data/shangguanrz/datasets/xiaohongshu(two)/frames/geometry/skeleton/sdpose_2d_kp")
HISTORY = Path("/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z")
VALIDATION = {"both": 4, "interaction": 4, "hand": 6, "face": 6}
TRAIN = {"near": 70, "full": 30}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shot(palm, face, full):
    if palm >= 60 or face >= 96:
        return "near"
    return "full" if full else None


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


def continuous(hand, palm):
    # A fingertip from another actor can inflate the palm estimate.
    import numpy as np
    points, valid = hand.points, hand.valid
    links = [(0, j) for j in (1, 5, 9, 13, 17)]
    links += [(i, i+1) for i in range(1, 21) if i % 4]
    return all(float(np.linalg.norm(points[i] - points[j])) < (1.65 if i == 0 else .95) * palm
               for i, j in links if valid[i] and valid[j])


def classify(people, hw, region):
    from src.pose_control.qwen21_semantic_rl.study_pose import _read_people, _bind_hands, _hand_anatomy, build_anchors
    poses = _read_people(people, hw)
    if len(poses) != 2:
        return None
    palms = []
    for person in poses:
        for hand in _bind_hands(person, region).values():
            val, info = _hand_anatomy(hand)
            if val is not None and continuous(hand, info["palm_px"]):
                palms.append(info["palm_px"])
    anchors = build_anchors(people, hw=hw, cfg=region)
    faces = [min((a.bbox[2]-a.bbox[0])*hw[1], (a.bbox[3]-a.bbox[1])*hw[0])/1000
             for a in anchors if a.body_part == "face" and a.bbox]
    palm, face = max(palms, default=0), max(faces, default=0)
    full = all(p.wholebody_valid[[10, 13]].all() for p in poses)
    kind = shot(palm, face, full)
    if not kind:
        return None
    options = []
    if palm >= 60 and face >= 96:
        options.append("both")
    if palm >= 60 and any(a.body_part == "interaction" for a in anchors):
        options.append("interaction")
    if palm >= 60:
        options.append("hand")
    if face >= 96:
        options.append("face")
    return dict(shot=kind, category=options[0] if options else "full", eligible=options,
                palm_px=palm, face_box_px=round(face, 2), measurable_hands=len(palms))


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
            doc = read(history/"conditions"/key/"manifest.json")
            pair = doc["provenance"]["pair"]
            bucket = blocked if role == "holdout" else prior_train
            bucket.update([pair["note_id"], *(Path(pair[k+"_rgb_path"]).parent.name for k in ("source","target"))])
            old_assets.update(digest(Path(pair[k+"_rgb_path"])) for k in ("source","target"))
    index = {r["pair_id"]: r for r in map(json.loads,(data/"pairs/pairs_index_geometry.jsonl").read_bytes().splitlines())}
    pairs = list(map(json.loads,(data/"pairs/pairs.jsonl").read_bytes().splitlines()))
    random.Random(seed).shuffle(pairs)
    for r in pairs:
        counts["input"] += 1
        s = r["screen"]
        key = r["pair_id"]
        if not (s.get("meets_rl_gates") or s.get("source") == "rl_std"):
            continue
        if (s.get("face_sim") or s.get("face_min") or 0) < .38 or (s.get("bg_sim") or 0) < .55 or s.get("l1_bg",999) > 45:
            continue
        src, tgt = [Path(r[x+"_rgb_path"]) for x in ("source","target")]
        notes = sorted({r["note_id"],src.parent.name,tgt.parent.name})
        if set(notes) & blocked or any(n.startswith(("6a7c69ac","692ecf82")) for n in notes):
            continue
        counts["pair_gate"] += 1
        folder = data/"q4km_prompts_v2/results"/key/"prompt"
        if not all((folder/f).is_file() for f in ("prompt_meta.json","generation_prompt.txt","hand_description.txt")):
            continue
        m = read(folder/"prompt_meta.json")
        prompt = folder/"generation_prompt.txt"
        desc = (folder/"hand_description.txt").read_text("utf8").strip()
        if ("Q4_K_M" not in m["model"] or "nothink" not in m["inference_mode"] or m["target_rgb_path"] != str(tgt)
                or digest(prompt) != m["prompt_sha256"] or desc not in prompt.read_text("utf8")
                or not 50 <= len(desc.split()) <= 240):
            continue
        counts["q4km"] += 1
        geo = index.get(key, {})
        kp = geom.resolve_kp_path(str(tgt), {}, kp_dir, data/"q4km_prompts_v2/sdpose_kp_backfill")
        if not kp or not src.is_file() or not tgt.is_file():
            continue
        k = read(kp)
        facts = geom.extract_pose_facts(k)
        if not facts or facts["ambiguous_lr"] or geom.check_prompt_geometry(desc, facts)["status"] != "PASS":
            continue
        counts["geom_pass"] += 1
        people = [dict(points=p["points134"],scores=p["scores134"],box_xyxy=p["bbox_xyxy"])
                  for p in k["people"].values()]
        if len(people) != 2:
            continue
        with Image.open(src) as im:
            if im.width*k["height"] != im.height*k["width"] or (im.width, im.height) != (k["width"], k["height"]):
                counts["aspect_mismatch"] += 1
                continue
        summary = classify(people,(k["height"],k["width"]),RegionConfigSpec())
        if not summary:
            continue
        sha = [digest(src),digest(tgt)]
        if sha[1] != m["target_sha256"] or sha[0] == sha[1]:
            counts["binding_error"] += 1
            continue
        val_ok = not (set(notes) & prior_train or set(sha) & old_assets)
        if not val_ok:
            summary["eligible"] = []
        pool.append(dict(id=key,note=r["note_id"],notes=notes,sha=sha,**summary,
                         pair=r, prompt=str(prompt),prompt_sha=digest(prompt),kp=str(kp),kp_sha=digest(kp),
                         geometry={k:geo.get(k,{}).get("smplx") for k in ("source","target")}))
        counts[summary["category"]] += 1
    return dict(split(pool, VALIDATION, TRAIN, blocked), counts=dict(counts), seed=seed,
                pose_backend="sdpose", stage="screening", requires_recatalog=True,
                regression=read(history/"plan.json")["holdout"], history=str(history), candidates=pool)


def materialize(screen, output, python, device, limit):
    from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
    from src.pose_control.qwen21_semantic_rl.catalog import build_catalog, load_frame
    from src.pose_control.qwen21_semantic_rl.config import load_config
    from src.pose_control.qwen21_semantic_rl.source_foreground import PersonForegroundSegmenter
    cfg = load_config("configs/semantic_feedback_rl_group_reward.yaml")
    pool = read(screen)
    output.mkdir(parents=True, exist_ok=False)
    segmenter = PersonForegroundSegmenter(Path("/data/shangguanrz/models/home-models/ultralytics/yolo11x-seg.pt"),
        "4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c", device=device)
    verified, done = [], set()
    result = None
    with SDPoseWorker(python, device=device) as worker:
        for item in pool["validation"] + pool["train"] + pool["candidates"]:
            key = item["id"]
            if key in done:
                continue
            if len(done) >= limit:
                break
            if result and item["shot"]=="near" and set(result["missing"])=={"full"}:
                continue
            done.add(key)
            r = item["pair"]
            prompt, kp = Path(item["prompt"]), Path(item["kp"])
            if digest(prompt) != item["prompt_sha"] or digest(kp) != item["kp_sha"]:
                raise ValueError("Condition changed")
            frames = [load_frame(r[role+"_rgb_path"], sha, r[role+"_frame_id"])
                      for role,sha in zip(("source","target"),item["sha"])]
            meta = read(prompt.parent/"prompt_meta.json")
            meta.update(geom_status="PASS",geom_check_version="sdpose_geom_v22",
                        keypoints_json=str(kp), keypoints_sha256=item["kp_sha"])
            folder = output/"conditions"/key
            try:
                doc = build_catalog(folder, cfg=cfg, base_sha=cfg.base_manifest_sha256, group_id=key,
                        prompt=prompt.read_text("utf8").strip(), upload_class="xiaohongshu_real_person_rgb",
                        source=frames[0],target=frames[1],worker=worker,segmenter=segmenter,
                        provenance=dict(pair=r,prompt_meta=meta))
            except ValueError as exc:
                if not str(exc).startswith(("A dual interaction","Source and target frames",
                                            "The condition must identify at most two target SDPose people")):
                    raise
                print("excluded",key,str(exc),flush=True)
                continue
            if doc["background"]["status"]!="aligned":
                continue
            new = classify(doc["groups"][0]["target_people"],tuple(doc["hw"]),cfg.region)
            if not new:
                continue
            if not item["eligible"]:
                new["eligible"]=[]
            verified.append({**item,**new,"manifest":str(folder/"manifest.json"),
                             "manifest_sha":digest(folder/"manifest.json")})
            result = split(verified,VALIDATION,TRAIN,set())
            print(len(done),key,result["missing"],flush=True)
            if result["ready"]:
                break
    if not result:
        raise RuntimeError("No eligible conditions")
    result.update(stage="catalog", pose_backend="sdpose", screen_sha=digest(screen),
                  regression=pool["regression"],history=pool["history"], examined=len(done))
    with (output/"pool.json").open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    if not result["ready"]:
        raise RuntimeError("Incomplete pool: "+str(result["missing"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--history", type=Path, default=HISTORY)
    p.add_argument("--kp-dir", type=Path, default=KP)
    p.add_argument("--seed",type=int,default=20261220)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--materialize",type=Path)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--limit",type=int,default=450)
    p.add_argument("--sdpose-python",type=Path,default=Path("/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"))
    a = p.parse_args()
    if a.materialize:
        return materialize(a.materialize,a.output.resolve(),a.sdpose_python,a.device,a.limit)
    result = audit(a.data,a.history,a.kp_dir,a.seed)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(result["counts"],result["missing"],len(result["candidates"]),flush=True)


if __name__ == "__main__":
    main()
