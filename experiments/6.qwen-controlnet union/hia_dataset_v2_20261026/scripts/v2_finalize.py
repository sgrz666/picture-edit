"""V2视频互斥、分层自动质量审核、区域监督和有界动作配对。仅写新元数据。"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import uuid
import zlib

SCHEMA = "hia_rgb_pose_v2"
SPLITS = ("train", "val", "test")
CHAMP = {**{c: "train" for c in ("000000","000111","000222","000333","000444","000666","000888")},
         "000555": "val", "000777": "test", "000999": "test"}
POSE_FIELDS = ("candidate", "confidence", "valid_keypoint_mask", "effective_confidence", "hand_block_slices")
VISIBILITY_POLICY = "bounds_raw_region_usability_v2"


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _constant(value):
    raise ValueError(f"non-finite JSON: {value}")


def _load(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_constant)
    _dump(value)
    return value


def _lines(path):
    for _,value in _indexed_lines(path):
        yield value


def _indexed_lines(path):
    with Path(path).open(encoding="utf-8") as handle:
        while True:
            position=handle.tell(); line=handle.readline()
            if not line: break
            if line.strip():
                value = json.loads(line, parse_constant=_constant)
                _dump(value)
                yield position,value


def _sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int,float)) and math.isfinite(value)


def _slices(row):
    raw = row["hand_block_slices"]
    if not isinstance(raw,dict): raise ValueError("hand_block_slices must be a mapping")
    result = {name: raw.get(name, raw.get(name[-1])) for name in ("hand_a","hand_b")}
    if any(not isinstance(value,list) or len(value)!=2 or any(isinstance(v,bool) or not isinstance(v,int) for v in value)
           for value in result.values()) or sorted(result.values()) != [[92,113],[113,134]]:
        raise ValueError("hand_block_slices must map the two distinct 21-point hand blocks")
    if any(name in raw and name[-1] in raw and raw[name]!=raw[name[-1]] for name in result):
        raise ValueError("ambiguous hand_block_slices aliases")
    return result


def _raw_hand_usable(row,name):
    return row.get("hand_raw_pose_usable",{}).get(name,True)


def _audit_valid(audit):
    if not isinstance(audit, dict) or not isinstance(audit.get("gate_id"),str) or not audit["gate_id"] or not _is_sha(audit.get("gate_config_sha256")):
        raise ValueError("invalid quality gate audit identity")
    if not isinstance(audit.get("strata"),dict):
        raise ValueError("quality gate audit needs strata")


def _approved(audit,name):
    stratum=audit["strata"].get(name,{})
    if not isinstance(stratum,dict) or stratum.get("approved") is not True: return False
    if any(isinstance(stratum.get(k),bool) or not isinstance(stratum.get(k),int) or stratum[k]<=0
           for k in ("reviewed_frames","reviewed_videos")):
        raise ValueError("approved audit stratum lacks positive independent review counts")
    return True


def _validate(row, audit, *,require_approved=True):
    required = ("frame_id","clip_id","shard","frame_idx","timestamp_sec","shot_id","source_video_sha256",
                "original_hw","rgb_path","rgb_sha256","pose_path",*POSE_FIELDS,"quality","face_usable",
                "hand_a_usable","hand_b_usable","hand_a_status","hand_b_status","loss_mask")
    if not isinstance(row,dict) or any(key not in row for key in required):
        raise ValueError("V2 frame is missing required fields")
    for key in ("frame_id","clip_id","shot_id","rgb_path","pose_path"):
        if not isinstance(row[key],str) or not row[key]: raise ValueError(f"invalid {key}")
    if not _is_sha(row["rgb_sha256"]) or not _is_sha(row["source_video_sha256"]): raise ValueError("invalid SHA256")
    if isinstance(row["frame_idx"],bool) or not isinstance(row["frame_idx"],int) or row["frame_idx"] < 0:
        raise ValueError("invalid frame_idx")
    if not _number(row["timestamp_sec"]) or row["timestamp_sec"] < 0: raise ValueError("invalid timestamp_sec")
    hw = row["original_hw"]
    if not isinstance(hw,list) or len(hw)!=2 or any(isinstance(v,bool) or not isinstance(v,int) or v<=0 for v in hw):
        raise ValueError("invalid original_hw")
    points, raw = row["candidate"],row["confidence"]
    if not isinstance(points,list) or len(points)!=134 or not isinstance(raw,list) or len(raw)!=134:
        raise ValueError("pose must be candidate[134,2], confidence[134]")
    if any(not isinstance(xy,list) or len(xy)!=2 or not all(_number(x) for x in xy) for xy in points) or not all(_number(v) for v in raw):
        raise ValueError("raw pose must be finite; SimCC values are not probabilities")
    q = row["quality"]
    if not isinstance(q,dict) or q.get("main_pass") is not True: raise ValueError("main_pass must be True")
    if q.get("gate_id") != audit["gate_id"] or q.get("gate_config_sha256") != audit["gate_config_sha256"]:
        raise ValueError("quality gate reference mismatch")
    if not isinstance(q.get("audit_stratum"),str) or not q["audit_stratum"]: raise ValueError("invalid audit_stratum")
    if require_approved and not _approved(audit,q["audit_stratum"]):
        raise ValueError("audit stratum has not passed independent sampled review")
    if row["face_usable"] is not True or q.get("face",{}).get("usable") is not True:
        raise ValueError("main_pass requires usable face")
    slices = _slices(row)
    if row.get("hand_body_wrist_indices",{"hand_a":4,"hand_b":7})!={"hand_a":4,"hand_b":7}:
        raise ValueError("hand_a/body wrist4 and hand_b/body wrist7 mapping must be explicit and consistent")
    body=q.get("body",{})
    if not isinstance(body,dict): raise ValueError("quality.body must be a mapping")
    body_points=body.get("trusted_inframe_body_points",18)
    if isinstance(body_points,bool) or not isinstance(body_points,int) or not 0<=body_points<=18:
        raise ValueError("quality.body.trusted_inframe_body_points must be an integer in [0,18]")
    losses = {"body":int(body_points>=6),"face":1}
    for name in ("hand_a","hand_b"):
        hand = q.get("hands",{}).get(name,{})
        status = hand.get("status")
        if status not in ("visible_clear","occluded","out_of_frame"):
            raise ValueError(f"main_pass cannot contain hand status {status}")
        usable = hand.get("usable")
        if not isinstance(usable,bool) or (usable and status!="visible_clear") or row[name+"_usable"] is not usable or row[name+"_status"] != status:
            raise ValueError(f"{name} usable/status is not derived from the hand decision")
        if status in ("occluded","out_of_frame") and not hand.get("evidence"):
            raise ValueError(f"{name} invisible/occluded state requires evidence")
        # Quality owns the actual occlusion/blur decision; no detection failure is relabelled here.
        losses[name] = int(usable)
    if row["loss_mask"] != losses or q.get("loss_mask") != losses:
        raise ValueError("loss_mask differs from usable regions")
    strict = row["hand_a_usable"] and row["hand_b_usable"]
    if q.get("strict_subset") is not strict: raise ValueError("strict_subset is not derived from main/face/hands")
    height,width = hw
    if "hand_raw_pose_usable" in row:
        flags=row["hand_raw_pose_usable"]
        if not isinstance(flags,dict) or any(not isinstance(flags.get(name),bool) for name in ("hand_a","hand_b")):
            raise ValueError("hand_raw_pose_usable requires a boolean for each side")
    if "hand_landmarks21" in row:
        native=row["hand_landmarks21"]
        if not isinstance(native,dict) or row.get("hand_landmarks_source")!="mediapipe_native_crop":
            raise ValueError("native hand_landmarks21 requires mediapipe_native_crop source")
        for name in ("hand_a","hand_b"):
            points21=native.get(name)
            if points21 is None: continue
            if row[name+"_status"]!="visible_clear" or not isinstance(points21,list) or len(points21)!=21 or any(
                    not isinstance(xy,list) or len(xy)!=2 or not all(_number(v) for v in xy)
                    or not (0<=xy[0]<width and 0<=xy[1]<height) for xy in points21):
                raise ValueError("native hand landmarks must be 21 finite original-pixel in-frame points on a visible clear hand")
    expected = [score>=.3 and 0<=xy[0]<width and 0<=xy[1]<height for xy,score in zip(points,raw)]
    for name,(start,end) in slices.items():
        if not row[name+"_usable"] or not _raw_hand_usable(row,name): expected[start:end] = [False]*21
    mask,effective = row["valid_keypoint_mask"],row["effective_confidence"]
    if not isinstance(mask,list) or len(mask)!=134 or any(not isinstance(v,bool) for v in mask) or mask!=expected:
        raise ValueError("valid_keypoint_mask is not bounds/raw/region derived")
    if not isinstance(effective,list) or len(effective)!=134 or not all(_number(v) for v in effective) or effective != [s if ok else 0 for s,ok in zip(raw,expected)]:
        raise ValueError("effective_confidence is not exactly masked raw confidence")
    if row.get("keypoint_visibility_policy",VISIBILITY_POLICY) != VISIBILITY_POLICY:
        raise ValueError("invalid keypoint_visibility_policy")
    _dump(row)


class _UF:
    def __init__(self): self.parent={}
    def find(self, x):
        self.parent.setdefault(x,x)
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]]
            x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        self.parent[max(a,b)]=min(a,b)


def _freeze(extra):
    result = {clip:{split} for clip,split in CHAMP.items()}
    for clip,values in (extra or {}).items():
        values = [values] if isinstance(values,str) else values
        if not values or any(v not in SPLITS for v in values): raise ValueError("invalid frozen_splits")
        result.setdefault(str(clip),set()).update(values)
    return {clip:sorted(values) for clip,values in sorted(result.items())}


def _assign(groups,seed,ratios):
    active=[g for g in groups if g["split"]!="quarantine"]
    desired=[math.floor(len(active)*v) for v in ratios]
    for i in sorted(range(3),key=lambda i:(-(len(active)*ratios[i]-desired[i]),i))[:len(active)-sum(desired)]: desired[i]+=1
    if len(active)>=3 and all(ratios):
        for i in range(3):
            if desired[i]==0:
                donor=max(range(3),key=lambda j:desired[j]); desired[donor]-=1; desired[i]+=1
    counts=Counter(g["split"] for g in active if g["split"])
    pending=sorted((g for g in active if g["split"] is None),key=lambda g:_sha(f"{seed}:{g['group_id']}"))
    for offset,g in enumerate(pending):
        empty=[i for i in range(3) if ratios[i]>0 and counts[SPLITS[i]]==0]
        choices=empty if len(pending)-offset<=len(empty) else [i for i in range(3) if ratios[i]>0]
        i=max(choices,key=lambda i:(desired[i]-counts[SPLITS[i]],ratios[i],-i))
        g["split"]=SPLITS[i]; counts[SPLITS[i]]+=1


def _normal(row,start,count,origin,scale_a,scale_b,threshold):
    points=row["candidate"][start:start+count]; conf=row["effective_confidence"][start:start+count]
    if any(conf[i]<threshold for i in (origin,scale_a,scale_b)): return None
    scale=math.dist(points[scale_a],points[scale_b])
    if scale<=1e-8: return None
    return [[(xy[j]-points[origin][j])/scale for j in (0,1)] for xy in points]


def _local(a,b,name,cfg):
    if name=="face":
        if not a["face_usable"] or not b["face_usable"]: return None
        sa=sb=24; count=68; origin=30; anchor_a,anchor_b=36,45; minimum=40
    else:
        if not a[name+"_usable"] or not b[name+"_usable"]: return None
        def hand(row):
            if "hand_landmarks21" in row:
                points=row["hand_landmarks21"].get(name)
                return (points,[True]*21) if points is not None else (None,None)
            if not _raw_hand_usable(row,name): return None,None
            start,end=_slices(row)[name]
            return row["candidate"][start:end],[v>=cfg["confidence_threshold"] for v in row["effective_confidence"][start:end]]
        pa,va=hand(a); pb,vb=hand(b)
        if pa is None or pb is None or not all(va[i] and vb[i] for i in (0,9)): return None
        sa,sb=math.dist(pa[0],pa[9]),math.dist(pb[0],pb[9])
        common=[i for i in range(21) if va[i] and vb[i]]
        if sa<=1e-8 or sb<=1e-8 or len(common)<12: return None
        # Native detector supplies detection validity, never invented per-point probabilities.
        return sum(math.dist([(pa[i][j]-pa[0][j])/sa for j in (0,1)],
                             [(pb[i][j]-pb[0][j])/sb for j in (0,1)]) for i in common)/len(common)
    x=_normal(a,sa,count,origin,anchor_a,anchor_b,cfg["confidence_threshold"])
    y=_normal(b,sb,count,origin,anchor_a,anchor_b,cfg["confidence_threshold"])
    common=[i for i in range(count) if a["effective_confidence"][sa+i]>=cfg["confidence_threshold"] and b["effective_confidence"][sb+i]>=cfg["confidence_threshold"]]
    if x is None or y is None or len(common)<minimum: return None
    return sum(math.dist(x[i],y[i]) for i in common)/len(common)


def _body(a,b,threshold):
    def normal(row):
        points=row["candidate"]; conf=row["effective_confidence"]
        if any(conf[i]<threshold for i in (1,8,11)): return None
        pelvis=[(points[8][j]+points[11][j])/2 for j in (0,1)]
        scale=math.dist(points[1],pelvis)
        if scale<=1e-8: return None
        return [[(xy[j]-pelvis[j])/scale for j in (0,1)] for xy in points[:18]]
    x,y=normal(a),normal(b)
    common=[i for i in range(18) if a["effective_confidence"][i]>=threshold and b["effective_confidence"][i]>=threshold]
    if x is None or y is None or len(common)<8: return None
    return math.sqrt(sum(math.dist(x[i],y[i])**2 for i in common)/len(common))


def _motion(a,b,cfg):
    values={"body_distance":_body(a,b,cfg["confidence_threshold"]),
            **{name+"_distance":_local(a,b,name,cfg) for name in ("hand_a","hand_b","face")}}
    thresholds={"body":cfg["min_pose_distance"],"hand_a":cfg["min_hand_distance"],"hand_b":cfg["min_hand_distance"],"face":cfg["min_face_distance"]}
    reasons=[name for name,limit in thresholds.items() if values[name+"_distance"] is not None and values[name+"_distance"]>=limit]
    score=max((v*(1 if name=="body_distance" else .5) for name,v in values.items() if v is not None),default=0)
    return values,reasons,score


def _pairs(frames,cfg,seed):
    shots=defaultdict(list)
    for row in frames: shots[row["shot_id"]].append(row)
    for shot in sorted(shots):
        rows=shots[shot]
        anchors=sorted(rows,key=lambda row:_sha(f"{seed}:source:{row['frame_id']}"))[:cfg["source_candidate_budget"]]
        for target in sorted(rows,key=lambda row:(row["timestamp_sec"],row["frame_id"])):
            candidates=[]
            for source in anchors:
                if source["frame_id"]==target["frame_id"] or source["rgb_sha256"]==target["rgb_sha256"]: continue
                gap=abs(source["timestamp_sec"]-target["timestamp_sec"])
                if gap+1e-9<cfg["min_time_gap_sec"]: continue
                distances,reasons,score=_motion(source,target,cfg)
                if not reasons: continue
                pair={"schema":SCHEMA,"pair_id":_sha(source["frame_id"]+"\0"+target["frame_id"]),
                      "split":target["split"],"clip_id":target["clip_id"],"shot_id":shot,
                      "source_frame_id":source["frame_id"],"target_frame_id":target["frame_id"],
                      "source_rgb_path":source["rgb_path"],"target_rgb_path":target["rgb_path"],
                      "source_pose_path":source["pose_path"],"target_pose_path":target["pose_path"],
                      "source_loss_mask":source["loss_mask"],"target_loss_mask":target["loss_mask"],
                      **distances,"selection_reason":reasons,"distance":score,"time_gap_sec":gap}
                candidates.append((pair,source["quality"]["strict_subset"] and target["quality"]["strict_subset"]))
            candidates.sort(key=lambda item:(-item[0]["distance"],_sha(f"{seed}:{item[0]['pair_id']}")))
            yield from candidates[:cfg["max_sources_per_target"]]


def finalize_v2(records_root,out_root,quality_gate_audit,seed=20261026,frozen_splits=None,*,
                ratios=(.8,.1,.1),duplicate_links=(),max_sources_per_target=4,source_candidate_budget=32,
                min_time_gap_sec=.25,min_pose_distance=.06,min_hand_distance=.10,min_face_distance=.06,
                confidence_threshold=.3,defer_unapproved_strata=False):
    """按clip两遍读取，自动门+已批准分层审核；不要求每帧visual pass。返回summary。

    主集已声明main_pass但质量/监督字段非法时拒绝；main_pass=False候选只计拒绝数。
    strict/下的帧和pair使用主集相同路径与split，无任何媒体复制、删除或移动。
    """
    audit=_load(quality_gate_audit) if isinstance(quality_gate_audit,(str,Path)) else quality_gate_audit
    _audit_valid(audit); _dump(audit)
    if not isinstance(defer_unapproved_strata,bool): raise ValueError("defer_unapproved_strata must be boolean")
    duplicate_links=list(duplicate_links)
    ratios=tuple(ratios)
    if len(ratios)!=3 or any(not _number(v) or v<0 for v in ratios) or not math.isclose(sum(ratios),1): raise ValueError("invalid ratios")
    cfg={"max_sources_per_target":max_sources_per_target,"source_candidate_budget":source_candidate_budget,
         "min_time_gap_sec":min_time_gap_sec,"min_pose_distance":min_pose_distance,"min_hand_distance":min_hand_distance,
         "min_face_distance":min_face_distance,"confidence_threshold":confidence_threshold}
    for key in ("max_sources_per_target","source_candidate_budget"):
        if isinstance(cfg[key],bool) or not isinstance(cfg[key],int) or cfg[key]<1: raise ValueError(f"invalid {key}")
    if max_sources_per_target>4 or source_candidate_budget<max_sources_per_target or source_candidate_budget>128:
        raise ValueError("at most 4 sources per target; candidate budget must cover sources and be <=128")
    if any(not _number(v) or v<=0 for k,v in cfg.items() if k not in ("max_sources_per_target","source_candidate_budget")): raise ValueError("invalid pair threshold")
    frozen=_freeze(frozen_splits)
    record_dir=Path(records_root)
    if (record_dir/"records").is_dir(): record_dir=record_dir/"records"
    paths=sorted(record_dir.glob("*.json"))
    if not paths: raise ValueError("records_root contains no per-clip JSON records")
    uf=_UF(); video_owner={}; rgb_owner={}; clip_counts=Counter(); frame_ids=set(); files=[]; rejected=0; deferred=Counter()
    for path in paths:
        record=_load(path); values=record["frames"]
        seen_clip=None
        for row in values:
            if row.get("quality",{}).get("main_pass") is False: rejected+=1; continue
            _validate(row,audit,require_approved=not defer_unapproved_strata)
            clip=row["clip_id"]
            if seen_clip is not None and seen_clip!=clip: raise ValueError("one record must contain one source clip")
            seen_clip=clip
            if record.get("clip_id",clip)!=clip: raise ValueError("record clip_id differs from frame")
            if row["frame_id"] in frame_ids: raise ValueError("duplicate frame_id")
            frame_ids.add(row["frame_id"])
            if not _approved(audit,row["quality"]["audit_stratum"]):
                deferred[row["quality"]["audit_stratum"]]+=1
                continue
            clip_counts[clip]+=1; uf.find(clip)
            for field,owners in (("source_video_sha256",video_owner),("rgb_sha256",rgb_owner)):
                uf.union(clip,owners.setdefault(row[field],clip))
        files.append((path,_file_sha(path)))
    for a,b in duplicate_links:
        if a not in clip_counts or b not in clip_counts: raise ValueError("duplicate_links references unknown clips")
        uf.union(a,b)
    members=defaultdict(list)
    for clip in clip_counts: members[uf.find(clip)].append(clip)
    groups=[]
    for clips in members.values():
        clips=sorted(clips); freezes=sorted({s for c in clips for s in frozen.get(c,[])})
        groups.append({"group_id":_sha("\0".join(clips)),"clip_ids":clips,"frame_count":sum(clip_counts[c] for c in clips),
                       "frozen_splits":freezes,"split":"quarantine" if len(freezes)>1 else freezes[0] if freezes else None})
    groups.sort(key=lambda g:g["group_id"]); _assign(groups,seed,ratios)
    by_clip={c:g for g in groups for c in g["clip_ids"]}
    root=Path(out_root)
    names=[f"{prefix}manifests/{s}.jsonl" for prefix in ("","strict/") for s in SPLITS]
    names += [f"{prefix}pairs_{s}.jsonl" for prefix in ("","strict/") for s in SPLITS]
    names += ["split_registry.json","quality_gate_audit.json","summary.json","deferred_frames.jsonl"]
    for name in names:
        if (root/name).exists() or (root/name).is_symlink(): raise FileExistsError(root/name)
    staging=root/".metadata_staging"; staging.mkdir(parents=True,exist_ok=True)
    if staging.stat().st_dev!=root.stat().st_dev: raise ValueError("staging must share output filesystem")
    staged={name:staging/(uuid.uuid4().hex+"_"+Path(name).name) for name in names}
    counts={prefix:{s:{"frames":0,"pairs":0} for s in SPLITS} for prefix in ("main","strict")}
    strict_clips={s:set() for s in SPLITS}; hand_status_counts={name:Counter() for name in ("hand_a","hand_b")}; strata_counts=Counter()
    with ExitStack() as stack:
        handles={name:stack.enter_context(path.open("x",encoding="utf-8",newline="\n")) for name,path in staged.items()}
        for path,digest in files:
            if _file_sha(path)!=digest: raise ValueError("source record changed during export")
            values=[row for row in _load(path)["frames"] if row.get("quality",{}).get("main_pass") is True]
            rows=[]
            for row in values:
                _validate(row,audit,require_approved=not defer_unapproved_strata)
                if not _approved(audit,row["quality"]["audit_stratum"]):
                    handles["deferred_frames.jsonl"].write(_dump({**row,"schema":SCHEMA,"deferred_reason":"stratum_not_approved"})+"\n")
                    continue
                group=by_clip[row["clip_id"]]
                if group["split"]=="quarantine": continue
                row={**row,"schema":SCHEMA,"split":group["split"],"group_id":group["group_id"],
                     "keypoint_visibility_policy":VISIBILITY_POLICY,"hand_body_wrist_indices":{"hand_a":4,"hand_b":7}}
                rows.append(row); split=row["split"]
                strata_counts[row["quality"]["audit_stratum"]]+=1
                for name in hand_status_counts: hand_status_counts[name][row[name+"_status"]]+=1
                handles[f"manifests/{split}.jsonl"].write(_dump(row)+"\n"); counts["main"][split]["frames"]+=1
                if row["quality"]["strict_subset"]:
                    strict_clips[split].add(row["clip_id"])
                    handles[f"strict/manifests/{split}.jsonl"].write(_dump(row)+"\n"); counts["strict"][split]["frames"]+=1
            for pair,strict in _pairs(rows,cfg,seed):
                split=pair["split"]; handles[f"pairs_{split}.jsonl"].write(_dump(pair)+"\n"); counts["main"][split]["pairs"]+=1
                if strict:
                    handles[f"strict/pairs_{split}.jsonl"].write(_dump(pair)+"\n"); counts["strict"][split]["pairs"]+=1
        registry={"schema":SCHEMA,"split_protocol":"video","seed":seed,"ratios":list(ratios),"frozen_splits":frozen,
                  "duplicate_links":list(duplicate_links),"groups":groups,"conflicts":[g for g in groups if g["split"]=="quarantine"]}
        audit_text=_dump(audit)+"\n"
        summary={"schema":SCHEMA,"split_protocol":"video","seed":seed,"ratios":list(ratios),"frozen_splits":frozen,
                 "defer_unapproved_strata":defer_unapproved_strata,"deferred_frames":sum(deferred.values()),"deferred_by_stratum":dict(deferred),
                 "input_main_frames":len(frame_ids),"skipped_non_main_frames":rejected,
                 "input_main_clips":len(clip_counts),"source_records_read":len(files),
                 "split_clip_counts":{s:sum(g["split"]==s for c,g in by_clip.items()) for s in SPLITS},
                 "split_group_counts":{s:sum(g["split"]==s for g in groups) for s in SPLITS},
                 "strict_clip_counts":{s:len(strict_clips[s]) for s in SPLITS},
                 "hand_status_counts":{name:dict(counter) for name,counter in hand_status_counts.items()},"audit_stratum_counts":dict(strata_counts),
                 "quarantined_frames":sum(g["frame_count"] for g in groups if g["split"]=="quarantine"),
                 "splits":counts["main"],"strict_splits":counts["strict"],"pair_config":cfg,
                 "quality_gate_id":audit["gate_id"],"gate_config_sha256":audit["gate_config_sha256"],
                 "quality_gate_audit_sha256":_sha(audit_text),"quality_policy":"calibrated_auto_with_stratified_audit",
                 "keypoint_visibility_policy":VISIBILITY_POLICY,"image_loss_policy":"full_image_visible_blurry_hand_rejected",
                 "loss_mask_scope":"regional_auxiliary_supervision","same_person_may_cross_splits":True,
                 "cross_identity_independence_verified":False,"conditions":{"rgb":True,"dwpose134_2d":True,"smplx":False}}
        for name,text in (("quality_gate_audit.json",audit_text),("split_registry.json",_dump(registry)+"\n"),("summary.json",_dump(summary)+"\n")):
            handles[name].write(text)
        for handle in handles.values(): handle.flush(); os.fsync(handle.fileno())
    for name in names:
        (root/name).parent.mkdir(parents=True,exist_ok=True); os.link(staged[name],root/name)
    return summary


def _png_hw(path):
    data=Path(path).read_bytes()
    if data[:8]!=b"\x89PNG\r\n\x1a\n": raise ValueError("invalid PNG signature")
    offset=8; header=None; compressed=[]; ended=False
    while offset<len(data):
        if offset+12>len(data): raise ValueError("truncated PNG")
        size=struct.unpack(">I",data[offset:offset+4])[0]; kind=data[offset+4:offset+8]; body=data[offset+8:offset+8+size]
        if offset+size+12>len(data) or zlib.crc32(kind+body)!=struct.unpack(">I",data[offset+8+size:offset+12+size])[0]: raise ValueError("PNG CRC/truncation")
        offset+=size+12
        if header is None and kind!=b"IHDR": raise ValueError("PNG must start with IHDR")
        if kind==b"IHDR":
            if header is not None or size!=13: raise ValueError("invalid PNG IHDR")
            header=struct.unpack(">IIBBBBB",body)
        elif kind==b"IDAT": compressed.append(body)
        elif kind==b"IEND":
            if size or offset!=len(data): raise ValueError("invalid PNG IEND")
            ended=True; break
    if not header or not ended or not compressed: raise ValueError("incomplete PNG")
    w,h,depth,color,compression,filtering,interlace=header
    if color not in (0,2,4,6) or depth not in (8,16) or w<=0 or h<=0 or compression or filtering or interlace:
        raise ValueError("PNG requires noninterlaced 8/16-bit grayscale/RGB(A)")
    stride=w*{0:1,2:3,4:2,6:4}[color]*(depth//8)+1
    decoder=zlib.decompressobj(); raw=decoder.decompress(b"".join(compressed),stride*h+1)
    if len(raw)!=stride*h or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail or any(raw[i]>4 for i in range(0,len(raw),stride)):
        raise ValueError("PNG pixel decoding failed")
    return [h,w]


def verify_v2(root,check_hashes=True):
    """流式复核主集/严格子集、姿态监督、图片、审核证据及有界pairs；不写verification。"""
    root=Path(root); errors=[]; counts={p:{s:{"frames":0,"pairs":0} for s in SPLITS} for p in ("main","strict")}
    try:
        summary=_load(root/"summary.json"); registry=_load(root/"split_registry.json"); audit=_load(root/"quality_gate_audit.json")
        _audit_valid(audit)
        defer_unapproved=summary.get("defer_unapproved_strata",False)
        if not isinstance(defer_unapproved,bool): raise ValueError("invalid defer_unapproved_strata flag")
        if summary.get("schema")!=SCHEMA or registry.get("schema")!=SCHEMA: raise ValueError("wrong V2 schema")
        if summary.get("split_protocol")!="video" or registry.get("split_protocol")!="video": raise ValueError("VIDEO protocol required")
        if summary.get("same_person_may_cross_splits") is not True or summary.get("cross_identity_independence_verified") is not False:
            raise ValueError("invalid cross-identity independence statement")
        if _file_sha(root/"quality_gate_audit.json")!=summary["quality_gate_audit_sha256"]: errors.append("quality gate audit SHA256 mismatch")
        if summary["quality_gate_id"]!=audit["gate_id"] or summary["gate_config_sha256"]!=audit["gate_config_sha256"]: errors.append("gate reference mismatch")
        if summary["frozen_splits"]!=registry["frozen_splits"]: errors.append("frozen registry/summary mismatch")
        frozen=registry["frozen_splits"]
        if any(split not in frozen.get(c,[]) for c,split in CHAMP.items()): errors.append("CHAMP frozen table changed")
        groups=registry["groups"]; by_group={g["group_id"]:g for g in groups}; cfg=summary["pair_config"]
        if len(by_group)!=len(groups): errors.append("duplicate registry group IDs")
        for g in groups:
            expected=sorted({s for c in g["clip_ids"] for s in frozen.get(c,[])})
            if expected!=g["frozen_splits"] or (len(expected)>1 and g["split"]!="quarantine") or (len(expected)==1 and g["split"]!=expected[0]): errors.append("frozen assignment conflict")
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        return {"passed":False,"ok":False,"errors":[f"V2 metadata: {exc}"],"counts":counts}
    refs={}; owners={k:{} for k in ("clip_id","source_video_sha256","rgb_sha256")}; group_counts=Counter(); expected_strict=set(); seen_strict=set()
    status_counts={name:Counter() for name in ("hand_a","hand_b")}; stratum_counts=Counter()
    def resolve(path): return Path(path) if Path(path).is_absolute() else root/path
    try:
        for split in SPLITS:
            manifest_path=root/f"manifests/{split}.jsonl"
            for position,row in _indexed_lines(manifest_path):
                counts["main"][split]["frames"]+=1; fid=row.get("frame_id","unknown")
                try:
                    _validate(row,audit)
                    if row.get("schema")!=SCHEMA or row.get("split")!=split or fid in refs: raise ValueError("frame schema/split/duplicate mismatch")
                    group=by_group[row["group_id"]]
                    if group["split"]!=split or row["clip_id"] not in group["clip_ids"]: raise ValueError("group membership mismatch")
                    group_counts[group["group_id"]]+=1
                    for key,seen in owners.items():
                        if row[key] in seen and seen[row[key]]!=split: errors.append(f"{key} leaks across splits")
                        seen[row[key]]=split
                    if _png_hw(resolve(row["rgb_path"]))!=row["original_hw"]: raise ValueError("PNG original dimensions mismatch")
                    if check_hashes and _file_sha(resolve(row["rgb_path"]))!=row["rgb_sha256"]: raise ValueError("RGB SHA256 mismatch")
                    pose=_load(resolve(row["pose_path"]))
                    for key in POSE_FIELDS:
                        if pose.get(key)!=row[key]: raise ValueError(f"pose JSON {key} mismatch")
                    for key in ("hand_raw_pose_usable","hand_landmarks21","hand_landmarks_source"):
                        if key in pose and pose[key]!=row.get(key): raise ValueError(f"pose JSON {key} mismatch")
                    _validate({**row,**{key:pose[key] for key in POSE_FIELDS}},audit)
                    lite={k:row[k] for k in ("frame_id","clip_id","split","shot_id","rgb_path","rgb_sha256","pose_path","timestamp_sec","loss_mask","face_usable","hand_a_usable","hand_b_usable")}
                    lite["row_hash"]=_sha(_dump(row)); lite["strict"]=row["quality"]["strict_subset"]
                    lite["manifest_location"]=(str(manifest_path),position)
                    refs[fid]=lite
                    for name in status_counts: status_counts[name][row[name+"_status"]]+=1
                    stratum_counts[row["quality"]["audit_stratum"]]+=1
                    if lite["strict"]: expected_strict.add(fid)
                except (OSError,ValueError,KeyError,TypeError,AttributeError,zlib.error) as exc: errors.append(f"frame {fid}: {exc}")
            for row in _lines(root/f"strict/manifests/{split}.jsonl"):
                counts["strict"][split]["frames"]+=1; fid=row.get("frame_id")
                if fid in seen_strict or fid not in expected_strict or refs.get(fid,{}).get("split")!=split or refs.get(fid,{}).get("row_hash")!=_sha(_dump(row)):
                    errors.append("strict frame is not an identical main-set strict member")
                seen_strict.add(fid)
        if expected_strict!=seen_strict: errors.append("strict frame subset is incomplete")
        deferred_ids=set(); deferred_counts=Counter()
        deferred_path=root/"deferred_frames.jsonl"
        if deferred_path.exists():
            for row in _lines(deferred_path):
                try:
                    _validate(row,audit,require_approved=False)
                    fid=row["frame_id"]; stratum=row["quality"]["audit_stratum"]
                    if not defer_unapproved or row.get("schema")!=SCHEMA or row.get("deferred_reason")!="stratum_not_approved":
                        raise ValueError("invalid deferred frame policy/schema/reason")
                    if _approved(audit,stratum): raise ValueError("approved frame incorrectly placed in deferred records")
                    if fid in refs or fid in deferred_ids: raise ValueError("deferred frame duplicates a published/deferred frame")
                    deferred_ids.add(fid); deferred_counts[stratum]+=1
                except (ValueError,KeyError,TypeError,AttributeError) as exc: errors.append(f"deferred frame: {exc}")
        elif defer_unapproved or "deferred_frames" in summary:
            errors.append("deferred_frames.jsonl is missing")
        if len(deferred_ids)!=summary.get("deferred_frames",0) or dict(deferred_counts)!=summary.get("deferred_by_stratum",{}):
            errors.append("summary/deferred records count mismatch")
        for g in groups:
            if g["split"]!="quarantine" and group_counts[g["group_id"]]!=g["frame_count"]: errors.append("registry frame count mismatch")
        for a,b in registry.get("duplicate_links",[]):
            if a in owners["clip_id"] and b in owners["clip_id"] and owners["clip_id"][a]!=owners["clip_id"][b]: errors.append("true duplicate link crosses splits")
        @lru_cache(maxsize=128)
        def geometry(fid):
            path,position=refs[fid]["manifest_location"]
            with Path(path).open(encoding="utf-8") as handle:
                handle.seek(position); row=json.loads(handle.readline(),parse_constant=_constant)
            return row
        main_pairs={}; strict_pair_ids=set(); actual_strict_ids=set(); targets=Counter()
        for split in SPLITS:
            for pair in _lines(root/f"pairs_{split}.jsonl"):
                counts["main"][split]["pairs"]+=1
                try:
                    sid,tid=pair["source_frame_id"],pair["target_frame_id"]; a,b=geometry(sid),geometry(tid)
                    if sid==tid or a["rgb_sha256"]==b["rgb_sha256"] or any(r["split"]!=split for r in (a,b)) or a["clip_id"]!=b["clip_id"] or a["shot_id"]!=b["shot_id"]:
                        raise ValueError("pair self/content/split/clip/shot violation")
                    if pair.get("schema")!=SCHEMA or pair.get("split")!=split or pair.get("clip_id")!=b["clip_id"] or pair.get("shot_id")!=b["shot_id"]:
                        raise ValueError("pair metadata mismatch")
                    for prefix,row in (("source",a),("target",b)):
                        for suffix,key in (("rgb_path","rgb_path"),("pose_path","pose_path"),("loss_mask","loss_mask")):
                            if pair[prefix+"_"+suffix]!=row[key]: raise ValueError("pair paths/loss_mask mismatch")
                    gap=abs(a["timestamp_sec"]-b["timestamp_sec"])
                    if gap+1e-9<cfg["min_time_gap_sec"] or not math.isclose(gap,pair["time_gap_sec"],abs_tol=1e-9): raise ValueError("pair temporal gap mismatch")
                    distances,reasons,score=_motion(a,b,cfg)
                    if not reasons or pair["selection_reason"]!=reasons: raise ValueError("pair selection reasons invalid")
                    for key,value in {**distances,"distance":score}.items():
                        actual=pair[key]
                        if (value is None and actual is not None) or (value is not None and (not _number(actual) or not math.isclose(value,actual,abs_tol=1e-9))): raise ValueError(f"pair {key} mismatch")
                    pid=_sha(sid+"\0"+tid)
                    if pair["pair_id"]!=pid or pid in main_pairs: raise ValueError("pair ID/duplicate mismatch")
                    targets[tid]+=1
                    if targets[tid]>cfg["max_sources_per_target"] or targets[tid]>4: raise ValueError("too many sources per target")
                    main_pairs[pid]=_sha(_dump(pair))
                    if refs[sid]["strict"] and refs[tid]["strict"]: strict_pair_ids.add(pid)
                except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc: errors.append(f"pair: {exc}")
            for pair in _lines(root/f"strict/pairs_{split}.jsonl"):
                counts["strict"][split]["pairs"]+=1; pid=pair.get("pair_id")
                if pid in actual_strict_ids or pid not in strict_pair_ids or pair.get("split")!=split or main_pairs.get(pid)!=_sha(_dump(pair)):
                    errors.append("strict pair is not an identical strict main pair")
                actual_strict_ids.add(pid)
        if strict_pair_ids!=actual_strict_ids: errors.append("strict pair subset is incomplete")
        if counts["main"]!=summary["splits"] or counts["strict"]!=summary["strict_splits"]: errors.append("summary counts mismatch")
        actual_clips={s:sum(value==s for value in owners["clip_id"].values()) for s in SPLITS}
        actual_groups={s:sum(g["split"]==s for g in groups) for s in SPLITS}
        actual_strict_clips={s:len({refs[fid]["clip_id"] for fid in expected_strict if refs[fid]["split"]==s}) for s in SPLITS}
        if actual_clips!=summary["split_clip_counts"] or actual_groups!=summary["split_group_counts"] or actual_strict_clips!=summary["strict_clip_counts"]:
            errors.append("summary clip/group counts mismatch")
        if {name:dict(value) for name,value in status_counts.items()}!=summary["hand_status_counts"] or dict(stratum_counts)!=summary["audit_stratum_counts"]:
            errors.append("summary quality status/stratum counts mismatch")
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc: errors.append(f"V2 manifest verification: {exc}")
    return {"schema":SCHEMA,"passed":not errors,"ok":not errors,"errors":errors,"counts":counts,"check_hashes":bool(check_hashes)}
