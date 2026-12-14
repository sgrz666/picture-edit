"""Build a self-contained native resolution review of one frozen pair, without remote calls."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from PIL import Image

def read(path):
    return json.loads(path.read_bytes())

def image(path,digest=None):
    raw=path.read_bytes()
    if digest and hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError(f"Wrong image {path}")
    return "data:image/png;base64,"+base64.b64encode(raw).decode()

def collect(root,review):
    catalog=read(root/"catalog/manifest.json")
    group,=catalog["groups"]
    result=read(review/"result.json")
    roll=read(root/"rollout/run.json")
    folder=review/"group"
    credit=read(folder/"credit.json")
    judge=folder/"judge_results"
    reward=read(judge/"reward.json")
    metrics=read(judge/"metrics.json")
    mapping=read(folder/"private/candidate_mapping.json")["mapping"]
    order=reward["ordered_anonymous_ids"]
    by_id={c["candidate_id"]:c for c in read(judge/"expected_scores.json")["candidates"]}
    if (result["optimizer_steps"]!=0 or result["manifest_sha256"]!=catalog["manifest_sha256"]
        or result["policy"]!=roll["policy_version"] or result["policy"]!=credit["policy_version"]
        or result["policy"]!=metrics["policy_version"] or len(order)!=8 or set(order)!=set(by_id)
        or metrics["status"]!="ok" or metrics["required_files_read_count"]!=18
        or hashlib.sha256((root/"rollout/run.json").read_bytes()).hexdigest()!=result["rollout_sha256"]):
        raise ValueError("Unverified group")
    candidates=[]
    for i,cid in enumerate(order):
        item=mapping[cid]
        entry=roll["rollouts"][i]
        source=root/"rollout"/f"{i:04d}"
        record=read(source/"rollout.json")
        if (item["true_index"]!=i or item["seed"]!=entry["seed"]
            or item["asset_sha256"]!=record.get("canvas_image",record["image"])["sha256"]
            or record["policy_version"]!=result["policy"] or record["condition"]!=roll["condition"]):
            raise ValueError("Invalid anonymous mapping")
        with Image.open(source/"image.png") as candidate:
            if candidate.size[::-1]!=tuple(roll["output_hw"]):
                raise ValueError("Unexpected export size")
        candidates.append(
            dict(
                **by_id[cid],
                seed=entry["seed"],
                image=image(source / "image.png", entry["image_sha256"]),
                rewards=reward["global_rewards"][i],
                global_adv=result["global_advantages"][0][i],
                adv=reward["advantage"][i],
                eligible=credit["candidates"][i]["region_eligibility"],
            )
        )
    rankings_dims = read(judge / "rankings.json")["dimensions"]
    startup_stderr = root / "review01/group/judge_results/stderr.log"
    severe_panel = judge / "severe_defects.png"
    return dict(
        candidates=candidates,
        order=rankings_dims["overall"]["rank_groups"],
        rankings=rankings_dims,
        group=group["group_id"],
        model=metrics["model"],
        prompt=group["prompt"],
        source=image(root / "catalog/source.png", group["source"]["sha256"]),
        pose=image(root / "catalog/pose.png", group["pose"]["sha256"]),
        prev=read(root / "previous_floors.json"),
        floors=reward["floor_sensitivity"],
        metrics=metrics,
        names=reward["region_ids"],
        content=roll["output_hw"],
        canvas=roll["target_canvas"]["canvas_hw"],
        rect=roll["target_canvas"]["valid_rect"],
        replay=roll["max_first_replay_abs_ratio_minus_one"],
        peak=roll["peak_allocated_cuda_bytes"],
        policy=result["policy"],
        parent=roll["lora"]["init_sha256"],
        manifest_sha=catalog["manifest_sha256"],
        rollout_sha=result["rollout_sha256"],
        optimizer_steps=result["optimizer_steps"],
        heatmap=image(folder / "advantage.png"),
        severe_panel=image(severe_panel) if severe_panel.exists() else None,
        startup=read(root / "review01/group/judge_results/metrics.json"),
        startup_err=startup_stderr.read_text(encoding="utf-8").strip() if startup_stderr.exists() else "",
        duration=read(root / "timing.json")["rollout_seconds"],
    )

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=collect(a.root,a.review)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    template=Path(__file__).with_name("pair_review.html").read_text(encoding="utf8")
    with a.output.open("x",encoding="utf8") as f:
        f.write(template.replace("__DATA__",payload))
