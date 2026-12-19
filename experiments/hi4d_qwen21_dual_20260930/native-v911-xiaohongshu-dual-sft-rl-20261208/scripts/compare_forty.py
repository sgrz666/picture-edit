"""Compare by original seed. Anonymous IDs depend on image SHA and can change."""
import hashlib
import json
import statistics
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group(raw, judged):
    result = read(judged / "result.json")
    event = read(raw / "rollout.json")
    assert result["rollout_sha256"] == sha(raw / "rollout.json")
    target, = event["groups"]
    folder = judged / "group"
    report = folder / "judge_results"
    metrics = read(report / "metrics.json")
    assert metrics["status"] == "ok" and metrics["required_files_read_count"] == metrics["required_files_expected_count"]
    assert result["policy"] == metrics["policy_version"] == read(raw / "manifest.json")["policy"]["sha256"]
    mapping = read(folder / "private/candidate_mapping.json")["mapping"]
    reward = read(report / "reward.json")
    rows = {}
    for item in read(report / "evidence.json")["candidates"]:
        i, cid = item["true_index"], item["candidate_id"]
        c = target["candidates"][i]
        seed = c["seed"]
        assert seed == mapping[cid]["seed"] and i == mapping[cid]["true_index"]
        assert reward["ordered_anonymous_ids"][i] == cid and seed not in rows
        assert mapping[cid]["asset_sha256"] == sha(raw / f"00-{i:02d}.png")
        scores = reward["global_rewards"][i]
        rows[seed] = dict(index=i, cid=cid, score=item["overall_expected_score"],
                          severe=item["anatomy_diagnosis"]["severe_anatomy_defect"],
                          finding=item["anatomy_diagnosis"]["summary"], sigma=c["sigma"], next_sigma=c["next_sigma"],
                          **{k: scores[k] for k in ("pose","identity","person_count","judge_face","judge_hand","background")})
    assert len(rows) == 8
    protocol = {k: metrics[k] for k in ("policy_version", "model", "reasoning_effort", "cli_sha256","protocol_version")}
    cfg = read(judged / "config.json")
    steps = cfg["rl"].pop("steps")
    cfg["judge"].pop("cache_root")
    return rows, steps, (target["condition_sha256"], protocol, cfg)


def compare(base, experiment):
    old, a, first = group(base / "v3", base / "semantic3")
    new, b, second = group(experiment / "val40", experiment / "val-gemini")
    if (a,b) != (10,40) or first != second or old.keys() != new.keys():
        raise ValueError("Unpaired inputs, policies, seeds or scoring protocols")
    rows = [dict(seed=str(s), ten=x, forty=new[s], delta=round(new[s]["score"]-x["score"], 6)) for s,x in old.items()]
    stats = {}
    for name in ("score","severe","pose","identity","person_count","judge_face","judge_hand","background"):
        valid = [r for r in rows if all(r[k][name] is not None for k in ("ten","forty"))]
        stats[name] = dict(n=len(valid), **{k: statistics.mean(r[k][name] for r in valid) if valid else None
                                           for k in ("ten","forty")})
    return dict(condition_sha256=first[0], protocol=first[1], stats=stats, rows=rows,
                wins=sum(r["delta"]>0 for r in rows), ties=sum(r["delta"]==0 for r in rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    root = Path(sys.argv[1])
    output = compare(Path.cwd(), root)
    with (root / "comparison.json").open("x") as f:
        json.dump(output, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(output["stats"], output["wins"], output["ties"])
