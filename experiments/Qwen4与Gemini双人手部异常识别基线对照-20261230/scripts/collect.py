"""Score raw flags separately from RL protocol compliance. Read labels only after inference."""

import argparse
import json
import sys
from pathlib import Path

from jsonschema import Draft7Validator

from freeze import (
    CIDS,
    GROUPS,
    NEW,
    OLD,
    REVIEW_SHA,
    ROOT,
    SLOTS,
    V2,
    checked,
    protocol,
    require,
    save,
    sha,
)
from run import JOBS

SNAP = NEW / "snapshot"
checked(
    SNAP
    / "src/pose_control/qwen21_semantic_rl/judge/group_reward/response_validator.py",
    "726477dcf94393b4cc35e8f77d81b8fddf58ad6c2c00f672b2b041619f705517",
)
sys.path.insert(0, str(SNAP))
from src.pose_control.qwen21_semantic_rl.judge.group_reward.response_validator import (  # noqa: E402
    is_severe_region_row,
    validate_group_response,
)

PROTO = protocol()


def decode(p, job):
    result = json.loads(p.read_bytes())
    require(
        result["key"] == job["key"]
        and result["image_sha256"] == [t[2] for t in job["images"]],
        p,
    )
    info = {
        k: result[k]
        for k in ("request_sha256", "finish", "elapsed", "usage", "reasoning_chars")
    }
    info["response_sha256"] = sha(p.read_bytes())
    if result["finish"] != "stop":
        return {}, info
    try:
        obj = json.loads(result["content"])
    except (ValueError, TypeError):
        return {}, info
    return obj if isinstance(obj, dict) else {}, info


def region(row, group):
    diag = row if group else row["diagnosis"]
    err = diag["error_type"]
    exp = PROTO.expected_score_from_dist(row.get("score_distribution"))
    flag = is_severe_region_row(row) if group else PROTO.is_severe_v2(row)
    if exp is not None and exp <= 1:
        flag = True
    if group:
        fusion = err in ("fused_fingers", "merged_hands") if row["evaluable"] else None
    else:
        fusion = diag["fused_or_merged"]
    return dict(
        error=err,
        visibility=row["visibility"],
        severity=diag["severity"],
        severe=flag if flag or row["evaluable"] else None,
        fusion=fusion,
        count=(row.get("observation") or {}).get("extended_long_finger_count"),
        score=exp,
        evidence=row["evidence"],
    )


def unique_regions(rows, allowed):
    ids = [r["region_id"] for r in rows]
    require(
        len(ids) == len(set(ids)) and set(ids) == set(allowed),
        "ambiguous region binding",
    )
    return {r["region_id"]: r for r in rows}


def parse(job, obj, info):
    errors = []
    bad_schema = next(Draft7Validator(job["schema"]).iter_errors(obj), None)
    if bad_schema is not None:
        errors.append(
            "schema "
            + str(list(bad_schema.absolute_path))
            + " "
            + bad_schema.message[:180]
        )
    groups, singles, other = {}, {}, {}
    key = job["key"]
    if key.startswith("group_"):
        n = int(key.split("_")[1])
        m = json.loads(checked(Path(job["workspace"]) / "manifest.json", GROUPS[n][0]))
        try:
            check = validate_group_response(obj, m)
            require(check.valid, "group validator")
        except (KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
            errors.append("group " + str(exc)[:250])
        if not bad_schema and obj.get("group_id") == job["task"]:
            cands = obj["candidates"]
            if sorted(c["candidate_id"] for c in cands) == CIDS:
                for c in cands:
                    cid = c["candidate_id"]
                    try:
                        slots = unique_regions(
                            c["regions"],
                            [r["region_id"] for r in m["applicable_regions"]],
                        )
                        require(
                            all(
                                r["person_id"] + ":" + r["body_part"] == rid
                                for rid, r in slots.items()
                            ),
                            "binding",
                        )
                    except ValueError as exc:
                        errors.append(cid + " " + str(exc))
                        continue
                    groups[cid] = {
                        k: region(row, True)
                        for k, row in slots.items()
                        if k in SLOTS or k.endswith(":face")
                    }
                    other[cid] = dict(
                        person_count_correct=c["preservation"]["person_count_correct"],
                        body=c["anatomy_diagnosis"]["severe_anatomy_defect"],
                        summary=c["anatomy_diagnosis"]["summary"],
                    )
            else:
                errors.append("duplicate or missing candidate")
    elif key.startswith("single_"):
        # Keep the raw hand decision when the only defect is outside the
        # required hand fields (e.g. an extra key or invalid interaction).
        if (
            obj.get("task_id") == job["task"]
            and obj.get("candidate_id") == job["candidate"]
        ):
            _, issues = PROTO.validate_stage1_response(
                obj, task_id=job["task"], candidate_id=job["candidate"]
            )
            errors.extend(issues)
            try:
                hands = unique_regions(obj["hands"], SLOTS)
                schema = job["schema"]["properties"]["hands"]["items"]
                for k, v in hands.items():
                    required = {a: v[a] for a in schema["required"]}
                    if Draft7Validator(schema).is_valid(required):
                        singles[k] = region(v, False)
                body = obj.get("body_diagnosis", {})
                if Draft7Validator(
                    job["schema"]["properties"]["body_diagnosis"]
                ).is_valid(body):
                    other = dict(
                        body=body["severe_anatomy_defect"],
                        person_count_correct=body["person_count_correct"],
                        summary=body["summary"],
                    )
            except (KeyError, ValueError, TypeError) as exc:
                errors.append(str(exc))
    elif not bad_schema:
        other = obj
        if not obj["evidence"].strip():
            errors.append("empty visual evidence")
    return dict(
        info=info,
        valid=not errors,
        errors=errors,
        groups=groups,
        single=singles,
        other=other,
    )


def gemini(job):
    if job["key"].startswith("group_"):
        n = int(job["key"].split("_")[1])
        directory = Path(job["workspace"]).parent / "judge_results"
        p = directory / "response_validated.json"
        obj = json.loads(checked(p, GROUPS[n][1]))
        met = json.loads((directory / "metrics.json").read_bytes())
        require(
            met["status"] == "ok"
            and met["required_files_read_count"]
            == met["required_files_expected_count"]
            == 20
            and met["cli_version"] == "agy-1.5.30",
            p,
        )
        info = dict(elapsed=met["elapsed_s"], usage=met["total_usage"], read=20)
    else:
        p = V2 / "results/C1" / job["task"] / (job["candidate"] + "_run1.json")
        met = json.loads(p.read_bytes())
        require(
            met["status"] == "ok"
            and met["n_images"]
            == met["verified_read_images"]
            == met["expected_images"]
            == 13
            and met["arm"] == "C1"
            and met["task_id"] == job["task"]
            and met["candidate_id"] == job["candidate"],
            p,
        )
        obj = met["parsed"]
        info = dict(
            elapsed=met["elapsed_s"],
            usage=met["usage"],
            read=13,
            archived_valid=met["protocol_valid"],
            attempt=met["attempt"],
        )
    require(met["model"] == "gemini-helium-high", p)
    info["response_sha256"] = sha(p.read_bytes())
    return parse(job, obj, info)


def crosscheck(ref, archive):
    require(len(ref) == 80, "review length")
    for key, item in ref.items():
        task, c = key.split("/")
        n = int(task[-3:])
        if n > 5:
            continue
        for h in item["hands"]:
            g = archive[f"single_{n}_{c}"]["single"][h["slot"]]
            old = h["gem"]
            require(
                g["fusion"] is old["diagnosis"]["fused_or_merged"]
                and g["score"] == old["expected_score"]
                and bool(g["severe"])
                == bool(
                    old["is_severe"]
                    or (
                        old["expected_score"] is not None and old["expected_score"] <= 1
                    )
                ),
                (key, h["slot"]),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    p.add_argument("runs", nargs="*", type=Path)
    args = p.parse_args()
    old, new, files = {}, {}, {}
    for run in args.runs:
        settings = json.loads((run / "run.json").read_bytes())
        require(
            settings["model"]
            == json.loads((ROOT / "data/model.lock.json").read_bytes()),
            "mixed weights",
        )
        for key in settings["keys"]:
            require(key not in files, "duplicate job")
            files[key] = run / (key + ".json")
    for mode, digest in JOBS.items():
        for job in json.loads(checked(ROOT / "data" / (mode + ".json"), digest)):
            key = job["key"]
            if mode != "roi":
                old[key] = gemini(job)
            if args.runs:
                new[key] = parse(job, *decode(files[key], job))
    if args.runs:
        require(len(new) == len(files) == 366, "incomplete")
    crosscheck(json.loads(checked(OLD / "data/review.json", REVIEW_SHA)), old)
    for name, d in [("gemini", old), ("qwen", new)]:
        print(name, len(d), sum(r["valid"] for r in d.values()))
        print([(k, r["errors"][:2]) for k, r in d.items() if not r["valid"]][:8])
    save(args.destination, dict(gemini=old, qwen=new))


if __name__ == "__main__":
    main()
