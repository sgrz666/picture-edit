"""Read-only comparison of historical hand judgements. Never sends images to a model."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import runpy
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path


EXP = Path(__file__).resolve().parents[2] / "experiments"
V2 = "双人RL奖励机制V2六组离线评分实验-20261222"
V3 = "双人纯视觉质量评分与指缝奖励V3离线实验-20261224"
BENCH = "双人手脸畸形检测与身份保持离线对照-20261225"
REMOTE = "/data/shangguanrz/pic-edit-experiments/RL"
TASKS = ["T1_double_v_1345", "T2_open_palm_bouquet_164", "T3_crossed_arms_occl_180",
         "T4_grip_shoulder_wrap_089", "T5_point_fist_palm_325"]
POS = {"narrow_adhesion", "fused_fingers"}
NEG = {"normal_closed_fingers", "natural_separated"}
UNKNOWN = "unassessable_occluded"
ARM_DATA = f"{V2}/evaluation/full_fusion_and_arm_data.json"
V2_REF = f"{V2}/data/blind_visual_reference.json"
MAPPING = f"{BENCH}/private/anon_mapping.json"
ARMS = {
    "1_纯视觉局部异常_HADM-L": "ebaeb209f52ecb1b95ead930aa5670133816e40fdd3a811284788b01cd1cf235",
    "3_手脸分类_MagicAssessor": "f1454ce3005fbb9783deb8d9f54f829e7b31979fe40a058577345902cd95e418",
    "4_缺陷框_SDG-GRPO": "49beca15c8c74cb690f60e912cbcc7f834d08e130c119f24d28866d5ef5bd5b5",
    "5_缺陷框_SDG-SFT": "ec3a39cb78accb43671030cebec9bc8f674eaddd5d7ff2795d43faab79c9eb35",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def pinned(data, sha):
    require(hashlib.sha256(data).hexdigest() == sha, "Archive SHA mismatch: " + sha)
    return data


def archive(name):
    return f"{BENCH}/output/20261225/{name}/predictions.jsonl"


def ssh_read(command):
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "sg", f"cd {REMOTE} && {command}"],
                                   timeout=90)


def remote_records():
    # Fixed archive paths. Parse regular files in memory, never extract a tar to disk.
    pins = {
        ARM_DATA: "cc16c8d70ad8026d06daadc8b295f4a5cf22ff4a9c898ff31f5366b9e3cd8b98",
        V2_REF: "29619c3c00785741acbf871eca1065f50cb05a1bae3104b58889192a9fbc3bd5",
        MAPPING: "1f789cce8818395085a81a53c1253dc433f13a593cf8c5b0ea2a638cc1366cea",
        **{archive(a): digest for a, digest in ARMS.items()},
    }
    stream = ssh_read("tar -czf - -- " + " ".join(pins))
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:gz") as tar:
        data = {path: pinned(tar.extractfile(path).read(), digest) for path, digest in pins.items()}
    return data


def local_records():
    labels = (EXP / V3 / "data/v3_blind_visual_reference.json").read_bytes().replace(b"\r\n", b"\n")
    pinned(labels, "3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4")
    reference = {(task, *field.split("_", 1)): lab
                 for task, row in json.loads(labels)["tasks"].items()
                 for field, lab in row["finger_separation"].items()}
    require(len(reference) == 320 and set(reference.values()) == POS | NEG | {UNKNOWN}, "V3 cohort")
    report = json.loads((EXP / BENCH / "output/evaluation_summary_all_arms.json").read_text(encoding="utf8"))
    return reference, report


def saved_buckets(report, split):
    result = {}
    for arm, group in report["arms"].items():
        for mode in ("screening", "finger_diagnosis"):
            bucket = group["splits"][split]["hand_crop_" + mode]
            if not isinstance(bucket, dict):
                continue
            result[arm + "/" + mode] = {
                "tp": bucket["tp"], "fp": bucket["fp"], "positives": bucket["pos_total"],
                "negatives": bucket["neg_total"], "precision": bucket["precision"],
                "alerts_by_label": {k: [v["abnormal"], v["total"]] for k, v in bucket["by_gt_group"].items()},
            }
    return result


def common_inputs(mapping):
    # Check V2 whole images and individual hand files against V3's frozen input hashes.
    hashes = ssh_read(f"cd {V2}/dataset && sha256sum T*/candidates/C*/full.png T*/candidates/C*/rois/*_hand.png")
    images = {line[66:]: line[:64] for line in hashes.decode().splitlines()}
    linked = set()
    hands = {}
    for aid, rec in mapping.items():
        task, cid, slot = rec["task_id"], rec["candidate_id"], rec["region_id"]
        index = int(task[-3:]) - 1
        if not 0 <= index < 5 or rec["input_kind"] not in ("full", "hand"):
            continue
        file = "full.png"
        if rec["input_kind"] == "hand":
            roi = rec["roi_key"]
            require(roi[3:] == "cand_" + slot.replace(":", "_"), "Hand mapping changed")
            file = f"rois/{int(roi[:2])+1:02d}{roi[2:]}.png"
            hands[task, cid, slot] = aid
        path = f"{TASKS[index]}/candidates/{cid}/{file}"
        require(images[path] == rec["png_sha256"], f"Unmatched V2 input {path}")
        linked.add(path)
    require(len(hands) == 160 and len(linked) == len(images) == 200, "Expected 40 images and 160 hands")
    return hands


def compare(truth, flags):
    require(set(truth) == set(flags), "Incomplete predictions")
    counts = {name: Counter() for name in sorted(set(truth.values()))}
    for key, label in truth.items():
        value = flags[key]
        require(value is True or value is False or value is None, "Expected tri-state flag")
        counts[label][{True: "flagged", False: "clear", None: "unknown"}[value]] += 1
    tp = sum(counts[k]["flagged"] for k in POS)
    fp = sum(counts[k]["flagged"] for k in NEG)
    abstain = sum(counts[k]["unknown"] for k in POS | NEG)
    return dict(tp=tp, fp=fp, abstain_on_evaluable=abstain,
                precision=round(tp / (tp + fp), 4) if tp + fp else None, by_label=counts)


def shared_comparison(reference, report):
    # Use the original reviewed parser, including its historical text matching rules.
    parser = EXP / BENCH / "scripts/09_evaluate_all_arms.py"
    pinned(parser.read_bytes().replace(b"\r\n", b"\n"), report["script_sha256"])
    normalize = runpy.run_path(str(parser))["normalize_arm_item"]
    files = remote_records()
    mapping = json.loads(files[MAPPING])["by_anon_id"]
    common = common_inputs(mapping)
    truth = {key: reference[key] for key in common}
    arms = json.loads(files[ARM_DATA])["arms"]
    old = json.loads(files[V2_REF])
    out = {"labels": Counter(truth.values())}
    for code in ("B1", "B2", "C1", "C2"):
        fused, severe = {}, {}
        old_counts, old_categories, extra_alerts = Counter(), Counter(), Counter()
        for key in common:
            task, candidate, slot = key
            name = TASKS[int(task[-3:]) - 1]
            record = arms[code][name]["per_cand"][candidate][slot]
            fused[key] = record["diagnosis"]["fused_or_merged"]
            score = record["expected_score"]
            severe[key] = bool(record["is_severe"] or (score is not None and score <= 1))
            hand = old[name]["hands"][candidate + "_" + slot]
            old_label = hand["is_severe_deformity"]
            old_counts[("TP" if old_label else "FP") if severe[key] else ("FN" if old_label else "TN")] += 1
            if old_label:
                missing = hand["defect_type"] == "missing_finger"
                require(missing or hand["defect_type"] == "fused_fingers", "Unknown reference defect")
                detected = record["diagnosis"]["extra_or_missing_finger"] if missing else fused[key]
                old_categories[hand["defect_type"] + ("_flagged" if detected is True else "_missed")] += 1
            elif severe[key]:
                extra_alerts[truth[key]] += 1
        out[code] = dict(fusion_vs_v3=compare(truth, fused), severe_vs_v3=compare(truth, severe),
                         severe_vs_v2=old_counts, v2_positive_by_type=old_categories,
                         v2_severe_false_positives_by_v3_label=extra_alerts)
        if code == "C1":
            out["C1_fusion_by_task"] = {
                task: {lab: sum(fused[key] is True for key in truth if key[0] == task and truth[key] == lab)
                       for lab in sorted(POS | NEG | {UNKNOWN})} for task in sorted({k[0] for k in truth})
            }
    for name in ARMS:
        rows = [json.loads(line) for line in files[archive(name)].splitlines() if line.strip()]
        require(len(rows) == len(mapping) == len({r["anon_id"] for r in rows}), "Input count mismatch")
        results = {}
        for rec in rows:
            src = mapping[rec["anon_id"]]
            digest = "jpg_sha256" if rec["input_format"] == "jpeg" else "png_sha256"
            require(rec["input_sha256"] == src[digest] and not rec.get("parse_error"), name)
            if src["input_kind"] == "hand":
                key = src["task_id"], src["candidate_id"], src["region_id"]
                results[key] = normalize(name, rec, "hand", report["frozen_rules"])
        for flag, bucket in (("screen_status", "screening"), ("diag_status", "finger_diagnosis")):
            expected = report["arms"][name]["splits"]["full_80"]["hand_crop_" + bucket]
            if not isinstance(expected, dict):
                continue
            flags = {key: {"abnormal": True, "normal": False, "unassessable": None}[r[flag]]
                     for key, r in results.items()}
            check = compare(reference, flags)
            require((check["tp"], check["fp"]) == (expected["tp"], expected["fp"]), name + "/" + flag)
            out[name + "/" + bucket] = compare(truth, {key: flags[key] for key in truth})
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sg", action="store_true", help="Compare the shared 160 hand crops via read-only SSH")
    args = cli.parse_args()
    reference, summary = local_records()
    results = {s: saved_buckets(summary, s) for s in ("full_80", "non_pilot_excl_task009_56")}
    if args.sg:
        results["shared_160"] = shared_comparison(reference, summary)
    print(json.dumps(results, ensure_ascii=False, indent=2))
