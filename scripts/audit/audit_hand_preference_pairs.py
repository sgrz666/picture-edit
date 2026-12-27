"""Read-only V3 preference-pair audit. Output is for review, never a training manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "experiments"
REVIEW = ROOT / "双人手部形态与画质分项评测-20261227/data/review.json"
LABELS = ROOT / "双人纯视觉质量评分与指缝奖励V3离线实验-20261224/data/v3_blind_visual_reference.json"
BAD = {"narrow_adhesion", "fused_fingers"}
GOOD = {"natural_separated", "normal_closed_fingers"}
SLOTS = ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand")
STAGES = ("same_slot", "no_severe_body", "no_other_bad_gap", "other_labels_match", "normal_body_control")
# T1_double_v_1345, V2 extended_finger_count in SLOTS order. The original
# review index is local only. Keep the small numeric extract reproducible.
DOUBLE_V = {
    "C01": [2, 2, 2, 2], "C02": [2, 2, 2, 2], "C03": [2, 3, 3, 3], "C04": [2, 2, 1, 2],
    "C05": [2, 3, 2, 2], "C06": [2, 2, 2, 3], "C07": [2, 2, 2, 3], "C08": [3, 3, 2, 2],
}


def read_frozen(path, expected):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Archive changed: {path}")
    return json.loads(raw)


def load_images():
    labels = read_frozen(LABELS, "3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4")["tasks"]
    tasks = defaultdict(dict)
    for task, group in sorted(labels.items()):
        for candidate, body in sorted(group["whole_body"].items()):
            gaps = {s: group["finger_separation"][f"{candidate}_{s}"] for s in SLOTS}
            tasks[task][candidate] = dict(body=body, gaps=gaps)
    return tasks


def check_local_review(tasks):
    if not REVIEW.exists():
        return "index_unavailable_using_archived_labels_and_count_extract"
    review = read_frozen(REVIEW, "0bb566b886339cd4545d3ac445418c77a6cd6a108a79095c1fb7cc2f81f81d87")
    if len(review) != 80 or len({row["sha"] for row in review.values()}) != 80:
        raise ValueError("Expected 80 distinct image hashes in the review index")
    for name, row in sorted(review.items()):
        task, candidate = name.split("/")
        expected = tasks[task][candidate]
        hands = {hand["slot"]: hand for hand in row["hands"]}
        if (len(row["hands"]) != 4 or expected["gaps"] != {s: h["label"] for s, h in hands.items()}
                or row["body"] != expected["body"]):
            raise ValueError(f"Annotation mismatch: {name}")
        if task == "Task_001":
            counts = [hands[s]["v2"]["extended_finger_count"] for s in SLOTS]
            if counts != DOUBLE_V[candidate]:
                raise ValueError(f"V2 count mismatch: {name}")
    return "verified"


def max_disjoint(edges):
    """Exhaust all subsets of at most eight images, allowing no reuse in either role."""
    reachable = {frozenset()}
    for a, b in edges:
        reachable |= {used.union((a, b)) for used in reachable if a not in used and b not in used}
    return max(map(len, reachable)) // 2


def contact_probe():
    """Exercise Native RL scoring with numeric fixtures only, without any image or model."""
    import numpy as np

    sys.path.insert(0, str(ROOT.parent))
    from src.pose_control.qwen21_full.native_rl.rewards import PersonPose, RewardTarget, score_candidate
    from src.pose_control.qwen21_full.region_rewards import BODY17, LEFT21, RIGHT21

    def pose(person, finger_offset=0, arm_offset=0):
        hand, wrist, x, direction = (RIGHT21, 4, 760, 1) if person == 0 else (LEFT21, 7, 840, -1)
        xy = np.zeros((134, 2))
        valid = np.zeros(134, dtype=bool)
        valid[hand] = valid[wrist] = True
        xy[wrist] = xy[hand[0]] = (x + arm_offset, 600)
        d = np.arange(20)
        xy[hand[1:], 0] = x + arm_offset + direction * (10 * (d % 4 + 1) - finger_offset)
        xy[hand[1:], 1] = 600 + (d // 4 - 2) * 10
        box = np.array([200, 100, 830, 1100]) if person == 0 else np.array([770, 100, 1400, 1100])
        return PersonPose(xy[BODY17], valid[BODY17], box, xy, valid)

    target = RewardTarget((pose(0), pose(1)), (None, None), (1200, 1600), contacts=((7, 4, 80.),))
    cases = {"match": target.poses, "fingers_apart": (pose(0, 24), pose(1, 24)),
             "wrist_distance_plus_24": (pose(0), pose(1, arm_offset=24))}
    scores = {}
    for name, poses in cases.items():
        rewards, details = score_candidate(target, poses, (None, None))
        scores[name] = dict(contact=rewards["contact"], gesture=details["hands_gesture"])
    return scores


def audit(tasks, include_pairs=False):
    counts = {key: Counter() for key in STAGES}
    by_task = {}
    pairs = []
    for task, images in tasks.items():
        edges = []
        for a, b in permutations(images, 2):
            x, y = images[a], images[b]
            for s in SLOTS:
                if x["gaps"][s] not in BAD or y["gaps"][s] not in GOOD:
                    continue
                other = [k for k in SLOTS if k != s]
                eligible = (
                    True,
                    "confirmed_whole_body_deformity" not in (x["body"], y["body"]),
                    all(img["gaps"][k] not in BAD for img in (x, y) for k in other),
                    all(x["gaps"][k] == y["gaps"][k] for k in other),
                    y["body"] == "normal_body",
                )
                for stage, passed in zip(STAGES, eligible):
                    if not passed:
                        break
                    counts[stage][x["gaps"][s]] += 1
                else:
                    edges.append((a, b))
                    pairs.append(dict(task=task, slot=s, affected=a, control=b, gap=x["gaps"][s]))
        if edges:
            by_task[task] = dict(comparisons=len(edges), max_disjoint=max_disjoint(edges))

    v_pairs = [p for p in pairs if p["task"] == "Task_001"]
    bouquet = [c for c, img in tasks["Task_002"].items() if all(img["gaps"][s] in GOOD for s in SLOTS[:2])]
    result = dict(
        stages={k: dict(total=sum(v.values()), **v) for k, v in counts.items()},
        by_task=by_task,
        max_disjoint=sum(t["max_disjoint"] for t in by_task.values()),
        task_slots=len({(p["task"], p["slot"]) for p in pairs}),
        distinct_affected_images=len({(p["task"], p["affected"]) for p in pairs}),
        distinct_control_images=len({(p["task"], p["control"]) for p in pairs}),
        double_v_counts=DOUBLE_V,
        double_v_same_four_counts=sum(DOUBLE_V[p["affected"]] == DOUBLE_V[p["control"]] for p in v_pairs),
        bouquet_p1_both_gaps_normal=bouquet,
    )
    if include_pairs:
        result["review_only"] = pairs
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", action="store_true", help="List candidate IDs and slots for manual review")
    parser.add_argument("--contact-probe", action="store_true", help="Run a numeric Native RL contact check")
    args = parser.parse_args()
    tasks = load_images()
    report = audit(tasks, args.pairs)
    report["local_review"] = check_local_review(tasks)
    if args.contact_probe:
        report["numeric_fixture"] = contact_probe()
    print(json.dumps(report, indent=2))
