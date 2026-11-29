#!/usr/bin/env python3
"""Score generated Contact Hand diagnostic variants with the project SDPose runtime."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def summarize_results(results):
    summary = {}
    for name in sorted({row["variant"] for row in results}):
        selected = [row for row in results if row["variant"] == name]
        hands = [hand for row in selected for hand in row["hands"].values()]
        summary[name] = {
            "cases": len(selected), "person_detected": sum(row["person_detected"] for row in selected),
            "eligible_hands": len(hands), "hand_detected": _mean(hand["hand_detected"] for hand in hands),
            "hand_pck_005": _mean(hand.get("hand_pck_005") for hand in hands),
            "hand_pck_010": _mean(hand["hand_pck_010"] for hand in hands),
            "wrist_relative": _mean(hand["wrist_relative"] for hand in hands),
            "target_mae_0_255": _mean(row["target_mae_0_255"] for row in selected),
            "background_mae_0_255": _mean(row["background_mae_0_255"] for row in selected),
            "native_response_mae_0_255": _mean(row["native_response_mae_0_255"] for row in selected),
        }
    return summary


def paired_source_deltas(results, source_by_case=None):
    source_by_case = source_by_case or {}
    grouped = defaultdict(lambda: defaultdict(list))
    for row in results:
        source = source_by_case.get(row["case"], row["case"])
        hands = list(row["hands"].values())
        grouped[source][row["variant"]].append({
            "hand_pck_005": _mean(hand.get("hand_pck_005") for hand in hands),
            "hand_pck_010": _mean(hand["hand_pck_010"] for hand in hands),
            "wrist_relative": _mean(hand["wrist_relative"] for hand in hands),
            "background_mae_0_255": row["background_mae_0_255"],
        })
    output = {}
    for source, variants in grouped.items():
        if "native-global" not in variants:
            continue
        native = variants["native-global"]
        for name, rows in variants.items():
            if name == "native-global":
                continue
            target = output.setdefault(name, {key: [] for key in native[0]})
            for metric in target:
                adapted_mean = _mean(row[metric] for row in rows)
                native_mean = _mean(row[metric] for row in native)
                if adapted_mean is not None and native_mean is not None:
                    target[metric].append(adapted_mean - native_mean)
    return {name: {metric: {"mean": _mean(values), "sources": len(values), "values": values}
                   for metric, values in metrics.items()} for name, metrics in output.items()}


def pose_response(results, source_by_case=None):
    import numpy as np
    from PIL import Image

    source_by_case = source_by_case or {}
    response = {}
    for name in sorted({row["variant"] for row in results}):
        by_case = defaultdict(list)
        for row in results:
            if row["variant"] == name:
                by_case[source_by_case.get(row["case"], row["case"])].append(row["image"])
        differences = []
        for images in by_case.values():
            if len(images) == 2:
                with Image.open(images[0]) as a, Image.open(images[1]) as b:
                    differences.append(float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean()))
        response[name] = _mean(differences)
    return response


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    import numpy as np
    from PIL import Image

    from scripts.eval.diagnose_contact_hand_adapter import _hand_score, _reference_joints
    from src.evaluation import sdpose

    payload = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    results = payload["results"] if isinstance(payload, dict) else payload
    runtime = sdpose.load_scoring_runtime(device=args.device)
    for row in results:
        target, visible = _reference_joints(row["target_joints"]["target"])
        with Image.open(row["image"]) as image:
            people = sdpose.score_people(np.asarray(image.convert("RGB"))[..., ::-1].copy(), runtime)
        person = people[0] if people else None
        pred = None if person is None else person["points"]
        validity = None if person is None else sdpose.valid_joints(pred, person["scores"], 512, 512)
        row["person_detected"] = bool(people)
        row["hands"] = _hand_score(target, visible, pred, validity)
    audit_path = args.diagnostics.parent / "counterfactual" / "audit.json"
    source_by_case = {}
    if audit_path.is_file():
        source_by_case = {row["id"]: row["source"] for row in json.loads(audit_path.read_text())["pairs"]}
    response = pose_response(results, source_by_case)
    output = {"pose_backend": "sdpose", "evaluator": sdpose.scoring_identity(),
              "variants": summarize_results(results), "target_pose_response_mae": response,
              "paired_source_deltas": paired_source_deltas(results, source_by_case), "results": results}
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"variants": output["variants"], "target_pose_response_mae": response}, indent=2))


if __name__ == "__main__":
    main()
