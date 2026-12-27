"""Replay V3 hand-crop decisions and measure where the historical VLM pipeline loses cases."""

from collections import Counter
from pathlib import Path
import json
import re
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/audit"))
import audit_hand_quality_judges as audit


def counts(flags, labels):
    return {
        name: sum(flags[k] for k, v in labels.items() if v in group)
        for name, group in (
            ("pos", audit.POS),
            ("neg", audit.NEG),
            ("unknown", {audit.UNKNOWN}),
            ("fusion", {"fused_fingers"}),
            ("closed", {"normal_closed_fingers"}),
        )
    }


def main():
    reference, report = audit.local_records()
    script = audit.EXP / audit.BENCH / "scripts/09_evaluate_all_arms.py"
    audit.pinned(script.read_bytes().replace(b"\r\n", b"\n"), report["script_sha256"])
    helpers = runpy.run_path(str(script))
    normalize = helpers["normalize_arm_item"]
    match = helpers["affirmative_regex_match"]
    rules = report["frozen_rules"]
    data = audit.remote_records()
    mapping = json.loads(data[audit.MAPPING])["by_anon_id"]
    stats = {}
    for arm in audit.ARMS:
        if arm.startswith("1_"):
            continue
        result = {}
        for line in data[audit.archive(arm)].splitlines():
            rec = json.loads(line)
            src = mapping[rec["anon_id"]]
            if src["input_kind"] != "hand":
                continue
            slot = src["task_id"], src["candidate_id"], src["region_id"]
            assert rec["input_sha256"] == src["png_sha256"] and not rec.get(
                "parse_error"
            )
            norm = normalize(arm, rec, "hand", rules)
            screen = norm["screen_status"] == "abnormal"
            diag = norm["diag_status"] == "abnormal"
            assert not diag or screen
            if arm.startswith("3_"):
                mention = bool(
                    match(
                        rec["raw_response"],
                        rules["magicassessor"]["finger_adhesion_think_regex"],
                    )
                )
            else:
                mention = any(
                    match(
                        b["description"],
                        rules["sdg_grpo"]["finger_adhesion_desc_regex"],
                    )
                    for b in rec["boxes"]
                    if b["label"] == "artifact"
                )
            assert not diag or mention
            assert slot not in result
            # Diagnostic only. Preserve the historical decision and then require
            # anatomical words inside the very same description as the cue.
            if arm.startswith("3_"):
                result[slot] = (screen, diag, mention)
            else:
                cues = [
                    b["description"]
                    for b in norm["boxes_px"]
                    if match(
                        b["description"],
                        rules["sdg_grpo"]["finger_adhesion_desc_regex"],
                    )
                ]
                assert bool(cues) == diag
                anatomical = any(
                    re.search(
                        r"\b(hands?|fingers?|fingertips?|thumbs?|palms?|wrists?|knuckles?|nails?|digits?|polydactyly)\b",
                        text,
                        re.I,
                    )
                    for text in cues
                )
                flower = any(
                    re.search(r"\b(flowers?|petals?|blooms?|roses?)\b", text, re.I)
                    for text in cues
                )
                result[slot] = (
                    screen,
                    diag,
                    mention,
                    anatomical,
                    diag and not anatomical and flower,
                )
        assert set(result) == set(reference)
        out = {}
        keys = ["screening", "finger_diagnosis", "phrase_without_gate"]
        if not arm.startswith("3_"):
            keys.extend(["same_description_anatomy", "flower_cue_no_anatomy"])
        for i, key in enumerate(keys):
            flags = {k: v[i] for k, v in result.items()}
            out[key] = counts(flags, reference)
            if i < 2:
                expected = report["arms"][arm]["splits"]["full_80"]["hand_crop_" + key]
                assert (out[key]["pos"], out[key]["neg"]) == (
                    expected["tp"],
                    expected["fp"],
                )
                pairs = Counter()
                for k, v in reference.items():
                    if v not in audit.POS:
                        continue
                    for k2, v2 in reference.items():
                        if v2 in audit.NEG and k[::2] == k2[::2]:
                            pairs[
                                "win"
                                if flags[k] > flags[k2]
                                else "loss"
                                if flags[k] < flags[k2]
                                else "tie"
                            ] += 1
                assert sum(pairs.values()) == 107
                out[key]["pairs"] = pairs
        stats[arm] = out
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
