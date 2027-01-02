"""Tests for independent v2 multi-arm (2-arm, 4-arm) and multi-seed blind review extensions.

Verifies:
- Existing v1 three-arm lock remains strict and untouched (v2 rejects 3-arm packs).
- Unique key strictly binds `(split, group_id, eval_seed, region_id, anonymous_id)`.
- 2-arm multi-seed (2027010201 & 2027010202) independent per-seed shuffles, task-equal direction mean,
  across-seed common-task mean, leave-one-task-out sensitivity, coverage-drop and single-case verdicts.
- 4-arm review (SFT, Step16, D5 Step1, D5 Step5) with cross-round baseline image drift rejection.
- Blinded pairwise adjudication preserving disagreements with first-pass single-image scores.
"""
from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from scripts.eval import score_spatial_nft_blind_review as tool


def _put_json(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return tool.sha(path)


def _put_csv(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tool.sha(path)


def _build_v2_pack(
    root: Path,
    *,
    num_arms: int,
    arms: list[str],
    split: str,
    task_ids: list[str],
    seeds: list[int],
    slots: tuple[str, ...] = ("p1:left_hand", "p1:right_hand"),
    include_interaction: bool = False,
    baseline_pins: dict | None = None,
):
    pack = root / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    candidates = tool.V2_CANDIDATES_BY_ARMS[num_arms]
    hand_rows, inter_rows = [], []
    key_entries = {}
    color_idx = 1

    for t_i, gid in enumerate(task_ids):
        for s_i, ev_seed in enumerate(seeds):
            # Independent deterministic shuffle per (task, seed)
            rot = (t_i + s_i) % num_arms
            shuffled_arms = arms[rot:] + arms[:rot]
            anon_to_arm = dict(zip(candidates, shuffled_arms, strict=True))
            files_map = {}
            for cand, arm in anon_to_arm.items():
                img = Image.new("RGB", (32, 32), (color_idx % 250, (color_idx * 7) % 250, (color_idx * 13) % 250))
                color_idx += 1
                full_rel = f"full_images/{split}/{gid}/seed{ev_seed}/{cand}.png"
                (pack / full_rel).parent.mkdir(parents=True, exist_ok=True)
                img.save(pack / full_rel)
                full_sha = tool.sha(pack / full_rel)
                files_map[cand] = {"arm": arm, "full_sha256": full_sha}

                for region in slots:
                    box = [2, 2, 16, 16]
                    crop_rel = f"hand_crops/{split}/{gid}/seed{ev_seed}/{cand}_{region.replace(':', '_')}.png"
                    (pack / crop_rel).parent.mkdir(parents=True, exist_ok=True)
                    img.crop(box).save(pack / crop_rel)
                    hand_rows.append({
                        "row_id": f"{split}__{gid}__seed{ev_seed}__{cand}__{region}",
                        "split": split,
                        "group_id": gid,
                        "eval_seed": ev_seed,
                        "anonymous_id": cand,
                        "region_id": region,
                        "full_image_rel": full_rel,
                        "full_image_sha256": full_sha,
                        "crop_image_rel": crop_rel,
                        "crop_image_sha256": tool.sha(pack / crop_rel),
                        "crop_box_xyxy_valid": box,
                        "crop_box_source": "candidate_sdpose_canvas_corrected",
                        "target_box_1000": [100, 100, 400, 400],
                        "detector_present": True,
                        **{col: "" for col in tool.ANSWERS["hand"]},
                    })

                if include_interaction:
                    box = [4, 4, 24, 24]
                    region = tool.INTERACTION
                    crop_rel = f"interaction_crops/{split}/{gid}/seed{ev_seed}/{cand}_{region.replace(':', '_')}.png"
                    (pack / crop_rel).parent.mkdir(parents=True, exist_ok=True)
                    img.crop(box).save(pack / crop_rel)
                    inter_rows.append({
                        "row_id": f"{split}__{gid}__seed{ev_seed}__{cand}__{region}",
                        "split": split,
                        "group_id": gid,
                        "eval_seed": ev_seed,
                        "anonymous_id": cand,
                        "region_id": region,
                        "full_image_rel": full_rel,
                        "full_image_sha256": full_sha,
                        "crop_image_rel": crop_rel,
                        "crop_image_sha256": tool.sha(pack / crop_rel),
                        "crop_box_xyxy_valid": box,
                        "crop_box_source": "candidate_interaction_box",
                        **{col: "" for col in tool.ANSWERS["interaction"]},
                    })

            key_entries[f"{split}/{gid}/seed{ev_seed}"] = {
                "split": split,
                "group_id": gid,
                "eval_seed": ev_seed,
                "anon_to_arm": anon_to_arm,
                "files": files_map,
            }

    templates = {
        "hand_json_sha256": _put_json(pack / "blind_hand_rating_template_v2.json", hand_rows),
        "hand_csv_sha256": _put_csv(pack / "blind_hand_rating_template_v2.csv", [
            {**r, "crop_box_xyxy_valid": json.dumps(r["crop_box_xyxy_valid"]),
             "target_box_1000": json.dumps(r["target_box_1000"])}
            for r in hand_rows
        ]),
    }
    if include_interaction:
        templates["interaction_json_sha256"] = _put_json(pack / "blind_interaction_rating_template_v2.json", inter_rows)
        templates["interaction_csv_sha256"] = _put_csv(pack / "blind_interaction_rating_template_v2.csv", [
            {**r, "crop_box_xyxy_valid": json.dumps(r["crop_box_xyxy_valid"])}
            for r in inter_rows
        ])

    manifest = {
        "schema": tool.V2_PACK_SCHEMA,
        "num_arms": num_arms,
        "arms": arms,
        "seeds": seeds,
        "has_interactions": include_interaction,
        "total_hand_rows": len(hand_rows),
        "total_interaction_rows": len(inter_rows),
        "splits": {
            split: {
                "pairs": len(task_ids),
                "seeds": seeds,
                "target_hand_slots_across_seeds": len(task_ids) * len(seeds) * len(slots),
                "blind_hand_rows": len(hand_rows),
                "target_interaction_slots_across_seeds": (len(task_ids) * len(seeds)) if include_interaction else 0,
                "blind_interaction_rows": len(inter_rows),
            }
        },
        "templates": templates,
    }
    if baseline_pins is not None:
        manifest["baseline_consistency_pins"] = baseline_pins
    manifest_sha = _put_json(pack / "manifest_blind_v2.json", manifest)

    key = {
        "schema": tool.V2_KEY_SCHEMA,
        "manifest_sha256": manifest_sha,
        "entries": key_entries,
    }
    key_path = root / "private_key_v2.json"
    key_sha = _put_json(key_path, key)
    return pack, manifest_sha, key_path, key_sha, hand_rows, inter_rows, key


def _fill_hand_row(row: dict, score_val: int | str) -> dict:
    r = deepcopy(row)
    if score_val == "na":
        r.update({
            "visibility_class": "occluded_normal", "miss_cause": "normal_occlusion",
            "structure_score_0_to_4": "na",
            "defect_fused_fingers": "na", "defect_extra_or_missing_finger": "na",
            "defect_wrist_disconnect": "na", "finger_gap_adhesion": "na",
            "gesture_deviation": "na", "evidence_note": "occluded in image",
        })
    else:
        r.update({
            "visibility_class": "visible", "miss_cause": "none",
            "structure_score_0_to_4": str(score_val),
            "defect_fused_fingers": "true" if int(score_val) <= 1 else "false",
            "defect_extra_or_missing_finger": "false",
            "defect_wrist_disconnect": "false",
            "finger_gap_adhesion": "false",
            "gesture_deviation": "false",
            "evidence_note": f"clear hand evidence score={score_val}",
        })
    return r


def test_v2_rejects_3arm_bypass_and_enforces_multiseed_unique_keys(tmp_path):
    # v2 MUST reject num_arms == 3 (3-arm reviews must stay on v1 hard lock)
    bad_pack = tmp_path / "bad3"
    msha = _put_json(bad_pack / "manifest_blind_v2.json", {
        "schema": tool.V2_PACK_SCHEMA, "num_arms": 3, "arms": ["a", "b", "c"],
        "seeds": [2027010201], "splits": {}, "templates": {},
    })
    with pytest.raises(ValueError, match="strictly 2-arm or 4-arm"):
        tool.v2_read_pack(bad_pack, expected_manifest_sha256=msha)

    # Duplicate `(split, group_id, eval_seed, region_id, anonymous_id)` rejected
    pack, msha, _, _, hand_rows, _, _ = _build_v2_pack(
        tmp_path / "dup", num_arms=2, arms=["parent", "arm_d_u05"],
        split="supplement_8", task_ids=["t1", "t2"], seeds=[2027010201, 2027010202],
    )
    filled = [_fill_hand_row(r, 3) for r in hand_rows]
    dup = deepcopy(filled)
    dup[1] = deepcopy(dup[0])
    dup_path = tmp_path / "dup_sub.json"
    dup_sha = _put_json(dup_path, dup)
    with pytest.raises(ValueError, match="Duplicate v2 row"):
        tool.v2_freeze(pack, msha, dup_path, dup_sha, tmp_path / "f_dup.json")


def test_v2_two_arm_multiseed_direction_loto_and_verdicts(tmp_path):
    seeds = [2027010201, 2027010202]
    tasks = ["t1", "t2", "t3"]
    pack, msha, key_path, key_sha, hand_rows, _, key = _build_v2_pack(
        tmp_path / "two_arm", num_arms=2, arms=["parent", "arm_d_u05"],
        split="supplement_8", task_ids=tasks, seeds=seeds,
    )
    audit_res = tool.v2_audit(pack, msha, tmp_path / "audit_v2.json")
    assert audit_res["status"] == "passed" and audit_res["counts"]["hands"] == 3 * 2 * 2 * 2

    def run_scenario(name: str, score_fn):
        rows_out = []
        for r in hand_rows:
            k = f"{r['split']}/{r['group_id']}/seed{r['eval_seed']}"
            arm = key["entries"][k]["anon_to_arm"][r["anonymous_id"]]
            sc = score_fn(r["group_id"], r["eval_seed"], r["region_id"], arm)
            rows_out.append(_fill_hand_row(r, sc))
        sub_path = tmp_path / f"{name}_sub.json"
        sub_sha = _put_json(sub_path, rows_out)
        fr_path = tmp_path / f"{name}_freeze.json"
        fr = tool.v2_freeze(pack, msha, sub_path, sub_sha, fr_path)
        sum_path = tmp_path / f"{name}_summary.json"
        return tool.v2_summarize(pack, msha, fr_path, fr["freeze_sha256"], key_path, key_sha, sum_path)

    # Case 1: Consistent improvement on BOTH seeds across >=2 tasks (survives LOTO, no severe harm, no coverage drop)
    s_pos = run_scenario(
        "positive",
        lambda gid, sd, reg, arm: 4 if (arm == "arm_d_u05" and gid in ("t1", "t2")) else 3,
    )
    comp_pos = s_pos["comparisons"]["supplement_8"]["arm_d_u05_vs_parent"]
    assert comp_pos["verdict"] == "recommend_expanded_replication"
    assert comp_pos["all_seeds_positive"] is True
    assert comp_pos["across_seeds_common_tasks"]["loto_all_positive"] is True
    assert comp_pos["across_seeds_common_tasks"]["common_task_count"] == 3
    assert comp_pos["by_seed"]["2027010201"]["task_equal_mean_direction"] == pytest.approx(2.0 / 3.0)

    # Case 2: Single-case driven gain (only t1 improves -> dropping t1 makes mean 0.0 -> insufficient_evidence!)
    s_single = run_scenario(
        "single_case",
        lambda gid, sd, reg, arm: 4 if (arm == "arm_d_u05" and gid == "t1") else 3,
    )
    comp_single = s_single["comparisons"]["supplement_8"]["arm_d_u05_vs_parent"]
    assert comp_single["across_seeds_common_tasks"]["leave_one_task_out"]["t1"] == pytest.approx(0.0)
    assert comp_single["verdict"] == "insufficient_evidence"

    # Case 3: Opposite seed directions -> insufficient_evidence!
    s_opp = run_scenario(
        "opposite_seeds",
        lambda gid, sd, reg, arm: (4 if sd == 2027010201 else 2) if arm == "arm_d_u05" else 3,
    )
    assert s_opp["comparisons"]["supplement_8"]["arm_d_u05_vs_parent"]["verdict"] == "insufficient_evidence"

    # Case 4: Coverage drop -> insufficient_evidence even if remaining hands improved!
    s_cov = run_scenario(
        "cov_drop",
        lambda gid, sd, reg, arm: ("na" if (arm == "arm_d_u05" and gid == "t3" and reg == "p1:left_hand")
                                   else (4 if arm == "arm_d_u05" else 3)),
    )
    comp_cov = s_cov["comparisons"]["supplement_8"]["arm_d_u05_vs_parent"]
    assert comp_cov["any_coverage_drop"] is True and comp_cov["verdict"] == "insufficient_evidence"

    # Case 5: New severe 0-1 defect appears -> harm_detected!
    s_harm = run_scenario(
        "harm",
        lambda gid, sd, reg, arm: (1 if (arm == "arm_d_u05" and gid == "t3" and reg == "p1:right_hand")
                                   else (4 if arm == "arm_d_u05" else 3)),
    )
    assert s_harm["comparisons"]["supplement_8"]["arm_d_u05_vs_parent"]["verdict"] == "harm_detected"


def test_v2_four_arm_and_cross_round_baseline_drift_rejection(tmp_path):
    arms4 = ["sft", "parent", "arm_d_u01", "arm_d_u05"]
    # Valid 4-arm pack with matching round1/round2 SFT & parent pins
    ok_pins = {
        "val_01/sft": {"round1_sha256": "a" * 64, "round2_sha256": "a" * 64},
        "val_01/parent": {"round1_sha256": "b" * 64, "round2_sha256": "b" * 64},
    }
    pack, msha, key_path, key_sha, hand_rows, inter_rows, key = _build_v2_pack(
        tmp_path / "four_arm", num_arms=4, arms=arms4,
        split="validation_20", task_ids=["val_01", "val_02"], seeds=[20261214],
        include_interaction=True, baseline_pins=ok_pins,
    )
    filled_h = [_fill_hand_row(r, 4 if key["entries"][f"{r['split']}/{r['group_id']}/seed{r['eval_seed']}"]["anon_to_arm"][r["anonymous_id"]] == "arm_d_u05" else 3)
                for r in hand_rows]
    filled_i = [{**r, "contact_applicable": "false", "contact_interpenetration": "na",
                 "structure_score_0_to_4": "na", "evidence_note": "no direct hand contact"} for r in inter_rows]
    hp = tmp_path / "h4.json"
    ip = tmp_path / "i4.json"
    hsha, isha = _put_json(hp, filled_h), _put_json(ip, filled_i)
    fr_path = tmp_path / "f4.json"
    fr = tool.v2_freeze(pack, msha, hp, hsha, fr_path, interaction=ip, interaction_sha256=isha)
    summary = tool.v2_summarize(pack, msha, fr_path, fr["freeze_sha256"], key_path, key_sha, tmp_path / "s4.json")
    assert summary["num_arms"] == 4
    comps = summary["comparisons"]["validation_20"]
    assert set(comps) == {"arm_d_u05_vs_sft", "arm_d_u05_vs_parent", "arm_d_u05_vs_arm_d_u01"}
    assert comps["arm_d_u05_vs_parent"]["by_seed"]["20261214"]["task_equal_mean_direction"] == pytest.approx(1.0)

    # Verify CLI v2-audit / v2-freeze / v2-summarize end-to-end via main()
    a_cli = tmp_path / "a4_cli.json"
    f_cli = tmp_path / "f4_cli.json"
    s_cli = tmp_path / "s4_cli.json"
    assert tool.main(["v2-audit", "--pack", str(pack), "--manifest-sha256", msha, "--out", str(a_cli)]) == 0
    assert tool.main([
        "v2-freeze", "--pack", str(pack), "--manifest-sha256", msha,
        "--hand", str(hp), "--hand-sha256", hsha, "--interaction", str(ip), "--interaction-sha256", isha,
        "--out", str(f_cli),
    ]) == 0
    f_cli_sha = tool.sha(f_cli)
    assert tool.main([
        "v2-summarize", "--pack", str(pack), "--manifest-sha256", msha,
        "--freeze", str(f_cli), "--freeze-sha256", f_cli_sha,
        "--key", str(key_path), "--key-sha256", key_sha, "--out", str(s_cli),
    ]) == 0
    assert json.loads(s_cli.read_text(encoding="utf-8"))["schema"] == tool.V2_SUMMARY_SCHEMA

    # Drifted round1 vs round2 baseline SHA MUST fail audit!
    bad_pins = {
        "val_01/sft": {"round1_sha256": "a" * 64, "round2_sha256": "f" * 64},
    }
    bad_pack, bad_msha, *_ = _build_v2_pack(
        tmp_path / "four_arm_drift", num_arms=4, arms=arms4,
        split="validation_20", task_ids=["val_01"], seeds=[20261214], baseline_pins=bad_pins,
    )
    with pytest.raises(ValueError, match="Baseline image drift"):
        tool.v2_audit(bad_pack, bad_msha, tmp_path / "audit_bad.json")


def test_v2_pairwise_adjudication_preserves_disagreements(tmp_path):
    tmpl = [
        {
            "row_id": "supplement_8__t1__seed2027010201__p1:left_hand",
            "split": "supplement_8", "group_id": "t1", "eval_seed": 2027010201, "region_id": "p1:left_hand",
            "left_anonymous_id": "LEFT", "right_anonymous_id": "RIGHT",
            "left_crop_rel": "a.png", "left_crop_sha256": "a" * 64,
            "right_crop_rel": "b.png", "right_crop_sha256": "b" * 64,
            "selection_reason": "score_change",
        },
        {
            "row_id": "supplement_8__t2__seed2027010201__p1:right_hand",
            "split": "supplement_8", "group_id": "t2", "eval_seed": 2027010201, "region_id": "p1:right_hand",
            "left_anonymous_id": "LEFT", "right_anonymous_id": "RIGHT",
            "left_crop_rel": "c.png", "left_crop_sha256": "c" * 64,
            "right_crop_rel": "d.png", "right_crop_sha256": "d" * 64,
            "selection_reason": "preselected_tie_control",
        },
    ]
    key = {
        "schema": "spatial_nft_blind_pairwise_key_v2",
        "rows": {
            tmpl[0]["row_id"]: {"left_arm": "arm_d_u05", "right_arm": "parent",
                                "candidate_arm": "arm_d_u05", "reference_arm": "parent",
                                "first_pass_direction": "improved"},
            tmpl[1]["row_id"]: {"left_arm": "parent", "right_arm": "arm_d_u05",
                                "candidate_arm": "arm_d_u05", "reference_arm": "parent",
                                "first_pass_direction": "tied"},
        },
    }
    sub = [
        {**tmpl[0], "pairwise_verdict": "tie", "evidence_note": "both hands visually indistinguishable"},
        {**tmpl[1], "pairwise_verdict": "tie", "evidence_note": "both hands natural and equal"},
    ]
    tp, kp, sp = tmp_path / "pw_t.json", tmp_path / "pw_k.json", tmp_path / "pw_s.json"
    tsha, ksha, ssha = _put_json(tp, tmpl), _put_json(kp, key), _put_json(sp, sub)
    res = tool.v2_pairwise_adjudicate(tp, tsha, sp, ssha, kp, ksha, tmp_path / "pw_out.json")
    assert res["total_rows"] == 2
    assert res["disagreement_count"] == 1
    assert res["disagreements"][0]["row_id"] == tmpl[0]["row_id"]
