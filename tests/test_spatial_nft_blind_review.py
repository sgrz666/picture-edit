"""Regression tests with invented candidates and a synthetic private key."""
import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from scripts.eval import score_spatial_nft_blind_review as tool


def put_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return tool.sha(path)


def put_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return tool.sha(path)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    pack = tmp_path / "run" / "report" / "pack"
    pack.mkdir(parents=True)
    root = tmp_path / "eval"
    split = "validation_20"
    eval_dir = root / f"eval_{split}"
    eval_dir.mkdir(parents=True)
    gid = "pair_01"
    pose = eval_dir / "pose.png"
    Image.new("RGB", (32, 32), "black").save(pose)
    pose_record = {"path": str(pose), "sha256": tool.sha(pose)}
    catalog_path = eval_dir / "manifest.json"
    catalog_group = {"group_id": gid, "pose": {"path": "pose.png", "sha256": tool.sha(pose)}}
    catalog_sha = put_json(catalog_path, {
        "pose_backend": "sdpose", "hw": [32, 32], "manifest_sha256": "synthetic",
        "groups": [catalog_group],
    })
    hand, interaction, arms, files = [], [], {}, {}
    slots = ("p1:left_hand", "p1:right_hand", "p2:left_hand")
    target_boxes = {region: (125, 125, 375, 375) for region in (*slots, "p1_p2:interaction")}
    mapping = dict(zip(tool.CANDIDATES, ("parent", "arm_d_u01", "sft"), strict=True))
    for candidate, arm in mapping.items():
        image = Image.new("RGB", (30, 28), (len(files), 10, 20))
        full_rel = f"full_images/{split}/{gid}/{candidate}.png"
        (pack / full_rel).parent.mkdir(parents=True, exist_ok=True)
        image.save(pack / full_rel)
        name = f"{arm}.png"
        full_sha = tool.sha(pack / full_rel)
        image.save(eval_dir / name)
        canvas = f"{arm}.canvas.png"
        Image.new("RGB", (32, 32)).save(eval_dir / canvas)
        canvas_sha = tool.sha(eval_dir / canvas)
        arms[arm] = {
            "image": {"path": name, "sha256": full_sha},
            "canvas_image": {"path": canvas, "sha256": canvas_sha},
            "valid_rect": [1, 2, 31, 30], "output_hw": [28, 30], "reference_regions": {},
            "sampler": {"condition": {"references": [{"role": "pose", **pose_record}]}},
        }
        files[candidate] = {"arm": arm, "source_path": str(eval_dir / name),
                            "full_sha256": full_sha, "canvas_sha256": canvas_sha}
        for region in target_boxes:
            is_hand = region in slots
            kind = "hand" if is_hand else "interaction"
            crop_rel = f"{kind}_crops/{split}/{gid}/{candidate}_{region.replace(':', '_')}.png"
            (pack / crop_rel).parent.mkdir(parents=True, exist_ok=True)
            box = [1, 0, 13, 12]
            image.crop(box).save(pack / crop_rel)
            row = {
                "row_id": f"{split}__{gid}__{candidate}__{region}", "split": split,
                "group_id": gid, "anonymous_id": candidate, "region_id": region,
                "full_image_rel": full_rel, "full_image_sha256": full_sha,
                "crop_image_rel": crop_rel, "crop_image_sha256": tool.sha(pack / crop_rel),
                "crop_box_xyxy_valid": box, "crop_box_source": "target_anchor_fallback_on_miss"
                if is_hand else "target_interaction_anchor",
            }
            if is_hand:
                row.update(target_box_1000=list(target_boxes[region]), detector_present=False)
            row.update(dict.fromkeys(tool.ANSWERS[kind], ""))
            (hand if is_hand else interaction).append(row)

    def templates(hand_rows=hand, interaction_rows=interaction, csv_hand_rows=None):
        hashes = {}
        for kind, rows in (("hand", hand_rows), ("interaction", interaction_rows)):
            hashes[f"{kind}_csv_sha256"] = put_csv(
                pack / f"blind_{kind}_rating_template.csv",
                csv_hand_rows if kind == "hand" and csv_hand_rows is not None else rows,
            )
            hashes[f"{kind}_json_sha256"] = put_json(pack / f"blind_{kind}_rating_template.json", rows)
        locked["manifest"] = put_json(pack / "manifest_blind.json", {
            "schema": "independent_blind_hand_review_pack_v1",
            "counts": {split: {"pairs": 1, "target_build_anchors_hand_slots": 3,
                               "target_interaction_pairs": 1, "blind_hand_rows_3arms": 9,
                               "blind_interaction_rows_3arms": 3}},
            "total_hand_rows": 9, "total_interaction_rows": 3, "templates": hashes,
        })

    locked = {}
    templates()
    eval_file = eval_dir / "eval.json"
    eval_doc = {
        "evaluator": {"pose_backend": "sdpose"},
        "manifests": [{"path": str(catalog_path), "sha256": catalog_sha}],
        "groups": [{"group_id": gid, "hw": [32, 32], "manifest_sha256": "synthetic",
                    "pose": pose_record, "arms": arms}],
    }
    locked["eval"] = {split: put_json(eval_file, eval_doc)}
    key = tmp_path / "private.json"
    key_doc = {"schema": "independent_blind_hand_review_private_key_v1",
               "blind_pack_dir": str(pack), "pairs": {f"{split}/{gid}": {
                   "split": split, "group_id": gid, "anon_to_arm": mapping, "files": files,
               }}}
    locked["key"] = put_json(key, key_doc)
    monkeypatch.setattr(tool, "LOCKS", locked)
    monkeypatch.setattr(tool, "historical_anchors", lambda run: (lambda group, hw: target_boxes, {}))
    monkeypatch.setattr(tool, "verify_legacy_script", lambda run: "synthetic")

    hands, interactions = deepcopy(hand), deepcopy(interaction)
    for row in hands:
        index = slots.index(row["region_id"])
        score = {"CAND_A": [1, 3, 1], "CAND_B": [3, 1, "na"], "CAND_C": [4, 4, 4]}[
            row["anonymous_id"]][index]
        row.update(visibility_class="visible", miss_cause="detector_miss",
                   structure_score_0_to_4=score, evidence_note="掌缘和腕部均可辨认")
        for column in tool.DEFECTS:
            row[column] = "na" if score == "na" else "false"
        if score == "na":
            row.update(visibility_class="occluded_normal", miss_cause="normal_occlusion")
    for row in interactions:
        row.update(contact_applicable="true", contact_interpenetration="false",
                   structure_score_0_to_4=4, evidence_note="手指在掌边接触")
    return dict(locals())


def freeze(case, name="frozen", suffix="csv"):
    path = case["tmp_path"] / f"{name}.json"
    writer = put_csv if suffix == "csv" else put_json
    hand = path.with_name(f"{name}-hand.{suffix}")
    inter = path.with_name(f"{name}-inter.{suffix}")
    hand_sha = writer(hand, case["hands"]) if case["hands"] or suffix == "json" else ""
    inter_sha = writer(inter, case["interactions"])
    tool.freeze(case["pack"], hand, inter, hand_sha, inter_sha, path)
    return path, hand, inter


def summarize(case, frozen, output, *, frozen_sha=None, key_sha=None):
    return tool.summarize(case["pack"], case["root"], frozen, frozen_sha or tool.sha(frozen), case["key"],
                          key_sha or case["locked"]["key"], output)


@pytest.mark.parametrize("mutation", ["empty", "missing_triplet", "replacement_duplicate", "foreign_task",
                                     "changed_box", "unknown_column", "duplicate_csv_header", "blank"])
def test_freeze_rejects_incomplete_or_changed_rows(sandbox, mutation):
    rows = sandbox["hands"]
    if mutation == "empty":
        rows.clear()
    elif mutation == "missing_triplet":
        rows[:] = [r for r in rows if r["region_id"] != "p1:right_hand"]
    elif mutation == "replacement_duplicate":
        rows[-1] = rows[0].copy()
        rows[-1]["structure_score_0_to_4"] = 3
    elif mutation == "foreign_task":
        rows[0]["full_image_rel"] = rows[0]["full_image_rel"].replace("pair_01", "pair_09")
    elif mutation == "changed_box":
        rows[0]["crop_box_xyxy_valid"][0] += 1
    elif mutation == "unknown_column":
        rows[0]["bonus"] = 4
    elif mutation == "duplicate_csv_header":
        path = sandbox["tmp_path"] / "duplicates.csv"
        put_csv(path, rows)
        path.write_text(path.read_text(encoding="utf-8").replace("miss_cause", "row_id", 1), encoding="utf-8")
        inter = sandbox["tmp_path"] / "inter.csv"
        with pytest.raises(ValueError, match="columns"):
            tool.freeze(sandbox["pack"], path, inter, tool.sha(path),
                        put_csv(inter, sandbox["interactions"]), sandbox["tmp_path"] / "bad.json")
        return
    else:
        sandbox["hands"] = sandbox["hand"]
    with pytest.raises(ValueError):
        freeze(sandbox, suffix="json")
    assert not (sandbox["tmp_path"] / "frozen.json").exists()


@pytest.mark.parametrize(("table", "changes"), [
    ("hands", {"structure_score_0_to_4": ""}),
    ("hands", {"visibility_class": "missing_abnormal", "miss_cause": "real_missing_hand",
               "structure_score_0_to_4": 2}),
    ("hands", {"visibility_class": "occluded_normal", "miss_cause": "normal_occlusion",
               "structure_score_0_to_4": 0}),
    ("hands", {"defect_wrist_disconnect": "unknown"}),
    ("hands", {"structure_score_0_to_4": True}),
    ("hands", {"evidence_note": "  "}),
    ("interactions", {"contact_applicable": "false", "contact_interpenetration": "true"}),
    ("interactions", {"contact_applicable": "yes"}),
    ("interactions", {"contact_applicable": "na", "structure_score_0_to_4": ""}),
    ("interactions", {"evidence_note": ""}),
])
def test_freeze_checks_answer_semantics(sandbox, table, changes):
    sandbox[table][0].update(changes)
    with pytest.raises(ValueError):
        freeze(sandbox, suffix="json")


def test_freeze_accepts_confirmed_missing_and_absent_contact(sandbox):
    sandbox["hands"][0].update(dict.fromkeys(tool.DEFECTS, "na"))
    sandbox["hands"][0].update(visibility_class="missing_abnormal", miss_cause="real_missing_hand",
                               structure_score_0_to_4=0)
    sandbox["interactions"][0].update(contact_applicable="false", contact_interpenetration="na",
                                      structure_score_0_to_4="na")
    freeze(sandbox)


def test_audit_and_prepare_verify_pose_box_pixels_and_exact_anonymous_inventory(sandbox):
    pack, root, tmp = (sandbox[key] for key in ("pack", "root", "tmp_path"))
    result = tool.audit(pack, root, tmp / "audit.json")
    assert result["counts"]["crop_pixels_verified"] == 12
    reviewer = tmp / "reviewer"
    tool.prepare(pack, root, reviewer)
    assert {p.name for p in reviewer.iterdir()} == {
        "full_images", "hand_crops", "interaction_crops", "skeletons", "skeletons.csv",
        "review_queue.csv", "instructions.md", "blind_hand_rating_template.csv",
        "blind_interaction_rating_template.csv",
    }
    assert (reviewer / "skeletons" / "validation_20" / "pair_01.png").read_bytes() == sandbox["pose"].read_bytes()
    with pytest.raises(FileExistsError):
        tool.prepare(pack, root, reviewer)


@pytest.mark.parametrize("mutation", ["bytes", "wrong_pixels_rehashed", "wrong_task", "wrong_offset", "template_csv",
                                     "skeleton_reference", "injected_metadata"])
def test_audit_rejects_inconsistent_assets(sandbox, mutation):
    pack, hand = sandbox["pack"], sandbox["hand"]
    if mutation == "bytes":
        (pack / hand[0]["crop_image_rel"]).write_bytes(b"broken")
    elif mutation == "wrong_pixels_rehashed":
        crop = pack / hand[0]["crop_image_rel"]
        with Image.open(crop) as image:
            size = image.size
        Image.new("RGB", size, "red").save(crop)
        hand[0]["crop_image_sha256"] = tool.sha(crop)
        sandbox["templates"]()
    elif mutation == "wrong_task":
        hand[0]["full_image_rel"] = hand[0]["full_image_rel"].replace("pair_01", "pair_02")
        sandbox["templates"]()
    elif mutation == "wrong_offset":
        for arm in sandbox["arms"].values():
            arm["valid_rect"] = [0, 2, 30, 30]
    elif mutation == "template_csv":
        rows = deepcopy(hand)
        rows[0]["crop_box_xyxy_valid"][0] += 1
        sandbox["templates"](csv_hand_rows=rows)
    elif mutation == "skeleton_reference":
        sandbox["arms"]["sft"]["sampler"]["condition"]["references"][0]["path"] += ".wrong"
    else:
        from PIL.PngImagePlugin import PngInfo
        metadata = PngInfo()
        metadata.add_text("arm", "parent")
        Image.new("RGB", (32, 32)).save(sandbox["pose"], pnginfo=metadata)
        sandbox["pose_record"]["sha256"] = tool.sha(sandbox["pose"])
    if mutation in {"wrong_offset", "skeleton_reference", "injected_metadata"}:
        sandbox["locked"]["eval"]["validation_20"] = put_json(sandbox["eval_file"], sandbox["eval_doc"])
    out = sandbox["tmp_path"] / "out.json"
    with pytest.raises(ValueError):
        tool.audit(pack, sandbox["root"], out)
    assert not out.exists()


def test_freeze_requires_independently_supplied_hashes(sandbox):
    parent = sandbox["tmp_path"]
    hand, interaction, out = (parent / name for name in ("hand.csv", "interaction.csv", "freeze.json"))
    hand_digest = put_csv(hand, sandbox["hands"])
    inter_digest = put_csv(interaction, sandbox["interactions"])
    hand.write_bytes(hand.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        tool.freeze(sandbox["pack"], hand, interaction, hand_digest, inter_digest, out)
    assert not out.exists()


def test_duplicate_json_member_is_rejected_even_with_matching_file_digest(sandbox):
    parent = sandbox["tmp_path"]
    hand, interaction, out = (parent / name for name in ("hand.json", "interaction.json", "freeze.json"))
    triplets = json.dumps(sandbox["hands"]).replace('"evidence_note":', '"evidence_note": "", "evidence_note":', 1)
    hand.write_text(triplets, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        tool.freeze(sandbox["pack"], hand, interaction, tool.sha(hand),
                    put_json(interaction, sandbox["interactions"]), out)
    assert not out.exists()


@pytest.mark.parametrize("mutation", ["receipt", "ratings", "template", "output"])
def test_failed_prerequisites_do_not_open_key(sandbox, monkeypatch, mutation):
    frozen, hand, _ = freeze(sandbox)
    fixed_sha = tool.sha(frozen)
    out = sandbox["tmp_path"] / "out.json"
    if mutation == "receipt":
        frozen.write_bytes(frozen.read_bytes() + b" ")
    elif mutation == "ratings":
        hand.write_bytes(hand.read_bytes() + b" ")
    elif mutation == "template":
        (sandbox["pack"] / "blind_hand_rating_template.csv").write_bytes(b"altered")
    else:
        out.write_bytes(b"historical")
    read_bytes = Path.read_bytes

    def guard(path):
        assert path != sandbox["key"], "key was read before the prerequisites passed"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guard)
    with pytest.raises((ValueError, FileExistsError)):
        summarize(sandbox, frozen, out, frozen_sha=fixed_sha)
    assert out.read_bytes() == b"historical" if mutation == "output" else not out.exists()


@pytest.mark.parametrize("mutation", ["sha", "same_arm_twice", "swapped_full_sha", "changed_canvas"])
def test_invalid_private_binding_cannot_produce_summary(sandbox, mutation):
    frozen, _, _ = freeze(sandbox)
    key_sha = None
    if mutation == "changed_canvas":
        (sandbox["eval_dir"] / "sft.canvas.png").write_bytes(b"broken")
    else:
        if mutation == "sha":
            sandbox["key_doc"]["extra"] = "tampered"
        elif mutation == "same_arm_twice":
            sandbox["mapping"]["CAND_A"] = "sft"
        else:
            sandbox["files"]["CAND_A"]["full_sha256"] = sandbox["files"]["CAND_B"]["full_sha256"]
        digest = put_json(sandbox["key"], sandbox["key_doc"])
        if mutation != "sha":
            sandbox["locked"]["key"] = digest
            key_sha = digest
    out = sandbox["tmp_path"] / "summary.json"
    with pytest.raises(ValueError):
        summarize(sandbox, frozen, out, key_sha=key_sha)
    assert not out.exists()


def test_paired_metrics_ignore_row_order_and_encoding(sandbox):
    first, hand, _ = freeze(sandbox)
    tmp = sandbox["tmp_path"]
    results = summarize(sandbox, first, tmp / "first.json")
    baseline = results["comparisons"]["validation_20"]["u01_vs_parent"]["hands"]
    assert (baseline["common"], baseline["appeared"], baseline["disappeared"], baseline["net"]) == (2, 1, 1, 0)
    assert (baseline["reference_assessable"], baseline["candidate_assessable"]) == (3, 2)
    assert baseline["coverage_warning"]
    sandbox["hands"].reverse()
    sandbox["interactions"].reverse()
    second, _, _ = freeze(sandbox, "reordered", suffix="json")
    assert summarize(sandbox, second, tmp / "second.json")["comparisons"] == results["comparisons"]
    put_csv(hand, sandbox["hands"])
    with pytest.raises(ValueError):
        summarize(sandbox, first, tmp / "third.json")


def test_entirely_unassessable_is_insufficient_evidence(sandbox):
    for row in sandbox["hands"]:
        row.update(dict.fromkeys(tool.DEFECTS, "na"))
        row.update(visibility_class="assignment_uncertain", miss_cause="ambiguous_slot",
                   structure_score_0_to_4="na")
    frozen, _, _ = freeze(sandbox)
    summary = summarize(sandbox, frozen, sandbox["tmp_path"] / "summary.json")
    result = summary["comparisons"]["validation_20"]["u01_vs_parent"]["hands"]
    assert result["evidence"] == "insufficient" and result["net"] is None


def test_no_contact_does_not_count_as_success(sandbox):
    sandbox["interactions"][1].update(contact_applicable="false", contact_interpenetration="na",
                                      structure_score_0_to_4="na")
    frozen, _, _ = freeze(sandbox)
    summary = summarize(sandbox, frozen, sandbox["tmp_path"] / "summary.json")
    contact = summary["comparisons"]["validation_20"]["u01_vs_parent"]["contact"]
    assert contact["candidate"] == {"yes": 0, "no": 1, "unknown": 0}
    assert contact["common_applicable"] == 0
    assert contact["penetration_on_common_applicable"]["net"] is None
