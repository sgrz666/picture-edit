"""Comprehensive offline CPU tests for Glimmer × HAD Stage 2 (blind review, pooling, dedup, training gate, scoring)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import blind_review
import eval_had
import had_stage2_common as common
import prepare_had
import replenish_pool
import review
import sample_vram_had
import train_had


def _make_distinct_image(seed_idx: int, size: tuple[int, int] = (512, 512)) -> Image.Image:
    """Create a deterministic patterned RGB image with a distinct dHash."""
    w, h = size
    im = Image.new("RGB", (w, h), ((seed_idx * 37) % 200 + 20, (seed_idx * 71) % 200 + 20, (seed_idx * 113) % 200 + 20))
    draw = ImageDraw.Draw(im)
    for k in range(6):
        x0 = ((seed_idx * 53 + k * 89) % (w - 80))
        y0 = ((seed_idx * 97 + k * 67) % (h - 80))
        x1 = x0 + 40 + ((seed_idx + k * 19) % 60)
        y1 = y0 + 40 + ((seed_idx * 3 + k * 23) % 60)
        col = ((seed_idx * 29 + k * 47) % 255, (seed_idx * 61 + k * 31) % 255, (seed_idx * 83 + k * 59) % 255)
        if (seed_idx + k) % 2 == 0:
            draw.rectangle([x0, y0, x1, y1], fill=col)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=col)
    return im


def _write_clean_crop(path: Path, seed_idx: int) -> tuple[str, str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = _make_distinct_image(seed_idx, size=(448, 448))
    im.save(path, pnginfo=PngInfo())
    file_sha = prepare_had.sha256(path)
    pix_sha = hashlib.sha256(im.tobytes()).hexdigest()
    dh = prepare_had.dhash(im)
    return file_sha, pix_sha, dh


def _make_verified_sample(
    root: Path,
    split: str,
    seed_idx: int,
    grade: str,
    *,
    reviewer_id: str = "R1",
    second_reviewer_id: str = "R2",
    hard_normal: bool = False,
    generator: str = "mj",
) -> dict:
    hid = f"H-{split.upper()[:2]}{seed_idx:08X}"
    crop_rel = f"images/{hid}-crop.png"
    crop_sha, pix_sha, _ = _write_clean_crop(root / crop_rel, seed_idx)
    return {
        "hand_id": hid,
        "split": split,
        "group": f"grp-{split}-{seed_idx:04d}",
        "source_sha256": f"src-{split}-{seed_idx:060d}",
        "source_dhash64": f"{(seed_idx * 0x101010101010101) & ((1 << 64) - 1):016x}",
        "source_size": [512, 512],
        "hand_box_xyxy": [100.0, 100.0, 220.0, 220.0],
        "crop_window_xyxy": [52.0, 52.0, 268.0, 268.0],
        "crop_size": [448, 448],
        "crop_image": crop_rel,
        "locator_image": f"images/{hid}-locator.png",
        "crop_sha256": crop_sha,
        "crop_pixels_sha256": pix_sha,
        "locator_sha256": f"loc-{seed_idx:060d}",
        "answer_crop_sha256": crop_sha,
        "protocol_version": common.PROTOCOL_VERSION,
        "human_verified": True,
        "localization_status": "matched",
        "structure_grade": grade,
        "hard_normal": hard_normal,
        "hard_normal_tags": ["holding"] if hard_normal else [],
        "reviewer_id": reviewer_id,
        "second_reviewer_verified": grade == "C",
        "second_reviewer_id": second_reviewer_id if grade == "C" else None,
        "adjudicator_id": None,
        "adjudication_status": "agreed",
        "visibility": "clear",
        "occlusion": "none",
        "blur_defocus": "sharp",
        "visible_neighbor_hand": "no",
        "appearance": "natural",
        "visible_evidence": "清晰可见手掌与手指。",
        "defect_location": "示指与中指" if grade == "C" else "",
        "visible_contradiction": "两根指骨链无遮挡融合" if grade == "C" else "",
        "occlusion_exclusion": "无遮挡物，轮廓清晰可见融合" if grade == "C" else "",
        "generator": generator,
        "hand_short_side_bin": "ge80",
    }


def _make_submitted_response(
    cand: dict,
    *,
    reviewer_id: str = "R1",
    review_role: str = "primary",
    step1_selection: str = "point_clicked",
    click_xy: list[float] | None = None,
    localization_status: str = "matched",
    grade: str | None = "A",
    rework_note: str = "",
    hard_tags: list[str] | None = None,
    visible_neighbor_hand: str = "no",
    defect_location: str = "",
    visible_contradiction: str = "",
    occlusion_exclusion: str = "",
) -> dict:
    row = common.make_blank_response_row(cand)
    row.update({
        "reviewer_id": reviewer_id,
        "review_role": review_role,
        "submitted": True,
        "step1_crop_selection": step1_selection,
        "step1_click_xy": [224.0, 224.0] if (step1_selection == "point_clicked" and click_xy is None) else click_xy,
        "step1_saved_at": "2027-01-02T09:00:00Z",
        "localization_status": localization_status,
        "rework_required": localization_status != "matched",
        "rework_note": rework_note,
        "structure_grade": grade,
        "hard_normal_tags": hard_tags or [],
        "visibility": "clear" if localization_status == "matched" else None,
        "occlusion": "none" if localization_status == "matched" else None,
        "blur_defocus": "sharp" if localization_status == "matched" else None,
        "visible_neighbor_hand": visible_neighbor_hand if localization_status == "matched" else None,
        "appearance": "natural" if localization_status == "matched" else None,
        "visible_evidence": "手腕与掌缘清晰可见。" if localization_status == "matched" else "",
        "defect_location": defect_location,
        "visible_contradiction": visible_contradiction,
        "occlusion_exclusion": occlusion_exclusion,
        "submitted_at": "2027-01-02T09:01:00Z",
    })
    return row


class FakeTokenizer:
    """Minimal deterministic tokenizer mirroring Glimmer's exact 5-token JSON and EOT layout."""

    VOCAB = {
        "<|bos|>": 1,
        "<|user|>": 2,
        "<|image|>": train_had.IMAGE_TOKEN_ID,
        "<|prompt|>": 10,
        "<|assistant|>": 20,
        "<|thought_empty|>": 21,
        '{"label":"': 7564,
        "A": 45,
        "B": 46,
        "C": 47,
        "D": 48,
        '"}': 17223,
        "<|eot|>": 200008,
    }
    INV = {v: k for k, v in VOCAB.items()}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.VOCAB[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text.startswith('{"label":"') and text.endswith('"}') and len(text) == 13:
            return [7564, self.VOCAB[text[10]], 17223]
        if text == '{"label":"':
            return [7564]
        raise ValueError(f"Unsupported fake text: {text!r}")

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.INV[i] for i in ids)


class FakeGlimmerProcessor:
    """Deterministic fake processor reproducing Glimmer's exact template and image token layout."""

    def __init__(self):
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(
        self,
        turns,
        *,
        tokenize: bool = False,
        reasoning_effort: str = "low",
        current_date: str = "",
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False and reasoning_effort == "low" and current_date == ""
        user_text = turns[0]["content"][1]["text"]
        assert user_text == common.GLIMMER_PROMPT
        base = "<|bos|><|user|><|img_placeholder|><|prompt|><|assistant|>"
        if add_generation_prompt:
            return base
        return base + "<|thought_empty|>" + turns[1]["content"] + "<|eot|>"

    def __call__(self, *, text: str, images, do_resize: bool = False, return_tensors: str = "pt", add_special_tokens: bool = False):
        assert do_resize is False and add_special_tokens is False and len(images) == 1
        prefix_tokens = [1, 2] + [train_had.IMAGE_TOKEN_ID] * 256 + [10, 20, 21]
        tail_str = text.split("<|thought_empty|>", 1)[1]
        if tail_str == '{"label":"':
            ids = prefix_tokens + [7564]
        elif tail_str.endswith("<|eot|>"):
            body = tail_str[: -len("<|eot|>")]
            ids = prefix_tokens + self.tokenizer.encode(body) + [200008]
        else:
            raise ValueError(f"Unexpected rendered tail: {tail_str!r}")
        t_ids = torch.tensor([ids], dtype=torch.long)
        return {
            "input_ids": t_ids,
            "attention_mask": torch.ones_like(t_ids),
            "pixel_values": torch.zeros((1024, 16), dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, 32, 32]], dtype=torch.long),
        }


class StageTwoTests(unittest.TestCase):
    def _build_blind_fixture(self, tmp: Path):
        dataset = tmp / "dataset"
        assets = tmp / "stage1_review"
        (assets / "images").mkdir(parents=True)
        (dataset / "images" / "train_ALL").mkdir(parents=True)
        candidates = []
        originals = []
        population = []
        origins = ["severe"] * 6 + ["mild"] * 6 + ["unannotated"] * 6
        gens = ["mj", "sdxl", "dalle3", "dalle2"]
        for i, origin in enumerate(origins):
            img_rel = f"images/train_ALL/{gens[i % 4]}_{i:08d}.png"
            raw_im = _make_distinct_image(100 + i, (512, 512))
            raw_im.save(dataset / img_rel)
            src_sha = prepare_had.sha256(dataset / img_rel)
            box = [120.0, 120.0, 240.0, 240.0]
            hid = review.anonymous_id(common.SEED, {"source_sha256": src_sha}, box)
            crop_im, window = review.square_crop(raw_im, box)
            crop_path = assets / "images" / f"{hid}-crop.png"
            loc_path = assets / "images" / f"{hid}-locator.png"
            crop_im.save(crop_path, pnginfo=PngInfo())
            review.locator(raw_im, box).save(loc_path, pnginfo=PngInfo())
            candidates.append({
                "hand_id": hid,
                "split": "train",
                "group": f"grp-{i:04d}",
                "source_sha256": src_sha,
                "source_size": [512, 512],
                "hand_box_xyxy": box,
                "hand_box_status": "draft_pending_human_localization",
                "crop_window_xyxy": window,
                "crop_size": [448, 448],
                "crop_sha256": prepare_had.sha256(crop_path),
                "crop_pixels_sha256": hashlib.sha256(crop_im.tobytes()).hexdigest(),
                "locator_sha256": prepare_had.sha256(loc_path),
                "crop_image": f"images/{hid}-crop.png",
                "locator_image": f"images/{hid}-locator.png",
                "annotation_version": "test",
            })
            originals.append({
                "hand_id": hid,
                "source": origin,
                "image": img_rel,
                "generator": gens[i % 4],
                "annotation": f"annotations/train_ALL/{gens[i % 4]}_{i:08d}.json",
                "annotation_sha256": f"ann-{i:060d}",
                "original_hand_instance_id": 1 if origin != "unannotated" else None,
                "original_hand_box_xyxy": box if origin != "unannotated" else None,
                "original_level": origin if origin != "unannotated" else None,
                "hand_box_method": "sdpose_retained_after_ai_review",
                "evidence": {
                    "target": "双手交叠握持工具，轻微失焦" if i % 3 == 0 else "常规单手可见",
                    "supervisor_note": "敏感监工内部备注不可泄漏",
                },
                "human_localization": "pending",
                "human_structure_label": None,
            })
            local_hands = []
            if origin != "unannotated":
                local_hands.append({"instance_id": 1, "level": origin, "box": box})
                if i % 2 == 0:
                    local_hands.append({"instance_id": 2, "level": "severe", "box": [250.0, 120.0, 340.0, 220.0]})
            population.append({
                "corpus": "train_ALL",
                "image": img_rel,
                "generator": gens[i % 4],
                "size": [512, 512],
                "source_sha256": src_sha,
                "dhash64": prepare_had.dhash(raw_im),
                "local_hands": local_hands,
                "global_hand_issue": False,
                "split": "train",
                "group": f"grp-{i:04d}",
                "exclusions": [],
            })

        cand_path = tmp / "candidates.jsonl"
        orig_path = tmp / "original_labels.jsonl"
        pop_path = tmp / "population.jsonl"
        prepare_had.write_rows(cand_path, candidates)
        prepare_had.write_rows(orig_path, originals)
        prepare_had.write_rows(pop_path, population)
        return dataset, assets, cand_path, orig_path, pop_path, candidates, originals

    def test_blind_export_calibration_and_zero_leak_html(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, assets, cand_p, orig_p, pop_p, _, _ = self._build_blind_fixture(tmp)
            out = tmp / "stage2"
            res = blind_review.export_blind_review(
                candidates_path=cand_p,
                original_labels_path=orig_p,
                assets_root=assets,
                output_dir=out,
                split_name="train",
                batch_label="测试批 18 手",
                population_path=pop_p,
                calibration_per_origin=4,
            )
            self.assertTrue(res["html_verification"]["html_verified"])
            self.assertEqual(res["review_summary"]["calibration_batch_size"], 12)
            self.assertEqual(res["review_summary"]["remaining_batch_size"], 6)
            calib = json.loads((out / "audit" / "train_calibration_selection.json").read_text(encoding="utf-8"))
            self.assertEqual(calib["origin_counts"], {"severe": 4, "mild": 4, "unannotated": 4})

            html = (out / "review" / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("敏感监工内部备注不可泄漏", html)
            self.assertNotIn("mj_00000000.png", html)
            blank = prepare_had.read_rows(out / "review" / "blank.jsonl")
            self.assertEqual(len(blank), 18)
            self.assertTrue(all(not r["submitted"] and r["structure_grade"] is None and r["reviewer_id"] is None for r in blank))
            self.assertEqual((out / "audit" / "responses.jsonl").read_text(encoding="utf-8"), "")
            summary = res["review_summary"]
            for origin in ("severe", "mild", "unannotated"):
                self.assertEqual(summary["origin_to_final_counts"][origin]["row_total"], 6)
                self.assertEqual(summary["origin_to_final_counts"][origin]["unreviewed"], 6)

    def test_intake_rules_dual_review_conflict_rework_and_rebox_invalidation(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dataset, assets, cand_p, orig_p, pop_p, _, _ = self._build_blind_fixture(tmp)
            out = tmp / "stage2"
            res = blind_review.export_blind_review(
                candidates_path=cand_p,
                original_labels_path=orig_p,
                assets_root=assets,
                output_dir=out,
                split_name="train",
                batch_label="测试批",
                population_path=pop_p,
            )
            cands = res["ordered_candidates"]
            origs = res["ordered_originals"]
            cands_file = out / "train_candidates.jsonl"
            origs_file = out / "audit" / "train_original_labels.jsonl"
            prepare_had.write_rows(cands_file, cands)
            prepare_had.write_rows(origs_file, origs)

            # 1. Reject AI reviewer ID.
            bad_ai = _make_submitted_response(cands[0], reviewer_id="gemini_prelabel", grade="A")
            with self.assertRaisesRegex(ValueError, "reviewer_id"):
                blind_review.validate_submitted_response(bad_ai)

            # 2. Reject localization failure graded as D!
            bad_loc_d = _make_submitted_response(
                cands[0], localization_status="wrong_target", grade="D", rework_note="点错手"
            )
            with self.assertRaisesRegex(ValueError, "never D"):
                blind_review.validate_submitted_response(bad_loc_d)

            # 3. Reject grade C missing mandatory 3 fields.
            bad_c = _make_submitted_response(cands[0], grade="C", defect_location="示指")
            with self.assertRaisesRegex(ValueError, "visible_contradiction"):
                blind_review.validate_submitted_response(bad_c)

            # 4. Valid mixed responses:
            #    cands[0]: A (hard_normal) -> confirmed by single reviewer R1
            #    cands[1]: C by R1 only -> stays pending_second_review (NOT in confirmed!)
            #    cands[2]: C by R1 and R2 -> confirmed C!
            #    cands[3]: R1 says A, R2 says B -> review (conflict, goes to rejections!)
            #    cands[4]: localization box_offset -> localization_failed (goes to rejections!)
            #    cands[5]: A by R1, then reboxed -> old crop_sha256 response invalidated!
            r_list = [
                _make_submitted_response(cands[0], reviewer_id="R1", grade="A", hard_tags=["holding"]),
                _make_submitted_response(
                    cands[1], reviewer_id="R1", grade="C",
                    defect_location="中指", visible_contradiction="无遮挡断端", occlusion_exclusion="掌面朝向镜头无遮挡"
                ),
                _make_submitted_response(
                    cands[2], reviewer_id="R1", grade="C",
                    defect_location="无名指", visible_contradiction="两指骨链融合", occlusion_exclusion="指根分开无遮挡"
                ),
                _make_submitted_response(
                    cands[2], reviewer_id="R2", review_role="secondary", grade="C",
                    defect_location="无名指", visible_contradiction="明显粘连分叉", occlusion_exclusion="背景干净无遮挡"
                ),
                _make_submitted_response(cands[3], reviewer_id="R1", grade="A"),
                _make_submitted_response(cands[3], reviewer_id="R2", review_role="secondary", grade="B"),
                _make_submitted_response(
                    cands[4], reviewer_id="R1", localization_status="box_offset", grade=None, rework_note="黄框偏左未包手腕"
                ),
                _make_submitted_response(cands[5], reviewer_id="R1", grade="A"),
            ]
            # Rebox cands[5] BEFORE resolving so old answer is stale!
            lineage = blind_review.apply_rebox(
                candidates_path=cands_file,
                original_labels_path=origs_file,
                review_dir=out / "review",
                rebox_history_path=out / "audit" / "rebox_history.jsonl",
                dataset_root=dataset,
                hand_id=cands[5]["hand_id"],
                new_box_xyxy=[130.0, 125.0, 255.0, 250.0],
                reason="补全手腕区域",
                actor="R1",
            )
            self.assertNotEqual(lineage["old_crop_sha256"], lineage["new_crop_sha256"])

            inc_file = tmp / "incoming.jsonl"
            prepare_had.write_rows(inc_file, r_list)
            summary = blind_review.ingest_responses(
                candidates_path=cands_file,
                original_labels_path=origs_file,
                responses_store_path=out / "audit" / "responses.jsonl",
                incoming_paths=[inc_file],
                output_confirmed_path=out / "train.jsonl",
                output_rejections_path=out / "rejections.jsonl",
                output_counts_path=out / "review_counts.json",
                split_name="train",
                population_path=pop_p,
            )
            confirmed = prepare_had.read_rows(out / "train.jsonl")
            rejected = prepare_had.read_rows(out / "rejections.jsonl")
            self.assertEqual([r["hand_id"] for r in confirmed], [cands[0]["hand_id"], cands[2]["hand_id"]])
            self.assertEqual(summary["confirmed_grades"], {"A": 1, "B": 0, "C": 1, "D": 0})
            self.assertEqual(summary["status_counts"]["pending_second_review"], 1)
            self.assertEqual(summary["status_counts"]["review"], 1)
            self.assertEqual(summary["status_counts"]["localization_failed"], 1)
            self.assertEqual(summary["stale_crop_hash_responses_invalidated"], 1)
            self.assertEqual(summary["hard_normal_a_count"], 1)
            self.assertEqual(len(rejected), 2)
            # Row totals must equal original candidate counts (6 each)!
            for origin in ("severe", "mild", "unannotated"):
                self.assertEqual(summary["origin_to_final_counts"][origin]["row_total"], 6)

    def test_training_validation_rejects_all_five_hazard_classes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tr_assets = tmp / "tr"
            dv_assets = tmp / "dv"
            train_rows = [
                _make_verified_sample(tr_assets, "train", 1, "A", hard_normal=True),
                _make_verified_sample(tr_assets, "train", 2, "C"),
            ]
            dev_rows = [
                _make_verified_sample(dv_assets, "dev", 11, "A"),
                _make_verified_sample(dv_assets, "dev", 12, "C"),
            ]
            usage_closed = tmp / "usage_closed.json"
            prepare_had.write_json(usage_closed, common.build_usage_document(tmp / "missing_dataset"))
            usage_open = tmp / "usage_open.json"
            open_doc = common.build_usage_document(tmp / "missing_dataset")
            open_doc["training_authorization"] = "verified"
            open_doc["training_gate"] = "open"
            prepare_had.write_json(usage_open, open_doc)

            # Sealed test lock with non-overlapping entry.
            sealed_lock = tmp / "sealed_test_lock.jsonl"
            prepare_had.write_rows(sealed_lock, [{
                "group": "grp-sealed-9999",
                "source_sha256": "src-sealed-" + "9" * 53,
                "dhash64": "ffffffffffffffff",
            }])
            splits_lock = tmp / "splits.lock.json"
            prepare_had.write_json(splits_lock, {
                "population_inventory": str(tmp / "no_pop"),
                "pools": {"sealed_test": {"lock_file": str(sealed_lock)}},
            })

            # 0. Closed usage.json gate blocks training.
            with self.assertRaisesRegex(ValueError, "training gate is closed"):
                train_had.validate_datasets(
                    train_rows=train_rows, dev_rows=dev_rows,
                    train_assets_root=tr_assets, dev_assets_root=dv_assets,
                    splits_lock_path=splits_lock, usage_path=usage_closed, enforce_usage_gate=True,
                )

            # Valid baseline passes when usage gate is open.
            tr_ok, dv_ok, summary = train_had.validate_datasets(
                train_rows=train_rows, dev_rows=dev_rows,
                train_assets_root=tr_assets, dev_assets_root=dv_assets,
                splits_lock_path=splits_lock, usage_path=usage_open, enforce_usage_gate=True,
            )
            self.assertEqual((len(tr_ok), len(dv_ok), summary["cross_split_contamination"]), (2, 2, 0))

            # 1. Wrong image (altered pixels on disk).
            _write_clean_crop(tr_assets / train_rows[0]["crop_image"], 999)
            with self.assertRaisesRegex(ValueError, "Wrong image file SHA256"):
                train_had.validate_datasets(
                    train_rows=train_rows, dev_rows=dev_rows,
                    train_assets_root=tr_assets, dev_assets_root=dv_assets,
                    usage_path=usage_open, enforce_usage_gate=True,
                )
            _write_clean_crop(tr_assets / train_rows[0]["crop_image"], 1)  # restore

            # 2. Duplicate ID.
            with self.assertRaisesRegex(ValueError, "Duplicate hand_id"):
                train_had.validate_datasets(
                    train_rows=[train_rows[0], dict(train_rows[0])], dev_rows=dev_rows,
                    train_assets_root=tr_assets, dev_assets_root=dv_assets,
                    usage_path=usage_open, enforce_usage_gate=True,
                )

            # 3. Stale crop answer (answer_crop_sha256 != crop_sha256).
            stale = dict(train_rows[0], answer_crop_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "Stale or missing crop hash"):
                train_had.validate_datasets(
                    train_rows=[stale, train_rows[1]], dev_rows=dev_rows,
                    train_assets_root=tr_assets, dev_assets_root=dv_assets,
                    usage_path=usage_open, enforce_usage_gate=True,
                )

            # 4a. Unverified sample.
            unverified = dict(train_rows[0], human_verified=False)
            with self.assertRaisesRegex(ValueError, "Unverified sample"):
                train_had.validate_datasets(
                    train_rows=[unverified, train_rows[1]], dev_rows=dev_rows,
                    train_assets_root=tr_assets, dev_assets_root=dv_assets,
                    usage_path=usage_open, enforce_usage_gate=True,
                )

            # 4b. Single-reviewer C sample lacking second independent reviewer.
            single_c = dict(train_rows[1], second_reviewer_verified=False, second_reviewer_id=None)
            with self.assertRaisesRegex(ValueError, "independent second human"):
                train_had.validate_datasets(
                    train_rows=[train_rows[0], single_c], dev_rows=dev_rows,
                    train_assets_root=tr_assets, dev_assets_root=dv_assets,
                    usage_path=usage_open, enforce_usage_gate=True,
                )

            # 5a. Cross-split contamination between train and dev (shared prompt group).
            leaked_dev = dict(dev_rows[0], group=train_rows[0]["group"])
            with self.assertRaisesRegex(ValueError, "Cross-split contamination"):
                train_had.validate_datasets(
                    train_rows=train_rows, dev_rows=[leaked_dev, dev_rows[1]],
                    train_assets_root=tr_assets, dev_assets_root=dv_assets,
                    usage_path=usage_open, enforce_usage_gate=True,
                )

            # 5b. Cross-split contamination against sealed test lock!
            leaked_sealed = dict(train_rows[0], group="grp-sealed-9999")
            with self.assertRaisesRegex(ValueError, "Sealed test group contamination"):
                train_had.validate_datasets(
                    train_rows=[leaked_sealed, train_rows[1]], dev_rows=dev_rows,
                    train_assets_root=tr_assets, dev_assets_root=dv_assets,
                    splits_lock_path=splits_lock, usage_path=usage_open, enforce_usage_gate=True,
                )

    def test_formatter_exact_json_label_mask_and_answer_free_inference_prefix(self):
        proc = FakeGlimmerProcessor()
        formatter = train_had.GlimmerHandFormatter(proc)
        img = Image.new("RGB", (448, 448), (128, 128, 128))

        for label in common.VALID_LABELS:
            batch = formatter.build_training_batch(img, label, dtype=torch.bfloat16)
            unmasked = batch["labels"][0][batch["labels"][0] != -100].tolist()
            decoded = proc.tokenizer.decode(unmasked, skip_special_tokens=False)
            self.assertEqual(decoded, f'{{"label":"{label}"}}')
            self.assertEqual(int((batch["input_ids"] == train_had.IMAGE_TOKEN_ID).sum()), 256)
            self.assertEqual(batch["pixel_values"].dtype, torch.bfloat16)

        prefix_batch, choice_ids = formatter.build_inference_prefix(img, dtype=torch.bfloat16)
        self.assertEqual(choice_ids, {"A": 45, "B": 46, "C": 47, "D": 48})
        prefix_ids = prefix_batch["input_ids"][0].tolist()
        self.assertEqual(prefix_ids[-1], 7564)
        self.assertNotIn(prefix_ids[-1], choice_ids.values())
        self.assertFalse(any(tok in choice_ids.values() for tok in prefix_ids[-5:]))

    def test_dedup_audit_catches_cross_split_crop_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tr_dir = tmp / "tr"
            dv_dir = tmp / "dv"
            s1 = _make_verified_sample(tr_dir, "train", 1, "A")
            s2 = _make_verified_sample(dv_dir, "dev", 1, "A")  # Identical image pixels!
            s2["hand_id"] = "H-DEV-CLONE"
            s2["group"] = "grp-dev-unique"
            s2["source_sha256"] = "src-dev-unique-" + "2" * 49

            pop_p = tmp / "population.jsonl"
            prepare_had.write_rows(pop_p, [
                {"source_sha256": s1["source_sha256"], "dhash64": "0123456789abcdef", "exclusions": []},
                {"source_sha256": s2["source_sha256"], "dhash64": "fedcba9876543210", "exclusions": []},
            ])
            sealed_p = tmp / "sealed.jsonl"
            prepare_had.write_rows(sealed_p, [])
            tr_m = tmp / "train.jsonl"
            dv_m = tmp / "dev.jsonl"
            prepare_had.write_rows(tr_m, [s1])
            prepare_had.write_rows(dv_m, [s2])
            with self.assertRaisesRegex(ValueError, "Dedup audit failed"):
                replenish_pool.dedup_audit(
                    split_specs=[("train", tr_m, tr_dir), ("dev", dv_m, dv_dir)],
                    population_path=pop_p,
                    sealed_lock_path=sealed_p,
                    output_path=tmp / "dedup.json",
                )

    def test_stage4_scoring_bootstrap_checkpoint_gate_and_shuffle_diagnostic(self):
        base_preds = []
        lora_preds = []
        # 60 A, 10 B, 40 C, 10 D (exact Stage 4 sealed test layout)
        idx = 0
        for truth, count in (("A", 60), ("B", 10), ("C", 40), ("D", 10)):
            for k in range(count):
                idx += 1
                base_p = "C" if (truth == "C" and k < 18) else ("A" if truth != "D" else "D")
                if truth == "A" and k < 4:
                    base_p = "C"
                lora_p = base_p
                if truth == "C" and 18 <= k < 26:
                    lora_p = "C"  # +8 rescued severe -> 26/40!
                if truth == "A" and 4 <= k < 6:
                    lora_p = "B"  # +2 normal FP -> 6/60 total!
                if truth == "B" and k < 2:
                    lora_p = "D"  # 2 assessable abstentions
                logits_b = {c: (5.0 if c == base_p else 0.0) for c in common.VALID_LABELS}
                logits_l = {c: (5.0 if c == lora_p else 0.0) for c in common.VALID_LABELS}
                row_meta = {
                    "hand_id": f"H-{idx:04d}",
                    "group": f"g-{idx:04d}",
                    "structure_grade": truth,
                    "hard_normal": (truth == "A" and k < 30),
                    "generator": "mj" if k % 2 == 0 else "sdxl",
                    "hand_short_side_bin": "ge80",
                    "visible_neighbor_hand": "no" if k % 3 == 0 else "yes_same_person",
                    "occlusion": "none",
                }
                base_preds.append({**row_meta, "logits": logits_b, "greedy_text": f'{{"label":"{base_p}"}}'})
                lora_preds.append({**row_meta, "logits": logits_l, "greedy_text": f'{{"label":"{lora_p}"}}'})

        comp = eval_had.compare_paired_predictions(base_preds, lora_preds, bootstrap_iters=200, seed=20270101)
        self.assertEqual(comp["base"]["severe_recall"]["numerator"], 18)
        self.assertEqual(comp["lora"]["severe_recall"]["numerator"], 26)
        self.assertEqual(comp["net_severe_gain_count"], 8)
        self.assertEqual(comp["lora"]["normal_false_positive"]["numerator"], 6)
        self.assertEqual(comp["net_normal_fp_delta_count"], 2)
        self.assertEqual(comp["lora"]["assessable_abstention"]["numerator"], 2)
        self.assertTrue(comp["sealed_test_gate_check"]["all_passed"])
        self.assertEqual(len(comp["rescued_severe"]), 8)
        self.assertEqual(len(comp["newly_false_positive_normal"]), 2)

        # Dev checkpoint selector gate: step 25 fails FP (>2), step 50 passes -> picks step 50.
        sel = eval_had.select_dev_checkpoint([
            {
                "step": 25,
                "adapter_sha256": "aaa",
                "metrics": {
                    "severe_recall": {"numerator": 20, "denominator": 24, "rate": 20 / 24},
                    "normal_false_positive": {"numerator": 3, "denominator": 24, "rate": 3 / 24},
                    "assessable_abstention": {"numerator": 2, "denominator": 54, "rate": 2 / 54},
                },
            },
            {
                "step": 50,
                "adapter_sha256": "bbb",
                "metrics": {
                    "severe_recall": {"numerator": 18, "denominator": 24, "rate": 18 / 24},
                    "normal_false_positive": {"numerator": 2, "denominator": 24, "rate": 2 / 24},
                    "assessable_abstention": {"numerator": 4, "denominator": 54, "rate": 4 / 54},
                },
            },
        ])
        self.assertTrue(sel["sealed_test_authorized"])
        self.assertEqual(sel["selected"]["step"], 50)
        self.assertEqual(len(sel["rejected"]), 1)

        # Same-generator same-scale shuffle diagnostic preserves strata while swapping images.
        shuffled = eval_had.shuffle_within_stratum(
            [{"hand_id": f"H{i}", "generator": "mj", "hand_short_side_bin": "ge80", "crop_image": f"img{i}.png"} for i in range(6)]
        )
        self.assertTrue(all(row["crop_image"] != f"img{i}.png" for i, row in enumerate(shuffled)))

    def test_vram_sampler_cmdline_check_matches_train_had(self):
        self.assertTrue(sample_vram_had.verify_cmdline_matches(b"/usr/bin/python\0scripts/train_had.py\0--epochs\04\0"))
        self.assertFalse(sample_vram_had.verify_cmdline_matches(b"/usr/bin/python\0scripts/single_30b.py\0"))

    def test_adjudicator_resolves_disagreement_and_enters_confirmed_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, assets, cand_p, orig_p, pop_p, _, _ = self._build_blind_fixture(tmp)
            out = tmp / "stage2"
            res = blind_review.export_blind_review(
                candidates_path=cand_p,
                original_labels_path=orig_p,
                assets_root=assets,
                output_dir=out,
                split_name="train",
                batch_label="裁定测试",
                population_path=pop_p,
            )
            cands = res["ordered_candidates"]
            origs = res["ordered_originals"]
            responses = [
                _make_submitted_response(cands[0], reviewer_id="R1", review_role="primary", grade="A"),
                _make_submitted_response(cands[0], reviewer_id="R2", review_role="secondary", grade="B"),
                _make_submitted_response(
                    cands[0], reviewer_id="R3", review_role="adjudicator", grade="C",
                    defect_location="拇指根部", visible_contradiction="明显多出指根分叉",
                    occlusion_exclusion="掌面完整无遮挡",
                ),
            ]
            confirmed, rejections, summary = blind_review.resolve_reviews(
                cands, origs, responses, split_name="train"
            )
            self.assertEqual(len(confirmed), 1)
            self.assertEqual(confirmed[0]["structure_grade"], "C")
            self.assertEqual(confirmed[0]["adjudication_status"], "adjudicated")
            self.assertEqual(confirmed[0]["adjudicator_id"], "R3")
            self.assertEqual(len(rejections), 0)
            self.assertEqual(summary["disagreement_hands"], 1)
            self.assertEqual(summary["confirmed_grades"]["C"], 1)

    def test_pool_lock_and_cross_pool_isolation_catch_dhash_leak(self):
        tr = [{"group": "g1", "source_sha256": "s1", "dhash64": "0000000000000000", "local_hands": [], "generator": "mj"}]
        dv = [{"group": "g2", "source_sha256": "s2", "dhash64": "ffffffffffffffff", "local_hands": [], "generator": "mj"}]
        ts = [{"group": "g3", "source_sha256": "s3", "dhash64": "0000000000000003", "local_hands": [], "generator": "mj"}]
        with self.assertRaisesRegex(ValueError, "Cross-pool isolation check failed"):
            replenish_pool.verify_cross_pool_isolation(tr, dv, ts, max_distance=4)
        ts_clean = [{"group": "g3", "source_sha256": "s3", "dhash64": "0f0f0f0f0f0f0f0f", "local_hands": [], "generator": "mj"}]
        iso = replenish_pool.verify_cross_pool_isolation(tr, dv, ts_clean, max_distance=4)
        self.assertEqual(iso["full_image_dhash_le4_overlaps"], {"train_vs_dev": 0, "train_vs_test": 0, "dev_vs_test": 0})

    def test_pool_sampler_strict_control_crop_and_single_hand_positive_preference(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "images" / "train_ALL").mkdir(parents=True)
            (tmp / "annotations" / "train_ALL").mkdir(parents=True)
            # Create 3 images:
            # 0: unannotated control with one hand [100,100,200,200] AND an adjacent HAD hand at [210,110,260,160] (intersects 1.8x crop!) -> MUST reject!
            # 1: clean unannotated control with hand [100,100,200,200], no HAD hands -> MUST accept!
            # 2: severe hand with NO other HAD hands (isolated) -> MUST prefer over multi-hand!
            # 3: severe hand WITH another HAD hand in crop window.
            rows = []
            for idx, (local_hands, prompt_txt) in enumerate([
                ([{"instance_id": 9, "level": "severe", "box": [210.0, 110.0, 260.0, 160.0]}], "holding cup"),
                ([], "holding cup"),
                ([{"instance_id": 1, "level": "severe", "box": [120.0, 120.0, 220.0, 220.0]}], "portrait"),
                (
                    [
                        {"instance_id": 1, "level": "severe", "box": [120.0, 120.0, 220.0, 220.0]},
                        {"instance_id": 2, "level": "severe", "box": [240.0, 120.0, 320.0, 220.0]},
                    ],
                    "two hands",
                ),
            ]):
                rel_img = f"images/train_ALL/mj_{idx:08d}.png"
                rel_ann = f"annotations/train_ALL/mj_{idx:08d}.json"
                im = _make_distinct_image(500 + idx, (512, 512))
                im.save(tmp / rel_img)
                ann_bytes = json.dumps({"image": {"prompt": prompt_txt}}).encode("utf-8")
                (tmp / rel_ann).write_bytes(ann_bytes)
                rows.append({
                    "corpus": "train_ALL",
                    "image": rel_img,
                    "annotation": rel_ann,
                    "annotation_sha256": hashlib.sha256(ann_bytes).hexdigest(),
                    "generator": "mj",
                    "size": [512, 512],
                    "source_sha256": prepare_had.sha256(tmp / rel_img),
                    "dhash64": prepare_had.dhash(im),
                    "local_hands": local_hands,
                    "global_hand_issue": False,
                    "split": "dev",
                    "group": f"dev-grp-{idx}",
                    "exclusions": [],
                })

            prior_poses = [
                {
                    "image": r["image"],
                    "source_sha256": r["source_sha256"],
                    "hands": [{"box": [120.0, 120.0, 220.0, 220.0], "side": "right", "person_index": 0, "valid_joints": 18, "valid_fingertips": 3, "wrist": [170.0, 210.0]}],
                    "raw_persons_detected": 1,
                    "fg_persons_detected": 1,
                }
                for r in rows
            ]
            pose_log_p = tmp / "poses.jsonl"
            with pose_log_p.open("w", encoding="utf-8") as pose_log:
                sampler = replenish_pool.PoolSampler(
                    dataset_root=tmp,
                    split_name="dev",
                    pool_rows=rows,
                    other_pool_rows=[],
                    sealed_lock_rows=[],
                    existing_manifests=[],
                    existing_crop_hashes=set(),
                    existing_crop_dhashes=[],
                    sdpose_module=None,
                    sdpose_runtime=None,
                    np_module=None,
                    pose_log=pose_log,
                    prior_pose_rows=prior_poses,
                    seed=common.SEED,
                    prefer_single_hand_positives=True,
                )
                stats = sampler.sample(severe_target=1, mild_target=0, unannotated_target=1, max_attempts_per_generator=10)
            self.assertEqual(stats["selected"], {"severe": 1, "unannotated": 1})
            picked_imgs = {c.kind: c.row["image"] for c in sampler.matches}
            # Must pick clean control (idx 1, NOT idx 0 whose crop intersects HAD box) and isolated severe (idx 2, NOT idx 3)!
            self.assertEqual(picked_imgs["unannotated"], "images/train_ALL/mj_00000001.png")
            self.assertEqual(picked_imgs["severe"], "images/train_ALL/mj_00000002.png")

    def test_bf16_lock_file_matches_expected_12_shard_digest(self):
        lock_path = train_had.DEFAULT_BF16_LOCK
        self.assertTrue(lock_path.is_file())
        raw = lock_path.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), train_had.BF16_LOCK_SHA256)
        manifest = json.loads(raw)
        lines = [
            f"{row['sha256']}  {row['path']}\n"
            for row in sorted(manifest["files"], key=lambda r: r["path"])
            if row["path"].endswith(".safetensors")
        ]
        self.assertEqual(len(lines), 12)
        self.assertEqual(hashlib.sha256("".join(lines).encode("utf-8")).hexdigest(), common.BF16_SHARDS_MANIFEST_SHA256)

    @unittest.skipUnless(
        train_had.DEFAULT_MODEL_DIR.is_dir() and os.environ.get("RUN_REAL_GLIMMER_CPU_TESTS") == "1",
        "Runs on sg CPU with local Glimmer 1.5 30B processor",
    )
    def test_real_glimmer_processor_tokens_mask_and_prefix_on_cpu(self):
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(train_had.DEFAULT_MODEL_DIR, local_files_only=True, trust_remote_code=False)
        formatter = train_had.GlimmerHandFormatter(proc)
        img = Image.new("RGB", (448, 448), (128, 128, 128))
        for lab in common.VALID_LABELS:
            batch = formatter.build_training_batch(img, lab, dtype=torch.bfloat16)
            self.assertEqual(batch["input_ids"].shape, (1, 482))
            self.assertEqual(int((batch["input_ids"] == train_had.IMAGE_TOKEN_ID).sum()), 256)
            self.assertEqual(int((batch["labels"] != -100).sum()), 5)
            unmasked = batch["labels"][0][batch["labels"][0] != -100].tolist()
            self.assertEqual(proc.tokenizer.decode(unmasked, skip_special_tokens=False), f'{{"label":"{lab}"}}')

        prefix_batch, choice_ids = formatter.build_inference_prefix(img, dtype=torch.bfloat16)
        self.assertEqual(choice_ids, {"A": 45, "B": 46, "C": 47, "D": 48})
        self.assertEqual(prefix_batch["input_ids"].shape, (1, 479))

    @unittest.skipUnless(
        Path("/data/shangguanrz/pic-edit-experiments/RL/Glimmer手部缺陷识别INT8联合微调可行性验证-20261231/random-base").is_dir()
        and os.environ.get("RUN_REAL_GLIMMER_CPU_TESTS") == "1",
        "Runs on sg CPU with local tiny random-base Glimmer fixture",
    )
    def test_tiny_glimmer_bf16_lora_grad_accum_and_resume_replay_on_cpu(self):
        import subprocess

        tiny_dir = Path("/data/shangguanrz/pic-edit-experiments/RL/Glimmer手部缺陷识别INT8联合微调可行性验证-20261231/random-base")
        torch.use_deterministic_algorithms(True)
        model, params, opt, _, trainable = train_had.load_bf16_base_and_lora(
            tiny_dir, device="cpu", fixture_mode=True
        )
        self.assertGreater(trainable, 0)
        # Tiny synthetic batch matching tiny fixture dimensions (vocab >= 512, 6 image tokens, grid [1,4,6]).
        def make_tiny_batch(seed_val: int):
            g = torch.Generator().manual_seed(seed_val)
            ids = torch.tensor([[1] + [510] * 6 + [9, 21, 54, 17, 63, 112, 45, 19, 2]], dtype=torch.long)
            labels = ids.clone()
            labels[:, :-5] = -100
            return {
                "input_ids": ids,
                "labels": labels,
                "pixel_values": torch.randn((24, 1176), generator=g, dtype=torch.bfloat16),
                "image_grid_thw": torch.tensor([[1, 4, 6]], dtype=torch.long),
                "use_cache": False,
            }

        b1, b2, b3 = make_tiny_batch(101), make_tiny_batch(102), make_tiny_batch(103)
        # Verify zero-init LoRA matches frozen base exactly!
        model.eval()
        with torch.no_grad():
            with model.disable_adapter():
                base_logits = model(**b1).logits.float()
            zero_logits = model(**b1).logits.float()
        self.assertTrue(torch.equal(base_logits, zero_logits))

        # Step 1 (accum=2): verify all 4 branches update, frozen base untouched.
        frozen_before = {
            n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad
        }
        model.train()
        opt.zero_grad(set_to_none=True)
        for mb in (b1, b2):
            (model(**mb).loss / 2.0).backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), train_had.GRAD_CLIP, error_if_nonfinite=True)
        opt.step()
        for n, p in model.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad)
                self.assertTrue(torch.equal(p, frozen_before[n]))

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "step01"
            saved_state = train_had.save_cross_process_checkpoint(
                ckpt_dir, model=model, params=params, opt=opt, step_num=1,
                micro_cursor=2, schedule_sha="test-sched", config={"lr": train_had.LR}, device="cpu",
            )
            # Continuous step 2 on b3:
            model.train()
            opt.zero_grad(set_to_none=True)
            ref_loss = float(model(**b3).loss.item())
            model(**b3).loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), train_had.GRAD_CLIP, error_if_nonfinite=True)
            opt.step()
            ref_sha = train_had.adapter_digest(params)

            # Cross-process reload & replay step 2 in a fresh Python subprocess!
            script = (
                "import json, sys, torch; from pathlib import Path; "
                f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'scripts')!r}); "
                "import train_had; "
                "torch.use_deterministic_algorithms(True); "
                f"ckpt = Path({str(ckpt_dir)!r}); "
                f"model, params, opt, _, _ = train_had.load_bf16_base_and_lora(Path({str(tiny_dir)!r}), device='cpu', adapter_path=ckpt, fixture_mode=True); "
                "state = json.loads((ckpt / 'trainer_state.json').read_text(encoding='utf-8')); "
                "assert train_had.adapter_digest(params) == state['adapter_sha256']; "
                "opt.load_state_dict(torch.load(ckpt / 'optimizer.pt', map_location='cpu', weights_only=True)); "
                "rng = torch.load(ckpt / 'rng_state.pt', map_location='cpu', weights_only=True); "
                "torch.set_rng_state(rng['cpu_rng_state']); "
                "g = torch.Generator().manual_seed(103); "
                "ids = torch.tensor([[1] + [510]*6 + [9,21,54,17,63,112,45,19,2]], dtype=torch.long); "
                "labels = ids.clone(); labels[:, :-5] = -100; "
                "b3 = {'input_ids': ids, 'labels': labels, 'pixel_values': torch.randn((24, 1176), generator=g, dtype=torch.bfloat16), 'image_grid_thw': torch.tensor([[1, 4, 6]], dtype=torch.long), 'use_cache': False}; "
                "model.train(); opt.zero_grad(set_to_none=True); "
                "loss = model(**b3).loss; loss_val = float(loss.item()); loss.backward(); "
                "torch.nn.utils.clip_grad_norm_(list(params.values()), train_had.GRAD_CLIP, error_if_nonfinite=True); "
                "opt.step(); "
                "print(json.dumps({'loss': loss_val, 'sha': train_had.adapter_digest(params)}))"
            )
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
            out = subprocess.check_output([sys.executable, "-B", "-c", script], env=env, text=True)
            replayed = json.loads(out.strip().splitlines()[-1])
            self.assertEqual(replayed["loss"], ref_loss)
            self.assertEqual(replayed["sha"], ref_sha)
            self.assertNotEqual(ref_sha, saved_state["adapter_sha256"])


if __name__ == "__main__":
    unittest.main()
