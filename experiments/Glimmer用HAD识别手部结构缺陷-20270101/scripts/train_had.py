"""Glimmer 1.5 30B BF16 joint LoRA training & CPU-testable validation entry point for HAD hands."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time

from PIL import Image

from eval_had import check_greedy_json_valid, compute_had_metrics, select_choice_from_logits
from had_stage2_common import (
    ANSWER_PREFIX,
    BF16_REVISION,
    BF16_SHARDS_MANIFEST_SHA256,
    CROP_PIXELS,
    EXPECTED_GPU_PCI,
    EXPECTED_GPU_UUID,
    GLIMMER_PROMPT,
    PHASH_MAX_DISTANCE,
    SEED,
    VALID_LABELS,
    check_usage_gate,
    d_distance,
    dhash,
    format_label_json,
    is_valid_human_reviewer_id,
    read_rows,
    sha256,
    write_json,
    write_rows,
)


FAMILIES = ("language_model", "vision_tower", "vision_adapter", "vision_projection")
DEFAULT_MODEL_DIR = Path("/data/shangguanrz/pic-edit-models/Muse-Glimmer-1.5-30B-BF16-4bc2b405-20261231T1921")
def _resolve_bf16_lock() -> Path:
    candidates = [
        Path(__file__).resolve().parents[2]
        / "Glimmer手部缺陷识别INT8联合微调可行性验证-20261231"
        / "data"
        / "bf16-files.json",
        Path("/data/shangguanrz/pic-edit-experiments/RL/Glimmer手部缺陷识别INT8联合微调可行性验证-20261231/bf16-files.json"),
        Path("/home/shangguanrz/project/pic-edit/experiments/Glimmer手部缺陷识别INT8联合微调可行性验证-20261231/data/bf16-files.json"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


DEFAULT_BF16_LOCK = _resolve_bf16_lock()
BF16_LOCK_SHA256 = "03f2ab7fc66b0da91e89731293aa235080fc1b202ffea3c42372b1f98c208283"
EXPECTED_30B_BASE_PARAMS = 29_776_626_688
EXPECTED_30B_LORA_PARAMS = 65_941_504
EXPECTED_30B_TARGETS = {"language_model": 416, "vision_tower": 300, "vision_adapter": 2, "vision_projection": 1}
EXPECTED_TINY_TARGETS = {"language_model": 16, "vision_tower": 12, "vision_adapter": 2, "vision_projection": 1}

INIT_SEED = 20261231
DATA_SEED = SEED
LR = 5e-5
BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0
GRAD_ACCUM = 12
MAX_SEQ_LEN = 2048
IMAGE_TOKEN_ID = 200092
GIB = 1024**3


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def family(key: str) -> str:
    return next(k for k in FAMILIES if k in key.split("."))


def verify_bf16_parent(
    model_dir: Path,
    lock_path: Path = DEFAULT_BF16_LOCK,
    *,
    inputs_only: bool = False,
) -> dict:
    """Verify the locally pinned Meta BF16 30B parent checkpoint and 12-shard sha256sum digest."""
    raw = lock_path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == BF16_LOCK_SHA256, "Unexpected bf16-files.json lock SHA256")
    manifest = json.loads(raw)
    require(manifest.get("revision") == BF16_REVISION, f"Unexpected parent revision: {manifest.get('revision')}")

    shard_lines = []
    verified_files = {}
    for row in sorted(manifest["files"], key=lambda r: r["path"]):
        path = model_dir / row["path"]
        is_shard = path.suffix == ".safetensors"
        if is_shard:
            shard_lines.append(f"{row['sha256']}  {row['path']}\n")
        if inputs_only and is_shard:
            continue
        require(path.is_file() and path.stat().st_size == row["size"], f"Missing or wrong size: {path.name}")
        if row["sha256"]:
            actual = sha256(path)
            require(actual == row["sha256"], f"SHA256 mismatch for {path.name}: {actual}")
        else:
            blob = b"blob " + str(row["size"]).encode() + b"\0" + path.read_bytes()
            require(hashlib.sha1(blob).hexdigest() == row["git_blob"], f"Git blob mismatch for {path.name}")
        verified_files[path.name] = (path.stat().st_size, path.stat().st_mtime_ns)

    require(len(shard_lines) == 12, f"Expected 12 safetensors shards, found {len(shard_lines)}")
    shards_manifest_sha = hashlib.sha256("".join(shard_lines).encode("utf-8")).hexdigest()
    require(
        shards_manifest_sha == BF16_SHARDS_MANIFEST_SHA256,
        f"12-shard manifest SHA256 mismatch: {shards_manifest_sha}",
    )
    return {
        "model_dir": str(model_dir),
        "revision": BF16_REVISION,
        "bf16_lock_sha256": BF16_LOCK_SHA256,
        "shards_manifest_sha256": shards_manifest_sha,
        "verified_files_count": len(verified_files),
        "inputs_only": inputs_only,
    }


def validate_manifest_split(
    rows: list[dict],
    *,
    split_name: str,
    assets_root: Path,
    require_dual_for_all: bool = False,
) -> list[dict]:
    """Validate one split manifest: image integrity, uniqueness, crop hash binding, and human verification."""
    require(len(rows) > 0, f"{split_name} manifest is empty (human labels not yet confirmed)")
    seen_ids: set[str] = set()
    seen_groups: set[str] = set()
    seen_sources: set[str] = set()
    seen_crops: set[str] = set()
    seen_pixels: set[str] = set()
    checked = []

    for idx, row in enumerate(rows):
        hid = row.get("hand_id")
        require(isinstance(hid, str) and bool(hid.strip()), f"{split_name}[{idx}] missing hand_id")
        require(hid not in seen_ids, f"Duplicate hand_id in {split_name}: {hid}")
        seen_ids.add(hid)

        require(row.get("split") == split_name, f"Wrong split tag for {hid}: {row.get('split')!r} != {split_name!r}")

        # Human verification & non-AI provenance checks.
        require(row.get("human_verified") is True, f"Unverified sample in {split_name}: {hid}")
        require(row.get("localization_status") == "matched", f"Unmatched localization in {split_name}: {hid}")
        require(row.get("adjudication_status") != "review", f"Unresolved review conflict in {split_name}: {hid}")
        grade = row.get("structure_grade")
        require(grade in VALID_LABELS, f"Invalid or missing structure_grade for {hid}: {grade!r}")
        reviewer_id = row.get("reviewer_id")
        require(is_valid_human_reviewer_id(reviewer_id), f"Missing or AI reviewer_id for {hid}: {reviewer_id!r}")
        if grade == "C" or require_dual_for_all:
            sec_ok = bool(row.get("second_reviewer_verified"))
            sec_id = row.get("second_reviewer_id") or row.get("adjudicator_id")
            require(
                sec_ok and is_valid_human_reviewer_id(sec_id) and sec_id.strip() != reviewer_id.strip(),
                f"Sample {hid} (grade={grade}) lacks independent second human verification",
            )

        # Stale crop answer detection (after rebox).
        crop_sha = row.get("crop_sha256")
        ans_crop_sha = row.get("answer_crop_sha256")
        require(
            isinstance(crop_sha, str) and ans_crop_sha == crop_sha,
            f"Stale or missing crop hash binding for {hid}: answer={ans_crop_sha!r} != manifest={crop_sha!r}",
        )

        # Uniqueness within split.
        group = row.get("group")
        src_sha = row.get("source_sha256")
        pix_sha = row.get("crop_pixels_sha256")
        require(group and group not in seen_groups, f"Duplicate or missing prompt group in {split_name}: {hid}")
        require(src_sha and src_sha not in seen_sources, f"Duplicate or missing source_sha256 in {split_name}: {hid}")
        require(crop_sha not in seen_crops, f"Duplicate crop_sha256 in {split_name}: {hid}")
        require(pix_sha and pix_sha not in seen_pixels, f"Duplicate crop_pixels_sha256 in {split_name}: {hid}")
        seen_groups.add(group)
        seen_sources.add(src_sha)
        seen_crops.add(crop_sha)
        seen_pixels.add(pix_sha)

        # On-disk image integrity (catches wrong/swapped/corrupted image).
        crop_path = assets_root / row["crop_image"]
        require(crop_path.is_file(), f"Missing crop image for {hid}: {crop_path}")
        actual_file_sha = sha256(crop_path)
        require(actual_file_sha == crop_sha, f"Wrong image file SHA256 for {hid}: {actual_file_sha} != {crop_sha}")
        with Image.open(crop_path) as im:
            require(im.size == (CROP_PIXELS, CROP_PIXELS), f"Wrong crop dimensions for {hid}: {im.size}")
            require(not im.info, f"Crop PNG exposes unexpected metadata for {hid}")
            rgb = im.convert("RGB")
            actual_pix_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
            require(
                actual_pix_sha == pix_sha,
                f"Wrong image pixel SHA256 for {hid}: {actual_pix_sha} != {pix_sha}",
            )
            crop_dh = dhash(rgb)

        checked.append({
            **row,
            "_crop_path": str(crop_path),
            "_crop_dhash64": crop_dh,
        })
    return checked


def validate_datasets(
    *,
    train_rows: list[dict],
    dev_rows: list[dict],
    train_assets_root: Path,
    dev_assets_root: Path,
    splits_lock_path: Path | None = None,
    usage_path: Path | None = None,
    enforce_usage_gate: bool = True,
    expected_train_quotas: dict[str, int] | None = None,
    expected_dev_quotas: dict[str, int] | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Validate usage gate, both splits, and strict zero cross-split & sealed-test contamination."""
    if enforce_usage_gate:
        require(usage_path is not None and usage_path.is_file(), "Missing usage.json for HAD training gate check")
        usage_doc = json.loads(usage_path.read_text(encoding="utf-8"))
        check_usage_gate(usage_doc)

    train_checked = validate_manifest_split(train_rows, split_name="train", assets_root=train_assets_root)
    dev_checked = validate_manifest_split(dev_rows, split_name="dev", assets_root=dev_assets_root)

    if expected_train_quotas is not None:
        got = Counter(r["structure_grade"] for r in train_checked)
        require(dict(got) == expected_train_quotas, f"Train quotas mismatch: {dict(got)} != {expected_train_quotas}")
    if expected_dev_quotas is not None:
        got = Counter(r["structure_grade"] for r in dev_checked)
        require(dict(got) == expected_dev_quotas, f"Dev quotas mismatch: {dict(got)} != {expected_dev_quotas}")

    # Cross-split contamination check between train and dev.
    for field in ("hand_id", "group", "source_sha256", "crop_sha256", "crop_pixels_sha256"):
        overlap = {r[field] for r in train_checked} & {r[field] for r in dev_checked}
        require(not overlap, f"Cross-split contamination between train and dev on {field}: {sorted(overlap)[:3]}")

    # Crop dHash near-duplicate check between train and dev.
    for tr in train_checked:
        tr_fp = int(tr["_crop_dhash64"], 16)
        for dv in dev_checked:
            dist = d_distance(tr_fp, int(dv["_crop_dhash64"], 16))
            require(
                dist > PHASH_MAX_DISTANCE,
                f"Cross-split crop dHash near-duplicate (dist={dist}): {tr['hand_id']} vs {dv['hand_id']}",
            )

    # Sealed test contamination check via splits.lock.json.
    sealed_checked = 0
    if splits_lock_path is not None:
        lock = json.loads(splits_lock_path.read_text(encoding="utf-8"))
        sealed_lock_file = Path(lock["pools"]["sealed_test"]["lock_file"])
        sealed_rows = read_rows(sealed_lock_file)
        sealed_checked = len(sealed_rows)
        sealed_groups = {r["group"] for r in sealed_rows}
        sealed_shas = {r["source_sha256"] for r in sealed_rows}
        sealed_dhashes = [int(r["dhash64"], 16) for r in sealed_rows]

        pop_dhash_by_sha = {}
        pop_inv = Path(lock["population_inventory"]) / "population.jsonl"
        if pop_inv.is_file():
            for pr in read_rows(pop_inv):
                if not pr["exclusions"]:
                    pop_dhash_by_sha[pr["source_sha256"]] = pr["dhash64"]

        for split_label, rows in (("train", train_checked), ("dev", dev_checked)):
            for r in rows:
                require(r["group"] not in sealed_groups, f"Sealed test group contamination in {split_label}: {r['hand_id']}")
                require(
                    r["source_sha256"] not in sealed_shas,
                    f"Sealed test source SHA contamination in {split_label}: {r['hand_id']}",
                )
                full_dh = r.get("source_dhash64") or pop_dhash_by_sha.get(r["source_sha256"])
                if full_dh:
                    fp = int(full_dh, 16)
                    for sfp in sealed_dhashes:
                        dist = d_distance(fp, sfp)
                        require(
                            dist > PHASH_MAX_DISTANCE,
                            f"Sealed test full-image dHash contamination (dist={dist}) in {split_label}: {r['hand_id']}",
                        )

    summary = {
        "train_count": len(train_checked),
        "dev_count": len(dev_checked),
        "train_grades": dict(Counter(r["structure_grade"] for r in train_checked)),
        "dev_grades": dict(Counter(r["structure_grade"] for r in dev_checked)),
        "sealed_test_records_checked": sealed_checked,
        "cross_split_contamination": 0,
    }
    return train_checked, dev_checked, summary


class GlimmerHandFormatter:
    """Exact prompt template, dynamic JSON-only label masking, and answer-free 4-way inference prefix."""

    def __init__(self, processor, prompt: str = GLIMMER_PROMPT, max_seq_len: int = MAX_SEQ_LEN):
        self.processor = processor
        self.prompt = prompt
        self.max_seq_len = max_seq_len
        self.eot_id = self.processor.tokenizer.convert_tokens_to_ids("<|eot|>")
        require(isinstance(self.eot_id, int) and self.eot_id >= 0, f"Could not resolve <|eot|> token id: {self.eot_id}")

    def _encode_chat(self, image, answer: str | None):
        if answer is None:
            # Build the exact common assistant header + '{"label":"' prefix from the canonical
            # chat template without embedding any choice letter (avoids dropping channel headers
            # such as " to=user<|message|>" that apply_chat_template(add_generation_prompt=True) omits).
            probe_turns = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]},
                {"role": "assistant", "content": format_label_json("A")},
            ]
            probe_rendered = self.processor.apply_chat_template(
                probe_turns,
                tokenize=False,
                reasoning_effort="low",
                current_date="",
                add_generation_prompt=False,
            )
            anchor = ANSWER_PREFIX + "A"
            idx = probe_rendered.rfind(anchor)
            require(idx != -1, "Could not locate answer prefix inside rendered chat template")
            rendered = probe_rendered[: idx + len(ANSWER_PREFIX)]
        else:
            turns = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]},
                {"role": "assistant", "content": answer},
            ]
            rendered = self.processor.apply_chat_template(
                turns,
                tokenize=False,
                reasoning_effort="low",
                current_date="",
                add_generation_prompt=False,
            )
        encoded = self.processor(
            text=rendered,
            images=[image],
            do_resize=False,
            return_tensors="pt",
            add_special_tokens=False,
        )
        return rendered, encoded

    def build_training_batch(self, image, label: str, *, dtype=None) -> dict:
        import torch

        answer = format_label_json(label)
        _, encoded = self._encode_chat(image, answer=answer)
        ids = encoded["input_ids"]
        seq_len = int(ids.shape[1])
        require(ids.shape[0] == 1 and 0 < seq_len <= self.max_seq_len, f"Sequence length out of range: {ids.shape}")

        grid = encoded["image_grid_thw"]
        observed_img_tokens = int((ids == IMAGE_TOKEN_ID).sum())
        expected_img_tokens = int(grid.prod()) // 4
        require(
            observed_img_tokens == expected_img_tokens and observed_img_tokens > 0,
            f"Image token count mismatch: observed={observed_img_tokens} expected={expected_img_tokens}",
        )

        ans_ids = self.processor.tokenizer.encode(answer, add_special_tokens=False)
        require(len(ans_ids) > 0, "Empty encoded answer")
        tail = ids[0, -len(ans_ids) - 1 :].tolist()
        require(
            tail == ans_ids + [self.eot_id],
            f"Could not isolate exact JSON answer before <|eot|>: tail={tail} expected={ans_ids + [self.eot_id]}",
        )

        labels = torch.full_like(ids, -100)
        labels[0, -len(ans_ids) - 1 : -1] = ids[0, -len(ans_ids) - 1 : -1]

        # Mandatory readback decode check: non-(-100) labels MUST decode to the exact JSON only!
        unmasked_ids = labels[0][labels[0] != -100].tolist()
        decoded = self.processor.tokenizer.decode(unmasked_ids, skip_special_tokens=False)
        require(decoded == answer, f"Decoded supervision label mismatch: {decoded!r} != {answer!r}")

        pv = encoded["pixel_values"]
        if dtype is not None:
            pv = pv.to(dtype)
        return {
            "input_ids": ids,
            "attention_mask": encoded["attention_mask"],
            "pixel_values": pv,
            "image_grid_thw": grid,
            "labels": labels,
            "use_cache": False,
        }

    def build_inference_prefix(self, image, *, dtype=None) -> tuple[dict, dict[str, int]]:
        """Build answer-free prefix ending at '{"label":"' and verify choice token IDs against full templates."""
        _, prefix_enc = self._encode_chat(image, answer=None)
        prefix_ids = prefix_enc["input_ids"][0].tolist()

        # Verify against full A/B/C/D training templates on the exact same image!
        full_by_label = {}
        for lab in VALID_LABELS:
            _, enc = self._encode_chat(image, answer=format_label_json(lab))
            full_by_label[lab] = enc["input_ids"][0].tolist()

        lengths = {len(seq) for seq in full_by_label.values()}
        require(len(lengths) == 1, f"A/B/C/D sequences have unequal lengths: {lengths}")
        seq_len = next(iter(lengths))
        diff_positions = [
            pos for pos in range(seq_len) if len({full_by_label[lab][pos] for lab in VALID_LABELS}) > 1
        ]
        require(len(diff_positions) == 1, f"Expected exactly 1 differing token across A/B/C/D, got {diff_positions}")
        choice_pos = diff_positions[0]
        choice_token_ids = {lab: full_by_label[lab][choice_pos] for lab in VALID_LABELS}
        require(len(set(choice_token_ids.values())) == 4, f"Choice tokens not distinct: {choice_token_ids}")

        expected_prefix = full_by_label["A"][:choice_pos]
        require(
            prefix_ids == expected_prefix,
            f"Inference prefix disagrees with common A/B/C/D template prefix "
            f"(len={len(prefix_ids)} vs {len(expected_prefix)})",
        )
        # Ensure prefix strictly ends BEFORE the answer letter token!
        decoded_prefix_tail = self.processor.tokenizer.decode(prefix_ids[-4:], skip_special_tokens=False)
        require(decoded_prefix_tail.endswith(ANSWER_PREFIX), f"Prefix does not end with {ANSWER_PREFIX!r}: {decoded_prefix_tail!r}")
        require(
            prefix_ids[-1] not in choice_token_ids.values(),
            "Inference prefix must not contain the answer choice letter token",
        )

        pv = prefix_enc["pixel_values"]
        if dtype is not None:
            pv = pv.to(dtype)
        batch = {
            "input_ids": prefix_enc["input_ids"],
            "attention_mask": prefix_enc["attention_mask"],
            "pixel_values": pv,
            "image_grid_thw": prefix_enc["image_grid_thw"],
            "use_cache": False,
        }
        return batch, choice_token_ids


def build_epoch_schedule(train_rows: list[dict], *, epochs: int, seed: int = DATA_SEED) -> list[dict]:
    """Deterministic sample order across epochs (seed 20270101)."""
    schedule = []
    for epoch in range(epochs):
        order = list(train_rows)
        random.Random(seed + epoch).shuffle(order)
        for row in order:
            schedule.append(row)
    return schedule


def schedule_digest(schedule: list[dict]) -> str:
    h = hashlib.sha256()
    for row in schedule:
        h.update(f"{row['hand_id']}:{row['crop_sha256']}:{row['structure_grade']}\n".encode("utf-8"))
    return h.hexdigest()


def adapter_digest(params: dict) -> str:
    import torch

    h = hashlib.sha256()
    for k, p in sorted(params.items()):
        h.update(k.encode("utf-8"))
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def load_bf16_base_and_lora(
    model_dir: Path,
    *,
    device: str,
    adapter_path: Path | None = None,
    fixture_mode: bool = False,
):
    """Load frozen BF16 Glimmer base (0 INT8 layers) and mount BF16 joint LoRA."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import MuseGlimmerForConditionalGeneration as Glimmer

    dt = torch.bfloat16
    device_map = {"": 0} if device.startswith("cuda") else None
    attn_impl = "eager" if (fixture_mode or device == "cpu") else "sdpa"
    model_base, info = Glimmer.from_pretrained(
        model_dir,
        dtype=dt,
        attn_implementation=attn_impl,
        device_map=device_map,
        use_safetensors=True,
        local_files_only=True,
        output_loading_info=True,
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        require(not info.get(k), f"Model load error ({k}): {str(info.get(k))[:160]}")
    if device == "cpu":
        model_base = model_base.to(device="cpu", dtype=dt)

    model_base.requires_grad_(False)
    model_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    targets = []
    for name, mod in model_base.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        require(type(mod) is torch.nn.Linear and mod.weight.dtype == dt, f"Non-BF16 or quantized linear layer: {name}")
        if name != "lm_head" and "patch_embedder" not in name:
            targets.append(name)

    expected_targets = EXPECTED_TINY_TARGETS if fixture_mode else EXPECTED_30B_TARGETS
    require(Counter(map(family, targets)) == expected_targets, f"LoRA target count mismatch: {Counter(map(family, targets))}")

    frozen_params = sum(p.numel() for p in model_base.parameters() if not p.requires_grad)
    if not fixture_mode:
        require(frozen_params == EXPECTED_30B_BASE_PARAMS, f"Unexpected frozen base params: {frozen_params}")

    torch.manual_seed(INIT_SEED)
    if adapter_path is None:
        cfg = LoraConfig(r=8, lora_alpha=16, target_modules=targets, lora_dropout=0.0, bias="none")
        model = get_peft_model(model_base, cfg, autocast_adapter_dtype=False)
    else:
        model = PeftModel.from_pretrained(
            model_base,
            adapter_path,
            is_trainable=True,
            autocast_adapter_dtype=False,
            local_files_only=True,
        )

    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    require(len(params) == 2 * len(targets) and all(".lora_" in k for k in params), "Unexpected trainable LoRA parameter set")
    for p in params.values():
        if p.dtype != dt:
            p.data = p.data.to(dt)
    if device.startswith("cuda"):
        require(all(p.is_cuda for p in model.parameters()), "CPU or disk offload detected")
    trainable_count = sum(p.numel() for p in params.values())
    if not fixture_mode:
        require(trainable_count == EXPECTED_30B_LORA_PARAMS, f"Unexpected LoRA param count: {trainable_count}")

    opt = torch.optim.AdamW(params.values(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
    return model, params, opt, frozen_params, trainable_count


@contextmanager
def track_memory(device: str):
    import torch

    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    box = {}
    try:
        yield box
    finally:
        if is_cuda:
            torch.cuda.synchronize()
            box["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 3)
            box["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / GIB, 3)
            box["end_allocated_gib"] = round(torch.cuda.memory_allocated() / GIB, 3)
        else:
            box["peak_allocated_gib"] = 0.0
            box["peak_reserved_gib"] = 0.0
            box["end_allocated_gib"] = 0.0
        box["seconds"] = round(time.monotonic() - start, 3)


def evaluate_split_four_way(
    model,
    formatter: GlimmerHandFormatter,
    rows: list[dict],
    *,
    device: str,
    disable_adapter: bool = False,
    check_greedy: bool = False,
) -> tuple[list[dict], dict]:
    """Evaluate a split using answer-free 4-way prefix logits (and optional greedy JSON check)."""
    import torch

    dt = torch.bfloat16
    model.eval()
    preds = []
    ctx = model.disable_adapter() if (disable_adapter and hasattr(model, "disable_adapter")) else contextmanager(lambda: (yield))()
    with torch.no_grad(), ctx:
        for row in rows:
            with Image.open(row["_crop_path"]) as im:
                rgb = im.convert("RGB")
                batch, choice_ids = formatter.build_inference_prefix(rgb, dtype=dt)
            batch_dev = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            logits = model(**batch_dev).logits[0, -1].float()
            raw_four = {lab: float(logits[choice_ids[lab]].item()) for lab in VALID_LABELS}
            pred_label = select_choice_from_logits(raw_four)

            greedy_text = None
            greedy_ok = None
            if check_greedy:
                gen = model.generate(
                    input_ids=batch_dev["input_ids"],
                    attention_mask=batch_dev["attention_mask"],
                    pixel_values=batch_dev["pixel_values"],
                    image_grid_thw=batch_dev["image_grid_thw"],
                    max_new_tokens=4,
                    do_sample=False,
                    use_cache=False,
                )
                new_ids = gen[0, batch_dev["input_ids"].shape[1] :].tolist()
                greedy_text = ANSWER_PREFIX + formatter.processor.tokenizer.decode(new_ids, skip_special_tokens=True)
                greedy_ok, _ = check_greedy_json_valid(greedy_text)

            preds.append({
                "hand_id": row["hand_id"],
                "group": row["group"],
                "structure_grade": row["structure_grade"],
                "hard_normal": bool(row.get("hard_normal", False)),
                "generator": row.get("generator"),
                "hand_short_side_bin": row.get("hand_short_side_bin"),
                "visible_neighbor_hand": row.get("visible_neighbor_hand"),
                "occlusion": row.get("occlusion"),
                "pred_label": pred_label,
                "logits": raw_four,
                "choice_token_ids": choice_ids,
                "greedy_text": greedy_text,
                "greedy_json_valid": greedy_ok,
            })
    return preds, compute_had_metrics(preds)


def run_optimizer_step(
    *,
    model,
    params: dict,
    opt,
    formatter: GlimmerHandFormatter,
    micro_rows: list[dict],
    step_num: int,
    device: str,
) -> dict:
    """Execute one accumulated optimizer step (micro-batch 1 x len(micro_rows) mean loss)."""
    import torch

    dt = torch.bfloat16
    model.train()
    opt.zero_grad(set_to_none=True)
    before = {n: p.detach().clone() for n, p in params.items()}
    accum_count = len(micro_rows)
    total_loss = 0.0
    sample_ids = []

    with track_memory(device) as mem:
        for row in micro_rows:
            sample_ids.append(row["hand_id"])
            with Image.open(row["_crop_path"]) as im:
                batch = formatter.build_training_batch(im.convert("RGB"), row["structure_grade"], dtype=dt)
            batch_dev = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            loss = model(**batch_dev).loss
            require(torch.isfinite(loss).item(), f"Non-finite loss at step {step_num} on {row['hand_id']}")
            total_loss += float(loss.item())
            (loss / accum_count).backward()

        grads = Counter()
        for name, p in params.items():
            require(p.grad is not None, f"Missing gradient for LoRA tensor {name}")
            mag = float(p.grad.detach().abs().amax().item())
            require(0.0 <= mag < float("inf"), f"Non-finite gradient in {name}")
            if mag > 0.0:
                grads[family(name)] += 1
        require(all(p.grad is None for p in model.parameters() if not p.requires_grad), "Frozen base parameter received gradient")

        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), GRAD_CLIP, error_if_nonfinite=True).item())
        opt.step()

        changed = Counter(family(n) for n, p in params.items() if not torch.equal(before[n], p))
        require(all(torch.isfinite(p).all().item() and p.dtype == dt for p in params.values()), "Non-finite or non-BF16 LoRA weight")
        require(set(grads) == set(changed) == set(FAMILIES), f"Missing gradient or update in branch: grads={dict(grads)} changed={dict(changed)}")

    return {
        "step": step_num,
        "loss": total_loss / accum_count,
        "grad_norm": grad_norm,
        "sample_ids": sample_ids,
        "nonzero_grad_tensors": dict(grads),
        "updated_tensors": dict(changed),
        "adapter_sha256": adapter_digest(params),
        "memory": mem,
    }


def save_cross_process_checkpoint(
    ckpt_dir: Path,
    *,
    model,
    params: dict,
    opt,
    step_num: int,
    micro_cursor: int,
    schedule_sha: str,
    config: dict,
    device: str,
) -> dict:
    """Save adapter, optimizer, RNG states, cursor, and digests for cross-process replay."""
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(ckpt_dir, safe_serialization=True, save_embedding_layers=False)
    torch.save(opt.state_dict(), ckpt_dir / "optimizer.pt")
    rng_payload = {
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if device.startswith("cuda") else None,
        "param_order": list(params.keys()),
    }
    torch.save(rng_payload, ckpt_dir / "rng_state.pt")
    state = {
        "step": step_num,
        "micro_cursor": micro_cursor,
        "schedule_sha256": schedule_sha,
        "adapter_sha256": adapter_digest(params),
        "param_order": list(params.keys()),
        "config": config,
        "files_sha256": {
            p.name: sha256(p) for p in sorted(ckpt_dir.iterdir()) if p.is_file()
        },
    }
    write_json(ckpt_dir / "trainer_state.json", state)
    return state


def verify_gpu2_environment(expected_uuid: str, expected_pci: str, cap_gib: int = 79, min_free_gib: int = 72) -> dict:
    import torch

    require(torch.cuda.device_count() == 1, "CUDA_VISIBLE_DEVICES must expose exactly 1 GPU")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == expected_uuid, f"CUDA_VISIBLE_DEVICES must equal {expected_uuid}")
    require(torch.cuda.is_bf16_supported(), "BF16 is required")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_cudnn_sdp(False)

    pci_id = None
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            handle = nv.nvmlDeviceGetHandleByUUID(expected_uuid)
            pci = nv.nvmlDeviceGetPciInfo(handle).busId
            pci_id = pci.decode("utf-8") if isinstance(pci, bytes) else str(pci)
            require(pci_id.upper() == expected_pci.upper(), f"PCI bus mismatch: {pci_id} != {expected_pci}")
        finally:
            nv.nvmlShutdown()
    except ImportError:
        pass

    free, total = torch.cuda.mem_get_info()
    require(0 < cap_gib * GIB < total, f"Invalid allocator cap {cap_gib} GiB for total {total / GIB:.2f} GiB")
    require(free >= min_free_gib * GIB, f"Free GPU memory {free / GIB:.2f} GiB < required {min_free_gib} GiB")
    torch.cuda.set_per_process_memory_fraction(cap_gib * GIB / total)
    return {
        "device_name": torch.cuda.get_device_name(),
        "visible_device": expected_uuid,
        "pci_bus_id": pci_id,
        "free_gib": round(free / GIB, 3),
        "total_gib": round(total / GIB, 3),
        "cap_gib": cap_gib,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--bf16-lock", type=Path, default=DEFAULT_BF16_LOCK)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--train-assets-root", type=Path, required=True)
    parser.add_argument("--dev-assets-root", type=Path, required=True)
    parser.add_argument("--splits-lock", type=Path, required=True)
    parser.add_argument("--usage-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    parser.add_argument("--save-at", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--replay-one-step", action="store_true")
    parser.add_argument("--reference-steps", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-uuid", default=EXPECTED_GPU_UUID)
    parser.add_argument("--gpu-pci", default=EXPECTED_GPU_PCI)
    parser.add_argument("--cap-gib", type=int, default=79)
    parser.add_argument("--validate-only", action="store_true", help="CPU-only validation of manifests, usage gate, and inputs")
    parser.add_argument("--allow-synthetic-test", action="store_true", help="Bypass usage gate ONLY for offline synthetic CPU tests")
    args = parser.parse_args()

    train_rows = read_rows(args.train_manifest)
    dev_rows = read_rows(args.dev_manifest)
    train_checked, dev_checked, data_summary = validate_datasets(
        train_rows=train_rows,
        dev_rows=dev_rows,
        train_assets_root=args.train_assets_root,
        dev_assets_root=args.dev_assets_root,
        splits_lock_path=args.splits_lock,
        usage_path=args.usage_json,
        enforce_usage_gate=not args.allow_synthetic_test,
    )
    parent_info = verify_bf16_parent(args.model_dir, args.bf16_lock, inputs_only=args.validate_only)
    if args.validate_only:
        print(json.dumps({"validated": True, "parent": parent_info, "data": data_summary}, ensure_ascii=False))
        return

    import torch
    from transformers import AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    gpu_info = verify_gpu2_environment(args.gpu_uuid, args.gpu_pci, cap_gib=args.cap_gib) if args.device.startswith("cuda") else {"device_name": "cpu"}
    args.output.mkdir(parents=True, exist_ok=False)

    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    formatter = GlimmerHandFormatter(processor)
    schedule = build_epoch_schedule(train_checked, epochs=args.epochs, seed=DATA_SEED)
    sched_sha = schedule_digest(schedule)

    if args.resume_from is not None:
        state = json.loads((args.resume_from / "trainer_state.json").read_text(encoding="utf-8"))
        require(state["schedule_sha256"] == sched_sha, "Resumed schedule SHA256 differs from checkpoint")
        model, params, opt, frozen_n, trainable_n = load_bf16_base_and_lora(
            args.model_dir, device=args.device, adapter_path=args.resume_from
        )
        require(list(params.keys()) == state["param_order"], "Resumed LoRA parameter ordering changed")
        require(adapter_digest(params) == state["adapter_sha256"], "Resumed adapter digest mismatch")
        opt.load_state_dict(torch.load(args.resume_from / "optimizer.pt", map_location="cpu", weights_only=True))
        rng_blob = torch.load(args.resume_from / "rng_state.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng_blob["cpu_rng_state"])
        if args.device.startswith("cuda") and rng_blob["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(rng_blob["cuda_rng_state"])
        start_step = int(state["step"]) + 1
        cursor = int(state["micro_cursor"])
        if args.replay_one_step:
            micro = schedule[cursor : cursor + args.grad_accum]
            replay_row = run_optimizer_step(
                model=model, params=params, opt=opt, formatter=formatter,
                micro_rows=micro, step_num=start_step, device=args.device,
            )
            check = {"replayed_step": start_step, "replay": replay_row}
            if args.reference_steps is not None:
                ref_rows = read_rows(args.reference_steps)
                ref = next(r for r in ref_rows if r["step"] == start_step)
                check["sample_order_exact"] = ref["sample_ids"] == replay_row["sample_ids"]
                check["loss_exact"] = ref["loss"] == replay_row["loss"]
                check["adapter_sha256_exact"] = ref["adapter_sha256"] == replay_row["adapter_sha256"]
                check["passed"] = check["sample_order_exact"] and check["loss_exact"] and check["adapter_sha256_exact"]
            write_json(args.output / "resume_check.json", check)
            require(check.get("passed", True), "Cross-process resume replay diverged")
            return
    else:
        model, params, opt, frozen_n, trainable_n = load_bf16_base_and_lora(args.model_dir, device=args.device)
        start_step = 1
        cursor = 0

    # Baseline check: frozen base vs zero-init LoRA on dev set.
    base_preds, base_metrics = evaluate_split_four_way(model, formatter, dev_checked, device=args.device, disable_adapter=True)
    zero_preds, zero_metrics = evaluate_split_four_way(model, formatter, dev_checked, device=args.device, disable_adapter=False)
    require(
        [p["pred_label"] for p in base_preds] == [p["pred_label"] for p in zero_preds],
        "Zero-init LoRA altered baseline dev predictions",
    )
    write_rows(args.output / "dev_base_predictions.jsonl", base_preds)

    steps_log = []
    ckpt_records = {}
    config_blob = {
        "lr": LR, "betas": list(BETAS), "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
        "grad_accum": args.grad_accum, "epochs": args.epochs, "max_steps": args.max_steps,
        "init_seed": INIT_SEED, "data_seed": DATA_SEED, "train_manifest_sha256": sha256(args.train_manifest),
        "dev_manifest_sha256": sha256(args.dev_manifest),
    }
    for step_num in range(start_step, args.max_steps + 1):
        micro = schedule[cursor : cursor + args.grad_accum]
        require(len(micro) == args.grad_accum, f"Insufficient samples for step {step_num}")
        cursor += args.grad_accum
        step_row = run_optimizer_step(
            model=model, params=params, opt=opt, formatter=formatter,
            micro_rows=micro, step_num=step_num, device=args.device,
        )
        steps_log.append(step_row)
        if step_num == args.save_at or step_num == args.max_steps:
            ckpt = save_cross_process_checkpoint(
                args.output / f"step{step_num:02d}",
                model=model, params=params, opt=opt, step_num=step_num,
                micro_cursor=cursor, schedule_sha=sched_sha, config=config_blob, device=args.device,
            )
            ckpt_records[f"step{step_num:02d}"] = ckpt

    write_rows(args.output / "steps.jsonl", steps_log)
    write_json(
        args.output / "run.json",
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "parent": parent_info,
            "gpu": gpu_info,
            "data": data_summary,
            "schedule_sha256": sched_sha,
            "frozen_base_params": frozen_n,
            "trainable_lora_params": trainable_n,
            "int8_linear_count": 0,
            "zero_lora_matches_base": True,
            "base_dev_metrics": base_metrics,
            "zero_lora_dev_metrics": zero_metrics,
            "checkpoints": ckpt_records,
            "config": config_blob,
        },
    )


if __name__ == "__main__":
    main()
