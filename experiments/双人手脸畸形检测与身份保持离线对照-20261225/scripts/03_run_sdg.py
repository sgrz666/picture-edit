#!/usr/bin/env python3
"""Run SDG-GRPO or SDG-SFT offline inference on strictly anonymous inputs.

Features:
- Strictly blind: reads ONLY anonymous input manifest (anon_id, png_path/jpg_path, width, height).
- Fixed empty caption ("") preserving official template; records template SHA256.
- Deterministic greedy decoding (do_sample=False), bf16, sdpa, configurable max_new_tokens (default 4096).
- Coordinate order verification & normalization; preserves raw output & exact boxes + technical failure flags.
- Safe resumable JSONL append (never overwrites existing records or double-counts).
- Records load latency, per-item latency, generated tokens, peak GPU VRAM, decoder & resolution metadata.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import PIL
from PIL import Image

DEFAULT_GRPO_PROMPT_FILE = Path(
    "/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/sdg-vs-gemini-20261218T133535Z/upstream-dense_grpo_rewards.py"
)

SFT_DEFAULT_TEMPLATE = """You are an AI image quality evaluator. You will be given **one image** to analyze.

### Definitions

**Misalignment**: Areas where the image content does NOT match the text caption, including:
- Missing objects: Objects mentioned in caption but not present in image
- Extra objects: Objects present in image but not mentioned in caption
- Wrong attributes: Incorrect color, size, material, count, or other properties
- Wrong spatial relationships: Incorrect positions, orientations, or arrangements

**Artifact**: Visual defects in the generated image, including:
- Distorted anatomy: Malformed hands, extra/missing limbs, wrong number of fingers
- Duplicated/missing parts: Repeated or absent body parts, objects
- Warped geometry: Perspective errors, impossible shapes
- Texture issues: Melted, smeared, or overly smooth textures
- Unnatural edges: Jagged, broken, or blurry boundaries
- Garbled text: Unreadable or malformed text/letters
- Lighting inconsistencies: Wrong shadows, reflections, or light sources

Text Caption: {caption}

**Goal**: Produce a detailed analysis of the image quality and output bounding boxes for all detected issues.

### Strict Output Rules
Output **TWO blocks in this exact order**:
1) `<think>` - Your detailed analysis
2) `<answer>` - JSON list of bounding boxes

### Answer Format (for <answer>)
Return a JSON list:
[
    {{"box_2d": [y0, x0, y1, x1], "label": "misalignment"|"artifact", "desc": "brief description of the issue"}}
]

Bounding box coordinates are in normalized 0-1000 space.
If there are no issues, output an empty list.

Now analyze the image and produce your output:
"""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_grpo_template(prompt_file: Path) -> str:
    tree = ast.parse(prompt_file.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "SFT_THINKPE_IMP_TEMPLATE" for t in node.targets):
                return ast.literal_eval(node.value)
    raise ValueError(f"SFT_THINKPE_IMP_TEMPLATE not found in {prompt_file}")


def parse_sdg_response(raw: str, require_importance: bool) -> tuple[list[dict[str, Any]] | None, str | None]:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.S)
    if not match:
        return None, "missing_complete_answer_block"
    answer = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", match.group(1).strip())
    try:
        boxes = json.loads(answer)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc}"
    if not isinstance(boxes, list):
        return None, "answer_not_list"
    cleaned: list[dict[str, Any]] = []
    for item in boxes:
        if not isinstance(item, dict):
            return None, "defect_item_not_dict"
        coords = item.get("box_2d")
        label = item.get("label")
        desc = item.get("description", item.get("desc"))
        importance = item.get("importance")
        if label not in {"artifact", "misalignment"}:
            return None, f"invalid_label: {label}"
        if not isinstance(desc, str):
            return None, "missing_or_invalid_desc"
        if not isinstance(coords, list) or len(coords) != 4:
            return None, f"invalid_box_len: {coords}"
        if any(type(n) not in (int, float) or not (0 <= n <= 1000) for n in coords):
            return None, f"box_out_of_bounds_0_1000: {coords}"
        if coords[0] >= coords[2] or coords[1] >= coords[3]:
            return None, f"box_non_positive_area: {coords}"
        if require_importance:
            if type(importance) not in (int, float) or not (0 <= importance <= 100):
                return None, f"invalid_importance: {importance}"
        else:
            if importance is not None and (type(importance) not in (int, float) or not (0 <= importance <= 100)):
                return None, f"invalid_optional_importance: {importance}"
        cleaned.append(
            {
                "box_2d_raw": [float(x) for x in coords],
                "label": label,
                "description": desc,
                "importance": float(importance) if importance is not None else None,
            }
        )
    return cleaned, None


def load_completed_ids(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "anon_id" in obj:
                done.add(obj["anon_id"])
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--variant", choices=["grpo", "sft"], required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_GRPO_PROMPT_FILE)
    parser.add_argument("--template-mode", choices=["grpo_thinkpe_imp", "sft_card"], default="grpo_thinkpe_imp")
    parser.add_argument("--use-jpg", action="store_true", help="Use JPEG copies instead of PNG (for JPEG sensitivity test)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "predictions.jsonl"
    meta_path = args.out_dir / "run_meta.json"

    if args.template_mode == "grpo_thinkpe_imp":
        template = load_grpo_template(args.prompt_file)
        template_source = str(args.prompt_file)
        require_imp = args.variant == "grpo"
    else:
        template = SFT_DEFAULT_TEMPLATE
        template_source = "inline_sft_model_card_template"
        require_imp = False

    # Fixed empty caption per task spec ("SDG 和 MagicAssessor 用固定空 caption")
    question = template.format(caption="")
    question_sha = sha256_text(question)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest["items"]
    if args.limit > 0:
        items = items[: args.limit]

    done_ids = load_completed_ids(results_path)
    pending = [x for x in items if x["anon_id"] not in done_ids]
    print(
        f"[{args.arm_name}] Total={len(items)} Completed={len(done_ids)} Pending={len(pending)} "
        f"use_jpg={args.use_jpg} batch_size={args.batch_size}",
        flush=True,
    )
    if not pending:
        print(f"[{args.arm_name}] Nothing pending; exiting cleanly.", flush=True)
        return

    torch.manual_seed(20261225)
    torch.cuda.manual_seed_all(20261225)
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
        local_files_only=True,
    ).eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t_load0
    print(f"[{args.arm_name}] Loaded in {load_seconds:.2f}s on {torch.cuda.get_device_name(0)}", flush=True)

    run_started = time.perf_counter()
    n_ok = 0
    n_fail = 0

    with torch.inference_mode(), results_path.open("a", encoding="utf-8") as out_f:
        for offset in range(0, len(pending), args.batch_size):
            batch = pending[offset : offset + args.batch_size]
            t0 = time.perf_counter()
            images = []
            actual_whs = []
            for row in batch:
                p = Path(row["jpg_path"] if args.use_jpg else row["png_path"])
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    images.append(rgb)
                    actual_whs.append([rgb.width, rgb.height])
            messages = [
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": question},
                        ],
                    },
                ]
                for img in images
            ]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_tensors="pt",
                return_dict=True,
            ).to("cuda:0")

            prompt_tokens = int(inputs.input_ids.shape[1])
            image_grid_thw = inputs.get("image_grid_thw")
            grid_list = image_grid_thw.tolist() if image_grid_thw is not None else [None] * len(batch)

            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )[:, prompt_tokens:]
            torch.cuda.synchronize()
            batch_elapsed = time.perf_counter() - t0
            per_item_elapsed = batch_elapsed / len(batch)
            texts = processor.batch_decode(gen_ids, skip_special_tokens=True)

            pad_id = processor.tokenizer.pad_token_id
            for row, wh, grid, ids, raw in zip(batch, actual_whs, grid_list, gen_ids.tolist(), texts, strict=True):
                n_gen = sum(1 for tok in ids if tok != pad_id)
                truncated = n_gen >= args.max_new_tokens
                boxes, err = parse_sdg_response(raw, require_importance=require_imp)
                if truncated and err is None:
                    err = "hit_max_new_tokens"
                if err is None:
                    n_ok += 1
                else:
                    n_fail += 1
                rec = {
                    "anon_id": row["anon_id"],
                    "stage": row["stage"],
                    "arm_name": args.arm_name,
                    "variant": args.variant,
                    "input_format": "jpeg" if args.use_jpg else "png",
                    "input_sha256": row["jpg_sha256"] if args.use_jpg else row["png_sha256"],
                    "orig_wh": wh,
                    "model_image_grid_thw": grid,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": n_gen,
                    "truncated": truncated,
                    "elapsed_s": round(per_item_elapsed, 4),
                    "batch_elapsed_s": round(batch_elapsed, 4),
                    "batch_size_actual": len(batch),
                    "boxes": boxes,
                    "parse_error": err,
                    "raw_response": raw,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            done_now = offset + len(batch)
            if done_now % 16 == 0 or done_now == len(pending):
                print(
                    f"[{args.arm_name}] {done_now}/{len(pending)} done | ok={n_ok} fail={n_fail} | "
                    f"elapsed={time.perf_counter() - run_started:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

    total_run_s = time.perf_counter() - run_started
    meta = {
        "arm_name": args.arm_name,
        "variant": args.variant,
        "model_dir": str(args.model_dir),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "script_sha256": sha256_file(Path(__file__)),
        "template_mode": args.template_mode,
        "template_source": template_source,
        "question_sha256": question_sha,
        "caption": "",
        "use_jpg": args.use_jpg,
        "decoder": f"PIL {PIL.__version__} RGB",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "do_sample": False,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "load_seconds": round(load_seconds, 3),
        "batch_run_seconds": round(total_run_s, 3),
        "items_processed_this_run": len(pending),
        "n_ok_this_run": n_ok,
        "n_fail_this_run": n_fail,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{args.arm_name}] Finished! ok={n_ok} fail={n_fail} peak_vram={meta['peak_vram_gb']}GB", flush=True)


if __name__ == "__main__":
    main()
