#!/usr/bin/env python3
"""Run MagicAssessor-7B (Qwen2.5-VL) offline inference on strictly anonymous inputs.

Uses official MagicMirror base_info.py template (commit 08668d46890a958d32a438444299861f568ae361)
with fixed empty prompt (""), deterministic greedy decoding, and parses \boxed{...} JSON/dict.
Separates human anatomy L3 labels from non-anatomical L2/L3 labels.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any

import PIL
from PIL import Image

DEFAULT_BASE_INFO = Path(
    "/data/shangguanrz/pic-edit-experiments/RL/双人手脸畸形检测与身份保持离线对照-20261225/data/upstream_refs/magicmirror_base_info.py"
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_magicmirror_prompt(base_info_path: Path) -> str:
    import sys
    import types

    # Official magicmirror_base_info.py imports `mathruler.grader.extract_boxed_content`
    # only for downstream grading helpers; stub it in-memory without mutating qwen21 env.
    injected = []
    if "mathruler" not in sys.modules:
        m_pkg = types.ModuleType("mathruler")
        m_sub = types.ModuleType("mathruler.grader")
        m_sub.extract_boxed_content = extract_balanced_boxed
        m_pkg.grader = m_sub
        sys.modules["mathruler"] = m_pkg
        sys.modules["mathruler.grader"] = m_sub
        injected = ["mathruler", "mathruler.grader"]
    try:
        spec = importlib.util.spec_from_file_location("_mm_base_info", str(base_info_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        raw_prompt = mod.get_prompt("")
    finally:
        for k in injected:
            sys.modules.pop(k, None)
    # Remove literal "<image>" prefix because Qwen2.5-VL chat template inserts image tokens via content list
    if raw_prompt.startswith("\n<image>"):
        raw_prompt = raw_prompt[len("\n<image>") :]
    elif raw_prompt.startswith("<image>"):
        raw_prompt = raw_prompt[len("<image>") :]
    return raw_prompt.strip()


def extract_balanced_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def parse_magicassessor_response(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    has_think = "<think>" in raw and "</think>" in raw
    boxed = extract_balanced_boxed(raw)
    if boxed is None:
        return None, "missing_boxed_block"
    parsed = None
    try:
        parsed = json.loads(boxed)
    except Exception:
        try:
            parsed = ast.literal_eval(boxed)
        except Exception as exc:
            return None, f"boxed_parse_error: {exc}"
    if not isinstance(parsed, dict):
        return None, "boxed_not_dict"
    whether_normal = parsed.get("Whether Normal")
    if not isinstance(whether_normal, bool):
        return None, f"invalid_whether_normal: {whether_normal}"

    abn_raw = parsed.get("Type of Abnormality", parsed.get("Type of Deformity", {}))
    if whether_normal:
        abn_raw = {}
    elif not isinstance(abn_raw, dict):
        return None, f"invalid_abnormality_dict: {type(abn_raw).__name__}"

    human_anatomy_l3: list[str] = []
    non_anatomy_l2: list[str] = []
    non_anatomy_l3: list[str] = []
    for k, v in (abn_raw or {}).items():
        if k == "L2: Abnormal Human Anatomy":
            if isinstance(v, list):
                human_anatomy_l3.extend(str(x) for x in v)
            elif v is True:
                human_anatomy_l3.append("L3: Abnormal Human Anatomy")
        else:
            non_anatomy_l2.append(str(k))
            if isinstance(v, list):
                non_anatomy_l3.extend(str(x) for x in v)

    return (
        {
            "has_think": has_think,
            "whether_normal": whether_normal,
            "raw_abnormality": abn_raw,
            "human_anatomy_l3": human_anatomy_l3,
            "non_anatomy_l2": non_anatomy_l2,
            "non_anatomy_l3": non_anatomy_l3,
            "has_hand_deformity": "L3: Hand Structure Deformity" in human_anatomy_l3,
            "has_face_deformity": "L3: Facial Structure Deformity" in human_anatomy_l3,
            "has_limb_or_body_deformity": any(
                x in human_anatomy_l3
                for x in (
                    "L3: Limb Structure Deformity",
                    "L3: Trunk Structure Deformity",
                    "L3: Foot Structure Deformity",
                    "L3: Abnormal Human Anatomy",
                    "L3: Abnormal and Uncoordinated Posture",
                )
            ),
            "has_any_human_anatomy": len(human_anatomy_l3) > 0,
            "has_non_anatomy_only": (not whether_normal) and len(human_anatomy_l3) == 0 and len(non_anatomy_l2) > 0,
        },
        None,
    )


def load_completed_ids(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                if "anon_id" in obj:
                    done.add(obj["anon_id"])
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-name", default="3_手脸分类_MagicAssessor")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-info", type=Path, default=DEFAULT_BASE_INFO)
    parser.add_argument("--use-jpg", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "predictions.jsonl"
    meta_path = args.out_dir / "run_meta.json"

    question = load_magicmirror_prompt(args.base_info)
    question_sha = sha256_text(question)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest["items"]
    if args.limit > 0:
        items = items[: args.limit]

    done_ids = load_completed_ids(results_path)
    pending = [x for x in items if x["anon_id"] not in done_ids]
    print(f"[{args.arm_name}] Total={len(items)} Completed={len(done_ids)} Pending={len(pending)}", flush=True)
    if not pending:
        return

    torch.manual_seed(20261225)
    torch.cuda.manual_seed_all(20261225)
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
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
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": question},
                        ],
                    }
                ]
                for img in images
            ]
            texts_in = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
            inputs = processor(
                text=texts_in,
                images=images,
                padding=True,
                return_tensors="pt",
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
            decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)

            pad_id = processor.tokenizer.pad_token_id
            for row, wh, grid, ids, raw in zip(batch, actual_whs, grid_list, gen_ids.tolist(), decoded, strict=True):
                n_gen = sum(1 for tok in ids if tok != pad_id)
                truncated = n_gen >= args.max_new_tokens
                parsed, err = parse_magicassessor_response(raw)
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
                    "parsed": parsed,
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
        "model_dir": str(args.model_dir),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "script_sha256": sha256_file(Path(__file__)),
        "base_info_path": str(args.base_info),
        "base_info_sha256": sha256_file(args.base_info),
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
