"""Score frozen two-person RL rollouts with SDG and compare archived Gemini scores."""

import argparse
import ast
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
from statistics import mean, pstdev
import time


SDG_REVISION = "c04b67d07bb6f0d51842e9ced5205215bb69f34f"
SDG_WEIGHTS = "7d37c57acbb1b1f5dab462514ffed8503834ee65179619720d96739bba9d25b1"
SDG_SOURCE = "23745709975315b3cf86a589629e28ed3525d35a"
FINAL_COMMIT = "9d6369cc824385e12a40c58d82a10f58e578dea193a1edf03b0582cea725e913"
FINAL_LORA = "0161684650cf75b97a8d5f7af2a4dbe98305d1beebaa27a730c4f240ca1dc98b"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_new(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def load_groups(checkpoint):
    """Read five committed batches and verify every paired image and policy identity."""
    groups = []
    expected = FINAL_COMMIT
    for step in range(5, 0, -1):
        marker = read(checkpoint / ".commit.json")
        if marker["step"] != step or marker["commit_sha256"] != expected:
            raise ValueError(f"Unexpected checkpoint {checkpoint}")
        if step == 5 and sha(checkpoint / "pytorch_lora_weights.safetensors") != FINAL_LORA:
            raise ValueError(f"Unexpected final LoRA {checkpoint}")
        phase = checkpoint.parent
        batch = marker["extra"]["next_batch_index"] - 1
        credit_path, = (phase / f"batch-{batch:04d}").glob("*/credit.json")
        group = credit_path.parent
        results = group / "judge_results"
        update = read(phase / f"update-{step:06d}.json")
        credit = read(credit_path)
        metrics = read(results / "metrics.json")
        reward = read(results / "reward.json")
        mapping = read(group / "private/candidate_mapping.json")
        manifest = read(group / "judge_workspace/manifest.json")
        if (not update["accepted"] or update["step"] != step
                or credit["config_signature"] != marker["run_signature"]
                or metrics["status"] != "ok"
                or manifest["person_count"] != 2
                or any(row["group_id"] != group.name
                       or row["policy_version"] != update["rollout_policy_version"]
                       for row in (credit, metrics, reward, mapping))):
            raise ValueError(f"Unverified frozen judge result {group}")

        rows = read(results / "response_validated.json")["candidates"]
        by_id = {row["candidate_id"]: row for row in rows}
        ids = reward["ordered_anonymous_ids"]
        if len(rows) != len(ids) or len(ids) != 8 or len(set(ids)) != 8 or set(ids) != set(by_id):
            raise ValueError(f"Candidate set mismatch {group}")
        task = (group / "judge_workspace/task.md").read_text(encoding="utf-8")
        caption = re.search(r"## 原始编辑指令\s+(.+?)\s+## 适用评价区域", task, re.S)[1]
        candidates = []
        for index, cid in enumerate(ids):
            entry = mapping["mapping"][cid]
            image = group / "judge_workspace" / "candidates" / cid / "full.png"
            image_sha = sha(image)
            raw = group / f"{index:04d}" / "image.canvas.png"
            if (entry["candidate_id"] != cid or entry["true_index"] != index
                    or image_sha != entry["workspace_full_sha256"]
                    or sha(raw) != entry["asset_sha256"] or image_sha != entry["asset_sha256"]):
                raise ValueError(f"Candidate image mismatch {image}")
            candidates.append(dict(cid=cid, path=str(image), sha256=image_sha, seed=entry["seed"],
                                   sdpose_count_reward=reward["global_rewards"][index]["person_count"],
                                   gemini=by_id[cid]))
        groups.append(dict(
            step=step, group=group.name, policy=update["rollout_policy_version"],
            generator_lora_sha256=read(Path(marker["parent"]["path"]) / ".commit.json")["files"][
                "pytorch_lora_weights.safetensors"],
            caption=caption, gemini_model=metrics["model"], cli_version=metrics["cli_version"],
            gemini_seconds=metrics["total_latency_s"], gemini_cache_hit=metrics["cache_hit"],
            gemini_tokens=metrics["total_usage"].get("total_tokens"), candidates=candidates,
            credit_path=str(credit_path), credit_sha256=credit["credit_sha256"],
            gemini_response_sha256=sha(results / "response_validated.json"),
        ))
        checkpoint = Path(marker["parent"]["path"])
        expected = marker["parent"]["commit_sha256"]
    return groups[::-1]


def prompts(source):
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            if any(isinstance(name, ast.Name) and name.id == "SFT_THINKPE_IMP_TEMPLATE"
                   for name in node.targets):
                return ast.literal_eval(node.value)
    raise ValueError("Missing SDG importance-weighted prompt")


def parse_response(raw):
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.S)
    if not match:
        raise ValueError("missing complete <answer> block")
    answer = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", match[1])
    boxes = json.loads(answer)
    if not isinstance(boxes, list):
        raise ValueError("answer is not a list")
    for item in boxes:
        if not isinstance(item, dict):
            raise ValueError("defect is not an object")
        coords = item.get("box_2d")
        importance = item.get("importance")
        if (item.get("label") not in {"artifact", "misalignment"}
                or not isinstance(item.get("description", item.get("desc")), str)
                or type(importance) not in (float, int) or not 0 <= importance <= 100
                or not isinstance(coords, list) or len(coords) != 4
                or any(type(n) not in (float, int) or not 0 <= n <= 1000 for n in coords)
                or coords[0] >= coords[2] or coords[1] >= coords[3]):
            raise ValueError(f"invalid defect: {item}")
    return boxes


def predict(args, groups):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if sha(args.model / "model.safetensors") != SDG_WEIGHTS:
        raise ValueError("SDG weights failed SHA256 verification")
    template = prompts(args.prompt_file)
    args.output.mkdir(parents=True, exist_ok=True)
    write_new(args.output / "manifest.json", dict(
        model=str(args.model), hf_revision=SDG_REVISION, weights_sha256=SDG_WEIGHTS,
        upstream_source=SDG_SOURCE, prompt_source_sha256=sha(args.prompt_file),
        script_sha256=sha(Path(__file__)),
        checkpoint=str(args.checkpoint), dtype="bfloat16", attention="sdpa",
        torch=torch.__version__, transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(), greedy=True,
        batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
        groups=groups,
    ))
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda:0"}, local_files_only=True,
    ).eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t0
    print(f"Loaded SDG in {load_seconds:.2f}s", flush=True)
    write_new(args.output / "runtime.json", {"load_seconds": load_seconds})
    with torch.inference_mode():
        for group in groups:
            start = time.perf_counter()
            candidates = sorted(group["candidates"], key=lambda row: row["cid"])
            question = template.format(caption=group["caption"])
            output = []
            for offset in range(0, len(candidates), args.batch_size):
                batch = candidates[offset:offset + args.batch_size]
                images = []
                for row in batch:
                    with Image.open(row["path"]) as image:
                        images.append(image.convert("RGB"))
                messages = [
                    [{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": [{"type": "image", "image": image},
                                                  {"type": "text", "text": question}]}]
                    for image in images
                ]
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, padding=True,
                    return_tensors="pt", return_dict=True,
                ).to("cuda:0")
                prompt_tokens = inputs.input_ids.shape[1]
                response_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                              do_sample=False)[:, prompt_tokens:]
                texts = processor.batch_decode(response_ids, skip_special_tokens=True)
                for row, ids, raw in zip(batch, response_ids.tolist(), texts, strict=True):
                    try:
                        boxes, error = parse_response(raw), None
                    except ValueError as exc:
                        boxes, error = None, str(exc)
                    output.append(dict(cid=row["cid"], sha256=row["sha256"],
                                       generated_tokens=sum(x != processor.tokenizer.pad_token_id for x in ids),
                                       boxes=boxes, error=error, raw=raw))
                print(f"{group['group']} {offset + len(batch)}/8 after "
                      f"{time.perf_counter() - start:.1f}s", flush=True)
            torch.cuda.synchronize()
            write_new(args.output / f"sdg-{group['step']}.json", dict(
                group=group["group"], seconds=time.perf_counter() - start, candidates=output))
    write_new(args.output / "gpu_memory.json", dict(peak_bytes=torch.cuda.max_memory_allocated()))


def cost(boxes):
    """Mean artifact and combined cost on a 64×64 grid, using BoxFlow's two weights."""
    import numpy as np

    masks = {name: np.zeros((64, 64)) for name in ("artifact", "misalignment")}
    for box in boxes:
        x0, y0, x1, y1 = [int(v * 64 / 1000) for v in box["box_2d"]]
        cells = masks[box["label"]][y0:y1, x0:x1]
        np.maximum(cells, box["importance"] / 100, out=cells)
    artifact = 0.50 * masks["artifact"].mean()
    combined = artifact + 0.05 * masks["misalignment"].mean()
    return float(artifact), float(combined)


def iou(box, other):
    x0, y0, x1, y1 = box
    a0, b0, a1, b1 = other
    overlap = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
    return overlap / ((x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - overlap)


def overlapping_regions(gemini, boxes):
    artifact_boxes = [box["box_2d"] for box in boxes if box["label"] == "artifact"]
    return [dict(
        region=row["region_id"], body_part=row["body_part"], severity=row["severity"],
        error_type=row["error_type"], gemini_box=row["bbox"],
        best_iou=max((iou(row["bbox"], other) for other in artifact_boxes), default=0.0),
    ) for row in gemini["regions"]
        if row["evaluable"] and row["bbox"] and row["severity"] in {"obvious", "severe", "critical"}
        and row["body_part"] in {"left_hand", "right_hand", "face", "body"}]


def frozen_masks(group):
    import torch

    metadata_path = Path(group["credit_path"])
    metadata = read(metadata_path)
    tensor_path = metadata_path.with_suffix(".pt")
    if sha(tensor_path) != group["credit_sha256"]:
        raise ValueError(f"Frozen credit tensors failed SHA256 verification: {tensor_path}")
    tensors = torch.load(tensor_path, map_location="cpu", weights_only=True)
    height, width = metadata["hw"]
    if height % 16 or width % 16:
        raise ValueError(f"Unaligned canvas: {metadata['hw']}")
    masks = tensors["masks"].reshape(8, len(metadata["region_ids"]), height // 16, width // 16)
    return metadata, masks.numpy()


def negative_credit_coverage(metadata, masks, index, boxes):
    """Check where artifact rectangles land on the original Gemini token masks."""
    import numpy as np

    height, width = masks.shape[-2:]
    covered = np.zeros((height, width), dtype=bool)
    for box in boxes:
        if box["label"] == "artifact" and box["importance"] > 0:
            x0, y0, x1, y1 = box["box_2d"]
            covered[int(y0 * height / 1000):int(y1 * height / 1000),
                    int(x0 * width / 1000):int(x1 * width / 1000)] = True
    rows = []
    candidates = zip(metadata["region_ids"], masks[index], metadata["advantage"][index], strict=True)
    for name, mask, advantage in candidates:
        if name.rsplit(":", 1)[-1] in {"face", "left_hand", "right_hand"} and advantage < 0 and mask.any():
            rows.append(dict(region=name, advantage=advantage,
                             covered_weight=float(mask[covered].sum() / mask.sum())))
    return rows


def tau(x, y):
    from scipy.stats import kendalltau

    value = float(kendalltau(x, y).statistic)
    return value if math.isfinite(value) else None


def summarize(output):
    groups = read(output / "manifest.json")["groups"]
    summary = []
    for group in groups:
        credit, masks = frozen_masks(group)
        sdg = read(output / f"sdg-{group['step']}.json")
        by_id = {row["cid"]: row for row in sdg["candidates"]}
        if (sdg["group"] != group["group"] or len(sdg["candidates"]) != 8
                or set(by_id) != {row["cid"] for row in group["candidates"]}):
            raise ValueError(f"SDG candidate set mismatch for {group['group']}")
        rows = []
        for index, candidate in enumerate(group["candidates"]):
            cid, gemini = candidate["cid"], candidate["gemini"]
            result = by_id[cid]
            if result["sha256"] != candidate["sha256"]:
                raise ValueError(f"SDG input SHA mismatch for {group['group']} {cid}")
            boxes = result["boxes"]
            artifact, combined = cost(boxes) if boxes is not None else (None, None)
            artifacts = None if boxes is None else [b for b in boxes if b["label"] == "artifact"]
            rows.append(dict(
                cid=cid, seed=candidate["seed"], sdg_valid=boxes is not None,
                artifact_count=None if artifacts is None else len(artifacts),
                max_artifact_importance=None if artifacts is None else max(
                    (b["importance"] for b in artifacts), default=0),
                artifact_cost=artifact, combined_cost=combined,
                gemini_overall=sum(int(k) * v / 100 for k, v in gemini["overall_distribution"].items()),
                gemini_severe_anatomy=gemini["anatomy_diagnosis"]["severe_anatomy_defect"],
                gemini_count_ok=gemini["preservation"]["person_count_correct"],
                sdpose_count_reward=candidate["sdpose_count_reward"],
                box_agreement=None if boxes is None else overlapping_regions(gemini, boxes),
                negative_credit_coverage=None if boxes is None else negative_credit_coverage(
                    credit, masks, index, boxes),
            ))
        valid = [row for row in rows if row["sdg_valid"]]
        gemini_score = [row["gemini_overall"] for row in valid]
        combined = [row["combined_cost"] for row in valid]
        summary.append(dict(
            group=group["group"], gemini_model=group["gemini_model"], cli_version=group["cli_version"],
            gemini_seconds=group["gemini_seconds"], gemini_cache_hit=group["gemini_cache_hit"],
            gemini_tokens=group["gemini_tokens"], sdg_seconds=sdg["seconds"],
            sdg_generated_tokens=sum(row["generated_tokens"] for row in sdg["candidates"]),
            comparison_pairs=len(valid),
            tau_artifacts=tau([-row["artifact_cost"] for row in valid], gemini_score),
            tau_combined=tau([-value for value in combined], gemini_score),
            sdg_combined_std=pstdev(combined) if combined else None,
            candidates=rows,
        ))
    macro = {}
    for metric in ("tau_artifacts", "tau_combined"):
        defined = [row[metric] for row in summary if row[metric] is not None]
        macro[metric] = mean(defined) if defined else None
    write_new(output / "summary.json", dict(groups=summary, macro=macro))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not args.summarize:
        if not all((args.checkpoint, args.model, args.prompt_file)):
            parser.error("scoring needs --checkpoint, --model and --prompt-file")
        predict(args, load_groups(args.checkpoint))
    summarize(args.output)


if __name__ == "__main__":
    main()
