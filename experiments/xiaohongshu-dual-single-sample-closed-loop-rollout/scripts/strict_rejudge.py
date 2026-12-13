"""Run the strict offline evaluation on the same locked eight candidates."""
import argparse
from dataclasses import replace
import getpass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from uuid import uuid4
from PIL import Image

from compare_judges import bind, read, write
from src.pose_control.qwen21_semantic_rl.config import (
    JudgeBudgetSpec, JudgeConfigSpec, assert_no_secrets, load_config, sha256_json,
)
from src.pose_control.qwen21_semantic_rl.judge import strict
from src.pose_control.qwen21_semantic_rl.judge.auth import prepare_images
from src.pose_control.qwen21_semantic_rl.judge.backends import DEEPSEEK_REVISION, make_backend
from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient, _unique_pairs


def jobs(root):
    directory, refs, images, lock, _, policy = bind(root)
    path = directory / "credit.json"
    if sha256(path.read_bytes()).hexdigest() != "566c0aa202a6c572439f7f4fb9f5e685dba40e22c3c208a58887c2f397b3fa52":
        raise ValueError("Unexpected candidate geometry")
    credit = read(path)
    if (credit["policy_version"], credit["condition_sha256"]) != policy:
        raise ValueError("Unexpected policy")
    for stage in strict.PARTS:
        for i, image in enumerate(images):
            row = credit["candidates"][i]
            if row["candidate"] != image.path.parent.name:
                raise ValueError("Misaligned reference regions")
            assets = strict.inputs(stage, image, refs, lock.regions, row["reference_regions"], credit["hw"])
            prompt = strict.COMMON + "\n" + strict.PROMPTS[stage]
            if stage == "preserve":
                prompt += "\n" + lock.original_prompt
            yield i + 42, stage, prompt, assets


def proof(prompt, stage, assets):
    evidence = []
    for part in prepare_images(assets, allowed_classes=[], external=False):
        with Image.open(BytesIO(part.png)) as im:
            evidence.append(dict(label=part.label, size=list(im.size), rgb=sha256(im.convert("RGB").tobytes()).hexdigest()))
    if stage == "hands" and evidence[-1]["rgb"] in {r["rgb"] for r in evidence[1:-1]}:
        raise ValueError("Interaction duplicated a single-hand crop")
    return dict(prompt_sha=sha256_json([strict.VERSION, prompt, strict.schema(stage)]), images=evidence)


def unwrap(text):
    match = re.fullmatch(r"\s*```(?:json)?\s*(\{.*\})\s*```\s*", text, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else text


def recover(out, work, signature):
    """Only accept complete JSON in earlier fenced replies with the same image bytes and prompt."""
    receipts = sorted((read(p) for p in (out / "receipts").glob("*/*.json")), key=lambda x: x["written_at"])
    for seed, stage, prompt, assets in work:
        path = out / f"{seed}-{stage}.json"
        if path.exists():
            continue
        images = [dict(label=x.label, sha256=x.sha256) for x in prepare_images(assets, allowed_classes=[], external=False)]
        for row in receipts:
            req = row["request"]
            if (row["error"] != "schema_validation" or req["rubric_sha"] != signature or
                    req["images"] != images or req["prompt"] != prompt or req["schema_name"] != "strict_" + stage):
                continue
            choice = json.loads(row["response"]["text"])["choices"][0]
            content = choice["message"]["content"]
            if choice["finish_reason"] != "stop" or unwrap(content) == content:
                continue
            try:
                data = json.loads(unwrap(content), object_pairs_hook=_unique_pairs)
                strict.validate(stage, data)
                assert_no_secrets(data, context="recovered reply")
            except ValueError:
                continue
            write(path, dict(status="ok", data=data, rubric_sha=signature, cache_key=row["cache_key"],
                             recovered_fence=True, receipt_attempt=row["attempt"]))
            print("Verified fenced reply", seed, stage)
            break


class StrictTransport:
    """Accept a single Markdown JSON fence but never rewrite an observation."""

    def __init__(self, cfg, out):
        self.backend = make_backend(cfg)
        self.revision, self.model, self.paid = self.backend.revision, self.backend.model, self.backend.paid
        self.out = out

    def complete(self, **request):
        reply = self.backend.complete(**request)
        assert_no_secrets(reply.text, context="judge response")
        if not self.paid:
            folder = self.out / "local-replies"
            folder.mkdir(exist_ok=True)
            write(folder / f"{uuid4().hex}.json", dict(stage=request["schema_name"], text=reply.text,
                  image=sha256(request["images"][0][1]).hexdigest()))
        return replace(reply, text=unwrap(reply.text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=["qwen", "deepseek", "check"], default="check")
    parser.add_argument("--stages", nargs="+", choices=list(strict.PARTS), help="Run only these checks without aggregating")
    parser.add_argument("--offline", action="store_true", help="Verify existing rows and receipts without model calls")
    args = parser.parse_args()
    root = args.round.resolve()
    out = args.output.resolve() / args.backend
    work = list(jobs(root))
    proofs = {f"{seed}-{stage}": proof(prompt, stage, assets) for seed, stage, prompt, assets in work}
    print(len(proofs), "requests", sha256_json(proofs), flush=True)
    if args.backend == "check":
        return
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "verified.json").exists():
        raise FileExistsError("Evaluation already completed")
    manifest = out / "inputs.json"
    if not manifest.exists():
        write(manifest, proofs)
    if read(manifest) != proofs:
        raise ValueError("Inputs differ from the saved evaluation")
    if args.backend == "qwen":
        if not args.offline:
            import torch
            if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 26 * 2**30:
                raise RuntimeError("Require one visible GPU and 26 GiB available")
            torch.cuda.set_per_process_memory_fraction(24 * 2**30 / torch.cuda.mem_get_info()[1])
        cfg = load_config(root / "rollout.attempt-01/config.json").judge
        if cfg.backend != "qwen_vl" or cfg.allowed_upload_classes != [] or cfg.base_url:
            raise ValueError("Expected local-only Qwen3-VL")
        cfg = replace(cfg, max_tokens=2048, concurrency=1)
    else:
        cfg = JudgeConfigSpec(model_revision=DEEPSEEK_REVISION, logprobs=False, max_tokens=16384,
                              max_retries=1, schema_retries=1, concurrency=5, timeout_s=200,
                              allowed_upload_classes=["xiaohongshu_real_person_rgb", "pose_skeleton_render"],
                              budget=JudgeBudgetSpec(max_total_tokens=2_000_000, max_cost_cny=11.43))
        if not args.offline and not os.environ.get("DEEPSEEK_API_KEY"):
            os.environ["DEEPSEEK_API_KEY"] = getpass.getpass("Judge key: ")
    cfg = replace(cfg, cache_root=str(out / "cache"), receipt_root=str(out / "receipts"))
    client = JudgeClient(cfg, backend=StrictTransport(cfg, out))
    signature = sha256_json([strict.VERSION, client.backend.revision, proofs])
    if args.backend == "deepseek":
        recover(out, work, signature)

    def evaluate(job):
        seed, stage, prompt, assets = job
        file = out / f"{seed}-{stage}.json"
        if file.exists():
            saved = read(file)
            if saved["rubric_sha"] != signature:
                raise ValueError("Stale judge response")
            return saved
        if args.offline:
            raise ValueError(f"Missing {file.name}")
        schema = strict.schema(stage)
        # Never send a second request for an already valid response. Use a separate
        # cache key for new attempts so prior invalid receipts remain immutable.
        attempts = [prompt, prompt + "\n只返回 JSON 对象，禁止 Markdown，不要输出 schema。"
                    "用英文键名，error 只能填枚举中的一个英文值。最外层键必须且仅为 "
                    + json.dumps(list(schema["properties"])) + "。"]
        for index, instruction in enumerate(attempts):
            result = client.evaluate(instruction, assets, schema_name="strict_" + stage, schema=schema,
                                     validator=lambda x: strict.validate(stage, x), rubric_sha=signature,
                                     repeat_index=1 + index, prompt_version=strict.VERSION)
            if result.error != "schema_validation":
                break
        print(seed, stage, result.status, result.error, round(result.latency_s, 2), flush=True)
        if result.status == "ok":
            write(file, dict(result.record(), format_retry=index, instruction_sha=sha256_json(instruction)))
        elif result.error not in ("schema_validation", "response_truncated"):
            raise RuntimeError(result.error)
        return result.record()

    if args.stages:
        work = [job for job in work if job[1] in args.stages]
    rows = client.evaluate_many([lambda job=job: evaluate(job) for job in work])
    if args.stages:
        return
    results = {}
    for seed in range(42, 50):
        group = {stage: row for (n, stage, _, _), row in zip(work, rows, strict=True) if n == seed}
        invalid = [k for k, v in group.items() if v["status"] != "ok"]
        results[seed] = dict(invalid=invalid) if invalid else strict.adjudicate({k: v["data"] for k,v in group.items()})
    if any("invalid" in row for row in results.values()):
        raise RuntimeError("Incomplete judge batch; keep successful rows and retry only missing requests")
    write(out / "verified.json", dict(model=client.backend.model, revision=client.backend.revision, protocol=strict.VERSION,
                                    signature=signature, inputs=sha256_json(proofs), results=results,
                                    budget=client.ledger.summary() if client.ledger else None))


if __name__ == "__main__":
    main()
