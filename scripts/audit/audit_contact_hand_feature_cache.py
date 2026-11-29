#!/usr/bin/env python3
"""Require every Contact Hand feature-cache key to come from a real manifest row."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def compare_cache_keys(expected, actual):
    unexpected = sorted(actual - expected)
    return {"expected_unique_keys": len(expected), "cached_keys": len(actual),
            "unexpected_keys": unexpected, "unsampled_expected_keys": len(expected - actual),
            "passed": bool(actual) and not unexpected}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--local-size", type=int, default=512)
    parser.add_argument("--dtype", default="torch.bfloat16")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    from diffusers.models.transformers import transformer_qwenimage21
    from diffusers.pipelines.qwenimage21 import pipeline_qwenimage21
    from src.pose_control.contact_hand_adapter import training
    from src.pose_control.contact_hand_adapter.training import feature_cache_key, load_manifest, load_training_pair
    from src.pose_edit.common import sha256_file

    package = Path(training.__file__).parent
    runtime_sources = ("appearance", "augmentation", "conditions", "geometry", "integration", "model",
                       "objectives", "prior", "routing", "runtime", "training")
    source_hashes = {name: sha256_file(package / f"{name}.py") for name in runtime_sources}
    common = dict(
        base_sha=args.base_sha, code_sha=source_hashes["training"] + ":" + source_hashes["runtime"],
        transformer_sha=sha256_file(transformer_qwenimage21.__file__),
        pipeline_sha=sha256_file(pipeline_qwenimage21.__file__), dtype=args.dtype, device=args.device,
    )
    records = load_manifest(args.manifest)
    expected = set()
    for record in records:
        pair = load_training_pair(record, local_size=args.local_size)
        if pair.cache_binding is None:
            raise ValueError("Missing pair cache binding")
        target_sha, context_sha, synthetic_seed = pair.cache_binding
        expected.add(feature_cache_key(**common, source_hashes=pair.source_hashes, context_sha=context_sha,
                                       target_sha=target_sha, prompt=pair.prompt,
                                       canvas_sha=pair.condition.canvas.fingerprint(), synthetic_seed=synthetic_seed))
    actual = {path.stem for path in args.cache.glob("*.pt")}
    output = {"manifest": str(args.manifest.resolve()), "manifest_sha256": sha256_file(args.manifest),
              "manifest_rows": len(records), "cache": str(args.cache.resolve()), **common,
              **compare_cache_keys(expected, actual)}
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    if not output["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
