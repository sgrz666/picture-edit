"""Read-only replay of Source A background rewards on the locked dual-person round."""
import argparse
import json
from pathlib import Path

from PIL import Image

from src.pose_control.qwen21_full.native_rl.background import prepare_source_background
from src.pose_control.qwen21_semantic_rl.catalog import load_foreground, load_source_canvas, load_target_canvas
from src.pose_control.qwen21_semantic_rl.config import sha256_bytes, sha256_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=Path)
    args = parser.parse_args()
    root = args.round.resolve()
    catalog = root / "catalog"
    manifest = json.loads((catalog / "manifest.json").read_bytes())
    signature = manifest.pop("manifest_sha256")
    if signature != sha256_json(manifest):
        raise ValueError("Unexpected catalog hash")
    src = catalog / "source.png"
    if sha256_bytes(src.read_bytes()) != manifest["groups"][0]["source"]["sha256"]:
        raise ValueError("Unexpected source hash")
    masks = load_foreground(catalog, manifest)
    source = load_source_canvas(manifest)
    target = load_target_canvas(manifest)
    with Image.open(src) as image:
        mapped, reason = prepare_source_background(image, source, target, masks["source"], masks["target"])
    if mapped is None:
        raise ValueError(reason)
    metrics = {}
    attempt = root / "rollout.attempt-02"
    images = sorted((attempt / "rollouts").glob("000?/image.png"))
    images.extend(sorted((attempt / "fixed").glob("*.png")))
    images.extend(sorted((root / "correction.attempt-01/cases").glob("*/*/corrected.png")))
    for path in images:
        with Image.open(path) as image:
            metrics[path.relative_to(root).as_posix()] = dict(sha256=sha256_bytes(path.read_bytes()),
                                                              **mapped.score(image.convert("RGB")))
    if len(images) != 15:
        raise ValueError("Expected 8 rollout, 2 fixed and 5 correction images")
    result = dict(catalog=signature, mapping=mapped.mapping, support=int(mapped.support.sum()),
                  valid=int(target.valid_mask().sum()), images=metrics)
    with (root / "comparison/background-replay.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
