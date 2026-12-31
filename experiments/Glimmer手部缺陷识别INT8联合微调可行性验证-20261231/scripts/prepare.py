"""Inspect the real 30B index on meta, or create a synthetic in-memory test model."""

import argparse
import hashlib
import json
import torch
from pathlib import Path
from transformers import (
    MuseGlimmerForConditionalGeneration as Model,
    MuseGlimmerConfig as Config,
)


def inventory(folder):
    for name, sha in [
        (
            "config.json",
            "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e",
        ),
        (
            "model.safetensors.index.json",
            "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780",
        ),
    ]:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"wrong revision for {name}")
    index = json.loads((folder / "model.safetensors.index.json").read_bytes())
    config = Config.from_pretrained(folder, local_files_only=True)
    with torch.device("meta"):
        m = Model(config)
    if set(m.state_dict()) != set(index["weight_map"]):
        raise ValueError("HF parameter names differ from the published index")
    stats = {}
    for name, layer in m.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        k = name.split(".")[1] if name.startswith("model.") else name
        g = stats.setdefault(k, dict(count=0, params=0, lora=0))
        g["count"] += 1
        g["params"] += layer.weight.numel()
        if k != "lm_head" and "patch_embedder" not in name:
            g["lora"] += (layer.in_features + layer.out_features) * 8
    total = sum(p.numel() for p in m.parameters())
    if total * 2 != index["metadata"]["total_size"]:
        raise ValueError("parameter storage mismatch")
    print(
        json.dumps(
            dict(keys=len(m.state_dict()), params=total, linears=stats), indent=2
        )
    )


def create_fixture(folder):
    torch.manual_seed(20261231)
    tiny = Config(
        vision_config=dict(
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=4,
            num_hidden_layers=2,
            patch_size=14,
            patch_temporal=2,
            merge_size=2,
            pos_emb_height=8,
            pos_emb_width=8,
            max_position_embeddings=64,
            use_ij_pos_encoding=True,
            video_compression_ratio=4,
            rope_parameters=dict(rope_type="axial", rope_theta=10000.0),
        ),
        text_config=dict(
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_hidden_layers=2,
            vocab_size=512,
            max_position_embeddings=512,
            sliding_window=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            use_cache=False,
        ),
        out_hidden_size=512,
        projector_hidden_size=128,
        image_token_id=510,
        video_token_id=511,
    )
    m = Model(tiny).to(torch.bfloat16)
    print("tiny parameters", sum(p.numel() for p in m.parameters()))
    folder.mkdir(exist_ok=False)
    m.save_pretrained(folder)
    for p in sorted(folder.iterdir()):
        print(p, hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inventory", "fixture"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.mode == "inventory":
        inventory(args.folder)
    else:
        create_fixture(args.folder)
