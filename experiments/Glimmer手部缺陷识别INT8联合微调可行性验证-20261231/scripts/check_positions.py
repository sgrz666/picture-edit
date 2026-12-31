"""Check the installed HF patch embedder against Glimmer 1.5's raster convention.

CPU only. The reference uses TorchTitan's pixel-center sampling convention,
see torchtitan/models/muse_spark/vision_encoder.py::_get_pos_emb.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionPatchEmbedder,
)


@torch.no_grad()
def check(folder):
    torch.manual_seed(20261231)
    cfg = MuseGlimmerConfig.from_pretrained(folder, local_files_only=True).vision_config
    if not cfg.use_ij_pos_encoding:
        raise ValueError("Glimmer 1.5 raster positions required")
    embed = MuseGlimmerVisionPatchEmbedder(cfg).float().eval()
    # Only the first four random channels are needed to detect swapped axes.
    raw = (
        embed.position_embedding_table.weight[:, :4]
        .reshape(32, 32, 4)
        .permute(2, 0, 1)[None]
    )
    out = {}
    for h, w in [(24, 32), (74, 100)]:
        patch = torch.zeros(h * w, embed.patch_embedding.in_features)
        actual = embed(patch, torch.tensor([[1, h, w]]))[:, :4]
        y, x = torch.meshgrid(
            torch.linspace(-1 + 1 / h, 1 - 1 / h, h),
            torch.linspace(-1 + 1 / w, 1 - 1 / w, w),
            indexing="ij",
        )
        grid = torch.stack((x, y), -1).unsqueeze(0)
        expected = (
            F.grid_sample(
                raw, grid, mode="bilinear", padding_mode="zeros", align_corners=False
            )[0]
            .flatten(1)
            .T
        )
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=0)
        out[f"{h}x{w}"] = {
            "max_abs_fp32": (actual - expected).abs().max().item(),
            "transposed_max_abs": (
                actual - expected.reshape(h, w, 4).transpose(0, 1).reshape(-1, 4)
            )
            .abs()
            .max()
            .item(),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.folder), indent=2))
