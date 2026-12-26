"""Compare NFT timestep estimators with a frozen diagonal velocity probe on CPU.

No Qwen checkpoint, network, scoring calls or updates. Historical endpoints may
only be read for this diagnostic. No candidate is returned to the trainer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_semantic_rl.config import sha256_json
from src.pose_control.qwen21_semantic_rl.nft_regions import RegionScores, prepare_regions
from src.pose_control.qwen21_semantic_rl.nft_schedule import (
    noise_stage,
    sample_positions,
    stage_slot_multipliers,
)
from src.pose_control.qwen21_semantic_rl.rollout_bank import digest, read
from src.pose_control.qwen21_semantic_rl.spatial_nft import spatial_nft_loss


def read_bank(path, expected):
    """Check the committed digest and each file consumed, without reading any RGB files."""
    marker = read(path / "bank.commit.json")
    if (not expected or marker.pop("sha256") != expected or sha256_json(marker) != expected
            or marker["schema"] != "face_hand_bank_v1" or marker["status"] != "eligible"):
        raise ValueError("Bank commit SHA or eligibility mismatch")

    def checked(name):
        src = path / name
        if digest(src) != marker["files"][name]:
            raise ValueError(f"Changed {name}")
        return read(src) if name.endswith(".json") else torch.load(src, map_location="cpu", weights_only=True)

    binding = marker["binding"]
    credit, tensors = checked("credit.json"), checked("credit.pt")
    if (credit["policy_version"] != binding["policy"] or credit["steps"] != 40
            or credit["credit_sha256"] != marker["files"]["credit.pt"]):
        raise ValueError("Credit binding mismatch")
    seeds, clean = [], []
    for i in range(8):
        r = checked(f"{i:04d}/rollout.json")
        geometry = native_pad(r["output_hw"], center=any(r["valid_rect"][:2]))
        if (r["seed"] != binding["seed"] + i or r["policy_version"] != binding["policy"]
                or r["condition"]["condition_sha256"] != credit["condition_sha256"]
                or list(geometry.valid_rect) != r["valid_rect"] or list(geometry.canvas_hw) != binding["hw"]
                or r["trajectory"]["sha256"] != marker["files"][f"{i:04d}/trajectory.pt"]):
            raise ValueError("Rollout binding mismatch")
        if i == 0:
            canvas, sigmas = geometry, r["schedule"]["sigmas"]
        if (canvas != geometry or sigmas != r["schedule"]["sigmas"] or len(sigmas) != 41
                or not all(0 <= b < a <= 1 for a, b in zip(sigmas, sigmas[1:]))):
            raise ValueError("Mismatched schedules or canvases")
        seeds.append(r["seed"])
        clean.append(checked(f"{i:04d}/trajectory.pt")["final_latent"].float())
    scores = RegionScores(tuple(seeds), tuple(credit["region_ids"]), tensors["masks"],
                          torch.tensor(credit["advantage"]), tensors.get("severe_tokens"))
    return torch.cat(clean), scores, canvas.token_valid_coverage().flatten(), sigmas


def synthetic(seed):
    clean = torch.randn(8, 16, 8, generator=torch.Generator().manual_seed(seed))
    masks = torch.eye(2).repeat_interleave(8, dim=1).expand(8, -1, -1)
    scores = RegionScores(tuple(range(8)), ("p1:face", "p1:right_hand"), masks,
                          torch.tensor([[.8, -.8], [-.6, .6]] * 4))
    return clean, scores, torch.ones(16), torch.linspace(1, 0, 41).tolist()


def gradients(dataset, *, stage_weighting: str = "uniform"):
    """Cache exact per-candidate, per-position gradients for paired resampling."""
    clean, scores, valid, sigmas = dataset
    regions = prepare_regions(scores, scores.seeds, valid, "D")
    device = torch.device("cpu")
    w = torch.full((clean.shape[-1],), .125, requires_grad=True, device=device)
    table = []
    stage_norms = {"high": [], "mid": [], "low": []}
    stage_face = {"high": [], "mid": [], "low": []}
    stage_hand = {"high": [], "mid": [], "low": []}
    face_idx = [idx for idx, rid in enumerate(regions.region_ids) if rid.endswith(":face")]
    hand_idx = [idx for idx, rid in enumerate(regions.region_ids) if rid.endswith(("_hand", ":interaction"))]
    for i, s in enumerate(scores.seeds):
        x0 = clean[i:i+1]
        row = []
        for j in range(1, 40):
            seed = int(sha256_json(["nft_time_v2", s, j])[:15], 16)
            noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(seed))
            t = sigmas[j]
            x = x0 * (1-t) + t * noise
            v = w * x
            mult = (
                stage_slot_multipliers(t, regions.region_ids, stage_weighting, sigmas=sigmas)
                if stage_weighting != "uniform" else None
            )
            terms = spatial_nft_loss(v, v.detach(), v.detach(), x, x0, t,
                                     regions.masks[i:i+1], regions.advantages[i:i+1],
                                     regions.weights[i:i+1], valid[None], slot_multipliers=mult)
            g_tot = torch.autograd.grad(terms["loss"], w, retain_graph=True)[0]
            row.append(g_tot)
            st = noise_stage(t)
            stage_norms[st].append(float(g_tot.norm().item()))
            if face_idx:
                f_loss = terms["slots"][:, face_idx].sum()
                g_f = torch.autograd.grad(f_loss, w, retain_graph=True)[0] if f_loss.requires_grad else torch.zeros_like(w)
                stage_face[st].append(g_f.detach().double())
            if hand_idx:
                h_loss = terms["slots"][:, hand_idx].sum()
                g_h = torch.autograd.grad(h_loss, w, retain_graph=False)[0] if h_loss.requires_grad else torch.zeros_like(w)
                stage_hand[st].append(g_h.detach().double())
        table.append(torch.stack(row))

    regime_summary = {}
    for st in ("high", "mid", "low"):
        entry = {
            "count": len(stage_norms[st]),
            "mean_grad_norm": float(sum(stage_norms[st]) / len(stage_norms[st])) if stage_norms[st] else 0.0,
        }
        if stage_face[st] and stage_hand[st]:
            gf = torch.stack(stage_face[st]).mean(0)
            gh = torch.stack(stage_hand[st]).mean(0)
            fn, hn = float(gf.norm()), float(gh.norm())
            entry["face_grad_norm"] = fn
            entry["hand_grad_norm"] = hn
            entry["face_hand_cosine"] = float(torch.dot(gf, gh) / (fn * hn)) if min(fn, hn) > 1e-12 else None
            entry["face_hand_cancellation"] = (
                float(max(0.0, min(1.0, 1.0 - float((gf + gh).norm()) / (fn + hn))))
                if (fn + hn) > 1e-12 else None
            )
        regime_summary[st] = entry
    return torch.stack(table).double(), regions.diagnostics, regime_summary


def compare(table, *, seed, repeats):
    if repeats < 2 or table.ndim != 3 or table.shape[1] != 39 or not table.isfinite().all():
        raise ValueError("Require finite gradients on 39 positions and at least two replicates")
    oracle = table.mean((0, 1))
    if not oracle.norm() > 0:
        raise ValueError("Zero reference gradient")
    summary = []
    for k in (1, 4, 10, 39):
        for mode in ("uniform_interior", "stratified"):
            idx = []
            for draw in range(repeats * len(table)):
                key = int(sha256_json([seed, draw])[:15], 16)
                indices = (sample_positions(39, k, key, "uniform") if mode == "uniform_interior"
                           else [i-1 for i in sample_positions(40, k, key, "stratified")])
                idx.append(indices)
            selections = torch.tensor(idx).reshape(repeats, len(table), k)
            g = table[torch.arange(len(table))[None, :, None], selections].mean((1, 2))
            rel = (g-oracle).norm(dim=1) / oracle.norm()
            cosine = torch.nn.functional.cosine_similarity(g, oracle[None], eps=1e-16)
            summary.append(dict(mode=mode, times=k, mean_relative_error=float(rel.mean()),
                                mean_cosine=float(cosine.mean()), variance_trace=float(g.var(0).sum()),
                                backward_calls_per_group=k * len(table)))
    return summary


def audit(*, bank=None, sha256=None, index=None, max_banks=0, stage_weighting="uniform",
          seed=20261226, repeats=128):
    if index is not None:
        rows = [json.loads(line) for line in Path(index).read_text(encoding="utf-8").splitlines() if line.strip()]
        eligible = [r for r in rows if r.get("status") == "eligible"]
        if max_banks > 0:
            eligible = eligible[:max_banks]
        per_bank, skipped = [], []
        for idx_i, row in enumerate(eligible):
            try:
                res = audit(bank=row["path"], sha256=row["sha256"], stage_weighting=stage_weighting,
                            seed=seed + idx_i * 97, repeats=repeats)
                per_bank.append({"bank": row["path"], **res})
            except ValueError as exc:
                skipped.append({"bank": row["path"], "reason": str(exc)})
        if not per_bank:
            raise ValueError("No eligible historical banks passed audit")
        agg = []
        keys = [(c["mode"], c["times"]) for c in per_bank[0]["comparisons"]]
        for mode, times in keys:
            matched = [c for b in per_bank for c in b["comparisons"] if c["mode"] == mode and c["times"] == times]
            agg.append({
                "mode": mode,
                "times": times,
                "banks": len(matched),
                "mean_relative_error": float(sum(c["mean_relative_error"] for c in matched) / len(matched)),
                "mean_cosine": float(sum(c["mean_cosine"] for c in matched) / len(matched)),
                "mean_variance_trace": float(sum(c["variance_trace"] for c in matched) / len(matched)),
                "backward_calls_per_group": matched[0]["backward_calls_per_group"],
            })
        return {
            "mode": "cpu_diagonal_probe_batch_historical",
            "index": str(index),
            "stage_weighting": stage_weighting,
            "audited_banks": len(per_bank),
            "skipped_banks": skipped,
            "aggregate_comparisons": agg,
            "banks": per_bank,
        }
    if (bank is None) != (sha256 is None):
        raise ValueError("Provide both --bank and the pinned --sha256")
    dataset = synthetic(seed) if bank is None else read_bank(Path(bank), sha256)
    start = time.perf_counter()
    table, diagnostics, regimes = gradients(dataset, stage_weighting=stage_weighting)
    elapsed = time.perf_counter() - start
    return dict(mode="cpu_diagonal_probe_only", endpoints="synthetic" if bank is None else "historical",
                bank_sha256=sha256, stage_weighting=stage_weighting, seed=seed, repeats=repeats,
                full_table_seconds=elapsed, active_candidates=diagnostics["active_candidates"],
                diagnostics=diagnostics, noise_regimes=regimes,
                comparisons=compare(table, seed=seed, repeats=repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--max-banks", type=int, default=0)
    parser.add_argument("--stage-weighting", default="uniform")
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--repeats", type=int, default=128)
    torch.set_num_threads(1)
    print(json.dumps(audit(**vars(parser.parse_args())), allow_nan=False, indent=2))
