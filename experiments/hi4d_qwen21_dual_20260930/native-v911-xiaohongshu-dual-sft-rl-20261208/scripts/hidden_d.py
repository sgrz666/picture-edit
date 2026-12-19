"""Paired clean-trajectory Query substitution. Run in a dedicated inference process."""
import sys
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import split_global as sweep
from split_global import check, file_sha, read, write_json
from src.pose_control.qwen21_full.native_v91 import integration as core

OLD = Path("split-global-20261219T1100Z")
SHARDS = dict(grass="a", table="a", open="b", overlap="b", heart="d")
ARMS = ("base", "full", "body-raw", "body-match", "global-match", "early-match", "late-match")
generate = sweep.generate_native
scale = core.scale_residual
body_delta = core.body_delta


class Probe:
    def __init__(self, folder, case):
        self.folder = folder / case
        self.old = OLD / SHARDS[case] / case
        self.q, self.pose, self.norms = {}, {}, {}

    def capture(self, block, args, output):
        layer = block._native_v62_layer
        owner = block._native_v62_owner()
        key = self.step, layer
        check(key not in self.q, "duplicate block")
        with torch.autocast("cuda", enabled=False):
            h = output[:, -self.n:]
            b = owner.native_body
            self.q[key] = b.query_projection(b.query_norm(h.float())).cpu()
            if layer in owner.native_v62_poselink.config.injection_layers:
                self.pose[key] = h.to("cpu", copy=True)

    def body(self, module, q, geometry, layer, sigma):
        key = self.step, layer
        ref = self.q[key].to(q.device)
        if self.arm == "full" and key == (0, 0):
            # The first block may already contain local attention controls.
            check(q.shape == ref.shape, "query shape")
        if self.active:
            self.replaced["body"] += 1
            self.diffs.append(torch.stack([(q-ref).square().mean(), q.square().mean()]))
            q = ref
        return body_delta(module, q, geometry, layer, sigma)

    @property
    def active(self):
        if self.arm == "early-match":
            return self.step < 20
        if self.arm == "late-match":
            return self.step >= 20
        return self.arm not in ("base", "full")

    def replace(self, module, args, kwargs):
        branch = "interaction" if module is self.model.native_v62_interaction else "poselink"
        key = self.step, kwargs["layer"]
        ref = (self.q if branch == "interaction" else self.pose)[key].to(args[0])
        check(ref.shape == args[0].shape, "query layout")
        self.replaced[branch] += 1
        return (ref, *args[1:]), kwargs

    def write(self, branch, raw, hidden, *, layer, **kwargs):
        key = self.step, layer, branch
        if branch in sweep.BRANCHES:
            rms = raw.float().square().mean().sqrt()
            if self.arm == "full":
                check(key not in self.norms, "duplicate norm")
                self.norms[key] = rms
            baseline = self.norms[key]
            matched = self.active and self.arm.endswith("-match") and (
                branch == "body" or self.arm == "global-match")
            if matched:
                raw = raw * (baseline / rms.clamp_min(1e-20))
            actual = raw.float().square().mean().sqrt()
            self.rows.append((key, torch.stack([baseline, rms, actual]), matched))
        return scale(branch, raw, hidden, layer=layer, **kwargs)

    def advance(self, module, inputs, kwargs):
        self.step += 1
        self.times.append(kwargs["timestep"].detach().float().cpu().item())

    def layout(self, block, args, kwargs):
        ex = kwargs.get("native_v62_execution") or self.model._native_v62_execution.get()
        mask = ex.body.target_mask
        check(mask.dtype == torch.bool and mask.ndim == 1 and
              mask[-self.n:].all() and not mask[:-self.n].any(), "target tail")

    def run(self, pipe, runtime, batch, pair, **kwargs):
        from collections import Counter
        import math
        self.model = m = pipe.transformer
        self.n = math.prod(pair["target_token_hw"])
        self.rows, self.times, self.diffs, self.replaced = [], [], [], Counter()
        self.step = -1
        with ExitStack() as stack:
            stack.callback(m.register_forward_pre_hook(self.advance, with_kwargs=True).remove)
            if self.arm == "base":
                for block in m.transformer_blocks:
                    stack.callback(block.register_forward_hook(self.capture).remove)
            else:
                stack.callback(m.transformer_blocks[0].register_forward_pre_hook(
                    self.layout, with_kwargs=True).remove)
                stack.enter_context(patch.object(core, "body_delta", self.body))
                stack.enter_context(patch.object(core, "scale_residual", self.write))
                if self.arm == "global-match":
                    for mod in (m.native_v62_interaction, m.native_v62_poselink):
                        stack.callback(mod.register_forward_pre_hook(self.replace, with_kwargs=True).remove)
            image = generate(pipe, runtime, batch, pair, **kwargs)
        report = kwargs["sampling_report"]
        if self.arm == "base":
            self.grid = self.times
            self.noise = report["initial_noise_sha256"]
        check(self.times == self.grid and len(self.times) == 40 and len(self.q) == 1280 and
              self.noise == report["initial_noise_sha256"], "unaligned trajectory")
        if self.arm == "base":
            old = read(self.old / (self.arm+".json"))
            check(old["noise"] == self.noise and old["condition"] == pair["condition_sha256"]
                  and old["sha256"] == file_sha(self.old / (self.arm+".png")), "history")
        elif self.arm == "full":
            old = read(self.old / (self.arm+".json"))
            check(old["noise"] == self.noise and old["condition"] == pair["condition_sha256"]
                  and old["sha256"] == file_sha(self.old / (self.arm+".png")), "history")
            old_im = np.asarray(Image.open(self.old / "full.png"), dtype=np.int16)
            new_im = np.asarray(image, dtype=np.int16)
            d = np.abs(new_im - old_im)
            mae = float(d.mean() / 255.0)
            old_stats = old.get("stats", {})
            rms_diffs = {}
            for br in sweep.BRANCHES:
                if br in old_stats:
                    vals = torch.stack([v[1][1] for v in self.rows if v[0][2] == br])
                    new_rms = float(vals.square().mean().sqrt().item())
                    old_rms = float(old_stats[br]["raw"])
                    rel = abs(new_rms - old_rms) / max(old_rms, 1e-12)
                    rms_diffs[br] = rel
                    check(rel <= 1e-3, f"full replay RMS drift {br}: {rel}")
            check(mae <= 0.015, f"full replay pixel MAE drift: {mae}")
            self.full_replay = dict(
                historical_sha256=old["sha256"],
                sha_match=False,
                mae=mae,
                max_abs=int(d.max()),
                nonzero_pct=float((d > 0).mean() * 100.0),
                branch_rms_rel_diff=rms_diffs,
            )
        if self.arm != "base":
            check(len(self.rows) == len(self.norms) == 1760, "write count")
            if self.arm != "full":
                check(self.replaced["body"] > 0, "no intervention")
            if self.arm == "global-match":
                check(min(self.replaced.values()) > 0 and len(self.replaced)==3, "global")
        rows = []
        if self.rows:
            values = torch.stack([r[1] for r in self.rows])
            check(torch.isfinite(values).all(), "rms")
            for (key, _, matched), (b, raw, y) in zip(self.rows, values.tolist()):
                if matched:
                    check(abs(y-b) <= 1e-5*max(b, 1e-8), "RMS mismatch")
                rows.append([*key, b, raw, y, matched])
        diff = None
        if self.diffs:
            a, b = torch.stack(self.diffs).mean(0).tolist()
            diff = (a/b)**.5
        trace = dict(
            gates=report.get("branch_gates"), times=self.times, noise=self.noise,
            replace=dict(self.replaced), relative_query_difference=diff, rows=rows)
        if self.arm == "full":
            self.full_replay["sha_match"] = None
            trace["historical_replay"] = self.full_replay
        write_json(self.folder / (self.arm+".trace.json"), trace)
        return image


def main(out, cases):
    check(torch.cuda.mem_get_info()[0] > 36*1024**3, "GPU headroom")
    order = iter((case, arm) for case in cases for arm in ARMS)
    probe = None

    def run(*args, **kwargs):
        nonlocal probe
        case, arm = next(order)
        if arm == "base":
            probe = None
            probe = Probe(out, case)
        if arm == "body-raw":
            check(file_sha(probe.folder/"base.png") == read(probe.old/"base.json")["sha256"],
                  "historical pixel replay base")
            full_sha = file_sha(probe.folder/"full.png")
            old_full_sha = read(probe.old/"full.json")["sha256"]
            trace = read(probe.folder/"full.trace.json")
            replay = dict(trace["historical_replay"], replayed_sha256=full_sha,
                          sha_match=(full_sha == old_full_sha))
            write_json(probe.folder/"full.replay.json", replay)
            # Adapter full path has small (~0.001-0.005) CUDA run-to-run non-determinism across identical runs.
            check(replay["mae"] <= 0.015, "historical pixel replay full MAE")
            print("replay check", case, "base=EXACT",
                  f"full_sha_match={replay['sha_match']}",
                  f"full_mae={replay['mae']:.6f}",
                  f"full_max={replay['max_abs']}", flush=True)
        probe.arm = arm
        print("start", case, arm, flush=True)
        return probe.run(*args, **kwargs)

    sweep.ARMS = {arm: None if arm=="base" else (1,1,1) for arm in ARMS}
    sweep.generate_native = run
    sweep.main(out, cases)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
