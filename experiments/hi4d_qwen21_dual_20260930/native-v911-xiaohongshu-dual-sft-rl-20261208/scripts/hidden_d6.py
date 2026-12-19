"""Phase 2 (D6): Same-latent zero-injection clean Query substitution.

Distinguishes intra-step (inter-layer) Hidden feedback from cross-step latent
accumulation. At every denoising step i on the controlled latent z_i, runs an
extra pure zero-injection Qwen forward pass (all four adapter bindings reset
to None) to capture clean target Query/Hidden for step i, then replaces the
controlled branch Query/Hidden on that very same step i while matching B's
per-step per-layer residual RMS.

Replays base (A) and full (B) to verify historical PNG SHA256, capture B's
baseline RMS table, and assert step-0 clean Query matches A (same z_0).
"""
import math
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import split_global as sweep
from split_global import check, file_sha, read, write_json
from src.pose_control.qwen21_full.native_v62 import generation as gen_mod
from src.pose_control.qwen21_full.native_v91 import integration as core
from src.pose_control.qwen21_full.qwen_runtime import transformer_inputs

OLD = Path("split-global-20261219T1100Z")
SHARDS = dict(grass="a", table="a", open="b", overlap="b", heart="d")
ARMS = ("base", "full", "same-latent-match", "same-latent-global-match")

generate = sweep.generate_native
orig_native_velocity = gen_mod.native_velocity
scale = core.scale_residual
body_delta = core.body_delta

BINDING_ATTRS = (
    "_native_v9_binding",
    "_faceid_binding",
    "_contact_hand_binding",
    "_native_v62_binding",
)
EXEC_ATTRS = (
    "_native_v9_execution",
    "_faceid_execution",
    "_contact_hand_execution",
    "_native_v62_execution",
)


def _rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float().cpu(), b.detach().float().cpu()
    denom = bf.square().mean().sqrt().clamp_min(1e-20)
    return float(((af - bf).square().mean().sqrt() / denom).item())


class SameLatentProbe:
    def __init__(self, folder: Path, case: str):
        self.folder = folder / case
        self.old = OLD / SHARDS[case] / case
        self.base_q0 = {}
        self.base_h0 = {}
        self.norms = {}
        self.clean_q = {}
        self.clean_pose = {}
        self.in_clean_probe = False
        self.clean_step = -1
        self.grid = None
        self.noise = None

    @property
    def is_same_latent(self) -> bool:
        return self.arm.startswith("same-latent-")

    def capture_base_step0(self, block, args, output):
        if self.step != 0:
            return
        layer = block._native_v62_layer
        owner = block._native_v62_owner()
        check(layer not in self.base_q0, "duplicate base step-0 block")
        with torch.autocast("cuda", enabled=False):
            h = output[:, -self.n:]
            b = owner.native_body
            self.base_q0[layer] = b.query_projection(b.query_norm(h.float())).detach().cpu()
            if layer in owner.native_v62_poselink.config.injection_layers:
                self.base_h0[layer] = h.detach().to("cpu", copy=True)

    def capture_clean(self, block, args, output):
        layer = block._native_v62_layer
        owner = block._native_v62_owner()
        check(layer not in self.clean_q, "duplicate clean block")
        with torch.autocast("cuda", enabled=False):
            h = output[:, -self.n:]
            b = owner.native_body
            # Per-step cache is only 32 layers (~113 MB body query + ~63 MB poselink hidden).
            self.clean_q[layer] = b.query_projection(b.query_norm(h.float())).detach().clone()
            if layer in owner.native_v62_poselink.config.injection_layers:
                self.clean_pose[layer] = h.detach().clone()

    def capture_same_latent(self, model, dev_pair, latent, t, dtype, device):
        target_step = self.step + 1
        for attr in EXEC_ATTRS:
            check(getattr(model, attr).get() is None, f"{attr} unexpectedly active before clean probe")
        self.clean_q.clear()
        self.clean_pose.clear()
        self.clean_step = target_step
        self.in_clean_probe = True
        tokens = []
        handles = []
        try:
            for attr in BINDING_ATTRS:
                tokens.append((attr, getattr(model, attr).set(None)))
            for block in model.transformer_blocks:
                handles.append(block.register_forward_hook(self.capture_clean))
            sigma = torch.as_tensor(t, device=device).expand(1).to(dtype) / 1000
            values = transformer_inputs(dev_pair, latent, sigma)
            values["native_enabled"] = False
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                model(**values)
        finally:
            for handle in handles:
                handle.remove()
            self.in_clean_probe = False
            for attr, token in reversed(tokens):
                getattr(model, attr).reset(token)
        for attr in EXEC_ATTRS:
            check(getattr(model, attr).get() is None, f"{attr} leaked after clean probe")
        check(len(self.clean_q) == len(model.transformer_blocks), "clean block count")
        check(len(self.clean_pose) == len(model.native_v62_poselink.config.injection_layers), "clean pose count")
        self.clean_steps += 1
        if target_step == 0:
            q_errs = [_rel_diff(self.clean_q[l], self.base_q0[l]) for l in sorted(self.base_q0)]
            h_errs = [_rel_diff(self.clean_pose[l], self.base_h0[l]) for l in sorted(self.base_h0)]
            self.step0_q_max = max(q_errs)
            self.step0_h_max = max(h_errs)
            check(self.step0_q_max < 1e-4, f"step-0 clean query drift {self.step0_q_max}")
            check(self.step0_h_max < 1e-4, f"step-0 clean hidden drift {self.step0_h_max}")

    def body(self, module, q, geometry, layer, sigma):
        if self.is_same_latent:
            check(self.clean_step == self.step, "clean step misalignment")
            ref = self.clean_q[layer].to(q.device)
            check(q.shape == ref.shape, "query shape")
            self.replaced["body"] += 1
            sq_err = (q.float() - ref.float()).square().mean()
            sq_ref = q.float().square().mean()
            self.diffs.append(torch.stack([sq_err, sq_ref]))
            self.step_diffs[self.step].append(torch.stack([sq_err, sq_ref]))
            q = ref
        return body_delta(module, q, geometry, layer, sigma)

    def replace(self, module, args, kwargs):
        branch = "interaction" if module is self.model.native_v62_interaction else "poselink"
        check(self.clean_step == self.step, "clean step misalignment")
        layer = kwargs["layer"]
        ref = (self.clean_q if branch == "interaction" else self.clean_pose)[layer].to(args[0])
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
            matched = self.is_same_latent and (
                branch == "body" or self.arm == "same-latent-global-match"
            )
            if matched:
                raw = raw * (baseline / rms.clamp_min(1e-20))
            actual = raw.float().square().mean().sqrt()
            self.rows.append((key, torch.stack([baseline, rms, actual]), matched))
        return scale(branch, raw, hidden, layer=layer, **kwargs)

    def advance(self, module, inputs, kwargs):
        if self.in_clean_probe:
            return
        self.step += 1
        self.times.append(kwargs["timestep"].detach().float().cpu().item())

    def layout(self, block, args, kwargs):
        if self.in_clean_probe:
            return
        ex = kwargs.get("native_v62_execution") or self.model._native_v62_execution.get()
        mask = ex.body.target_mask
        check(mask.dtype == torch.bool and mask.ndim == 1 and
              mask[-self.n:].all() and not mask[:-self.n].any(), "target tail")

    @contextmanager
    def wrapped_native_velocity(self, pipe, runtime, batch, pair, **nv_kwargs):
        device = next(pipe.transformer.parameters()).device
        dtype = pair["prompt_embeds"].dtype
        dev_pair = {k: v.to(device) if torch.is_tensor(v) else v for k, v in pair.items() if k != "target_latent"}
        with orig_native_velocity(pipe, runtime, batch, pair, **nv_kwargs) as orig_predict:
            if not self.is_same_latent:
                yield orig_predict
            else:
                def predict(latent, t):
                    self.capture_same_latent(pipe.transformer, dev_pair, latent, t, dtype, device)
                    return orig_predict(latent, t)
                yield predict

    def run(self, pipe, runtime, batch, pair, **kwargs):
        self.model = m = pipe.transformer
        self.n = math.prod(pair["target_token_hw"])
        self.rows, self.times, self.diffs, self.replaced = [], [], [], Counter()
        self.step_diffs = [[] for _ in range(40)]
        self.clean_steps = 0
        self.step0_q_max = None
        self.step0_h_max = None
        self.step = -1
        with ExitStack() as stack:
            stack.callback(m.register_forward_pre_hook(self.advance, with_kwargs=True).remove)
            if self.arm == "base":
                for block in m.transformer_blocks:
                    stack.callback(block.register_forward_hook(self.capture_base_step0).remove)
            else:
                stack.callback(m.transformer_blocks[0].register_forward_pre_hook(
                    self.layout, with_kwargs=True).remove)
                stack.enter_context(patch.object(core, "body_delta", self.body))
                stack.enter_context(patch.object(core, "scale_residual", self.write))
                stack.enter_context(patch.object(gen_mod, "native_velocity", self.wrapped_native_velocity))
                if self.arm == "same-latent-global-match":
                    for mod in (m.native_v62_interaction, m.native_v62_poselink):
                        stack.callback(mod.register_forward_pre_hook(self.replace, with_kwargs=True).remove)
            image = generate(pipe, runtime, batch, pair, **kwargs)
        self.clean_q.clear()
        self.clean_pose.clear()
        report = kwargs["sampling_report"]
        if self.arm == "base":
            self.grid = self.times
            self.noise = report["initial_noise_sha256"]
            check(len(self.base_q0) == len(m.transformer_blocks), "base step-0 capture")
        check(self.times == self.grid and len(self.times) == 40 and
              self.noise == report["initial_noise_sha256"], "unaligned trajectory")
        if self.arm == "base":
            old = read(self.old / (self.arm + ".json"))
            check(old["noise"] == self.noise and old["condition"] == pair["condition_sha256"]
                  and old["sha256"] == file_sha(self.old / (self.arm + ".png")), "history")
        elif self.arm == "full":
            old = read(self.old / (self.arm + ".json"))
            check(old["noise"] == self.noise and old["condition"] == pair["condition_sha256"]
                  and old["sha256"] == file_sha(self.old / (self.arm + ".png")), "history")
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
            check(mae <= 0.03, f"full replay pixel MAE drift: {mae}")
            self.full_replay = dict(
                historical_sha256=old["sha256"],
                sha_match=None,
                mae=mae,
                max_abs=int(d.max()),
                nonzero_pct=float((d > 0).mean() * 100.0),
                branch_rms_rel_diff=rms_diffs,
            )
        if self.arm != "base":
            check(len(self.rows) == len(self.norms) == 1760, "write count")
        if self.is_same_latent:
            check(self.clean_steps == 40, "clean step count")
            check(self.replaced["body"] == 1280, "body replace count")
            if self.arm == "same-latent-global-match":
                check(dict(self.replaced) == dict(body=1280, interaction=240, poselink=240), "global replace count")
        rows = []
        if self.rows:
            values = torch.stack([r[1] for r in self.rows])
            check(torch.isfinite(values).all(), "rms")
            for (key, _, matched), (b, raw, y) in zip(self.rows, values.tolist()):
                if matched:
                    check(abs(y - b) <= 1e-5 * max(b, 1e-8), "RMS mismatch")
                rows.append([*key, b, raw, y, matched])
        diff = None
        step_query_diffs = None
        if self.diffs:
            a, b = torch.stack(self.diffs).mean(0).tolist()
            diff = (a / max(b, 1e-20)) ** 0.5
            step_query_diffs = [
                (torch.stack(sd).mean(0)[0].item() / max(torch.stack(sd).mean(0)[1].item(), 1e-20)) ** 0.5
                for sd in self.step_diffs
            ]
        trace = dict(
            gates=report.get("branch_gates"),
            times=self.times,
            noise=self.noise,
            replace=dict(self.replaced),
            clean_steps=self.clean_steps,
            step0_q_max=self.step0_q_max,
            step0_h_max=self.step0_h_max,
            relative_query_difference=diff,
            step_query_diffs=step_query_diffs,
            rows=rows,
        )
        if self.arm == "full":
            trace["historical_replay"] = self.full_replay
        write_json(self.folder / (self.arm + ".trace.json"), trace)
        return image


def main(out: Path, cases: list[str], arms=ARMS):
    check(torch.cuda.mem_get_info()[0] > 36 * 1024 ** 3, "GPU headroom")
    order = iter((case, arm) for case in cases for arm in arms)
    probe = None

    def run(*args, **kwargs):
        nonlocal probe
        case, arm = next(order)
        if arm == "base":
            probe = None
            probe = SameLatentProbe(out, case)
        if arm == arms[2]:
            check(file_sha(probe.folder / "base.png") == read(probe.old / "base.json")["sha256"],
                  "historical pixel replay base")
            full_sha = file_sha(probe.folder / "full.png")
            old_full_sha = read(probe.old / "full.json")["sha256"]
            trace = read(probe.folder / "full.trace.json")
            replay = dict(trace["historical_replay"], replayed_sha256=full_sha,
                          sha_match=(full_sha == old_full_sha))
            write_json(probe.folder / "full.replay.json", replay)
            check(replay["mae"] <= 0.03, "historical pixel replay full MAE")
            print("replay check", case, "base=EXACT",
                  f"full_sha_match={replay['sha_match']}",
                  f"full_mae={replay['mae']:.6f}",
                  f"full_max={replay['max_abs']}", flush=True)
        probe.arm = arm
        print("start", case, arm, flush=True)
        return probe.run(*args, **kwargs)

    sweep.ARMS = {arm: None if arm == "base" else (1, 1, 1) for arm in arms}
    sweep.generate_native = run
    sweep.main(out, cases)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
