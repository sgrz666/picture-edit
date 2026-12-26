"""Store only the two detached LoRA snapshots, sharing the frozen transformer."""
from __future__ import annotations

from copy import deepcopy
import math

import torch

from src.pose_control.qwen21_full.native_rl.runner import FrozenReference


class PolicyState:
    def __init__(self, parameters, *, names=None):
        self.parameters = tuple(parameters)
        if not self.parameters or not all(p.requires_grad for p in self.parameters):
            raise ValueError("Expected active LoRA parameters")
        if names is not None:
            names = tuple(names)
            if len(names) != len(self.parameters) or len(set(names)) != len(names):
                raise ValueError("PolicyState parameter names must match parameters uniquely")
        self.names = names
        self.reference = FrozenReference(self.parameters, storage_device="cpu")
        self.old = FrozenReference(self.parameters, storage_device="cpu")
        self.updates = 0

    def state_dict(self):
        payload = {"old": [w.clone() for w in self.old.weights], "updates": self.updates}
        if self.names is not None:
            payload["names"] = list(self.names)
        return payload

    def load_state_dict(self, state):
        if type(state["updates"]) is not int or state["updates"] < 0:
            raise ValueError("Invalid Old policy step")
        saved_names = state.get("names")
        if self.names is not None and saved_names is not None and tuple(saved_names) != self.names:
            raise ValueError("Old policy parameter names or order differ")
        for p, w in zip(self.parameters, state["old"], strict=True):
            if w.shape != p.shape or w.dtype != p.dtype or not w.isfinite().all():
                raise ValueError("Invalid Old policy tensor")
        self.old.weights = tuple(w.detach().cpu().clone() for w in state["old"])
        self.old.versions = tuple(w._version for w in self.old.weights)
        self.updates = state["updates"]

    @torch.no_grad()
    def propose(self, optimizer, audit, *, decay):
        """Advance the accepted step counter even when the Old refresh is deferred (None)."""
        if decay is not None and (not math.isfinite(decay) or not 0 <= decay < 1):
            raise ValueError("Invalid old-policy decay")
        params = self.parameters
        if [id(p) for row in optimizer.param_groups for p in row["params"]] != [id(p) for p in params]:
            raise ValueError("Unexpected optimizer parameter order")
        if any(w._version != v for ref in (self.reference,self.old)
               for w,v in zip(ref.weights,ref.versions,strict=True)):
            raise ValueError("Frozen snapshot changed")
        if any(p.grad is not None and not p.grad.isfinite().all() for p in params):
            raise FloatingPointError("Nonfinite LoRA gradients")
        saved = [p.detach().cpu().clone() for p in params]
        opt = deepcopy(optimizer.state_dict())
        accepted = False
        try:
            optimizer.step()
            if not all(w.isfinite().all() for w in params) or not all(
                v.isfinite().all() for d in optimizer.state.values() for v in d.values() if torch.is_tensor(v)
            ):
                raise FloatingPointError("Nonfinite proposed policy")
            report = audit()
            if report["accepted"] is not True:
                return report
            delta = math.fsum(float((p.detach().cpu().float()-s.float()).square().sum())
                              for s,p in zip(saved,params,strict=True))
            if not 0 < delta < math.inf:
                raise RuntimeError("No finite LoRA update")
            if decay is not None:
                new_old = tuple(w.float().lerp(p.detach().cpu().float(),1-decay).to(w.dtype)
                                for w,p in zip(self.old.weights,params,strict=True))
                self.old.weights = new_old
                self.old.versions = tuple(w._version for w in new_old)
            self.updates += 1
            accepted = True
            return dict(report,delta_l2=math.sqrt(delta),old_decay=decay)
        finally:
            if not accepted:
                for p,s in zip(params,saved,strict=True):
                    p.copy_(s)
                optimizer.load_state_dict(opt)
            optimizer.zero_grad(set_to_none=True)
