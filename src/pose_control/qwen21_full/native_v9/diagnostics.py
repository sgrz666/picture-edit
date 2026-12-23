"""Native V9 scalar diagnostics: per-ROI RMS ratios, branch cosine similarity, and Hand impact probe."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch

from ..native_v62.observation import DiagnosticsV62

_v9_observer: ContextVar['DiagnosticsV9 | None'] = ContextVar('native_v9_diagnostics', default=None)


def current_v9_diagnostics() -> 'DiagnosticsV9 | None':
    return _v9_observer.get()


def _roi_masks(masks, valid_mask: torch.Tensor | None) -> dict[str, torch.Tensor]:
    if masks is None:
        return {}
    base_valid = torch.ones_like(masks.face, dtype=torch.bool) if valid_mask is None else (valid_mask > 0.05)
    face_roi = base_valid & (masks.face > 0.05)
    hand_roi = base_valid & (masks.hand > 0.05)
    body_only = base_valid & (masks.body_fg > 0.05) & (~face_roi) & (~hand_roi)
    return {
        'global': base_valid,
        'face_roi': face_roi,
        'hand_roi': hand_roi,
        'body_only_roi': body_only,
    }


def _rms_ratio(delta: torch.Tensor, hidden: torch.Tensor | None, mask: torch.Tensor | None, eps: float = 1e-6) -> dict:
    with torch.no_grad():
        d = delta.detach().float()
        if hidden is None:
            if mask is not None:
                d = d[mask]
            return {'tokens': int(d.shape[0]), 'delta_rms': float(d.square().mean().sqrt()) if d.numel() else 0.0,
                    'hidden_rms': None, 'rms_ratio': None}
        h = hidden.detach().float()
        if mask is not None:
            if not bool(mask.any()):
                return {'tokens': 0, 'delta_rms': 0.0, 'hidden_rms': 0.0, 'rms_ratio': 0.0}
            d = d[mask]
            h = h[mask]
        if d.numel() == 0:
            return {'tokens': 0, 'delta_rms': 0.0, 'hidden_rms': 0.0, 'rms_ratio': 0.0}
        d_rms = float(d.square().mean().sqrt().item())
        h_rms = float(h.square().mean().sqrt().item())
        return {
            'tokens': int(d.shape[0]),
            'delta_rms': d_rms,
            'hidden_rms': h_rms,
            'rms_ratio': float(d_rms / (h_rms + eps)),
        }


def _cosine(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None, eps: float = 1e-6) -> float | None:
    with torch.no_grad():
        va = a.detach().float()
        vb = b.detach().float()
        if mask is not None:
            if not bool(mask.any()):
                return None
            va = va[mask]
            vb = vb[mask]
        na = float(va.norm().item())
        nb = float(vb.norm().item())
        if na <= eps or nb <= eps:
            return None
        return float((va * vb).sum().item() / (na * nb + eps))


def _phase_bucket(sigma: float) -> str:
    if sigma >= 0.67:
        return 'early'
    if sigma >= 0.33:
        return 'mid'
    return 'late'


class DiagnosticsV9(DiagnosticsV62):
    """Scalar-only V9 diagnostics without Tensor retention or RNG/trajectory mutation."""

    def __init__(
        self,
        *,
        probe_hand_block_impact: bool = False,
        probe_step_indices: tuple[int, ...] = (0, 9, 18),
        eps: float = 1e-6,
    ):
        super().__init__()
        self.probe_hand_block_impact = bool(probe_hand_block_impact)
        self.probe_step_indices = tuple(int(i) for i in probe_step_indices)
        self.eps = float(eps)
        self.step_count = 0
        self._absolute = None
        self.roi_records: list[dict] = []
        self.cosine_records: list[dict] = []
        self.hand_attention_records: list[dict] = []
        self.hand_impact_records: list[dict] = []
        self.cap_records: list[dict] = []
        self.attenuation_records: list[dict] = []
        self._paused = False

    @contextmanager
    def capture(self):
        token = _v9_observer.set(self)
        try:
            with super().capture():
                yield self
        finally:
            _v9_observer.reset(token)

    @contextmanager
    def pause(self):
        previous = self._paused
        self._paused = True
        try:
            yield
        finally:
            self._paused = previous

    def next_step(self) -> int:
        if self._paused:
            return self.step_count
        idx = self.step_count
        self.step_count += 1
        return idx

    def should_probe_hand_step(self, step_index: int) -> bool:
        return (not self._paused) and self.probe_hand_block_impact and (step_index in self.probe_step_indices)

    def set_reference(self, *, absolute: bool):
        if self._absolute is not None and self._absolute != absolute:
            raise ValueError('Cannot mix absolute and relative residual diagnostics')
        self._absolute = absolute

    def record_attenuation(self, *, step: int, layer: int, sigma: float, target: str, attenuation: torch.Tensor, masks):
        if self._paused:
            return
        with torch.no_grad():
            att = attenuation.detach().float()
            row = {
                'step': int(step),
                'layer': int(layer),
                'sigma': float(sigma),
                'target': target,
                'global_mean': float(att.mean().item()),
                'min': float(att.min().item()),
            }
            if masks is not None:
                for key, m in (('face_roi_mean', masks.face > 0.05), ('hand_roi_mean', masks.hand > 0.05)):
                    row[key] = float(att[m].mean().item()) if bool(m.any()) else None
            self.attenuation_records.append(row)

    def record_cap(self, *, step: int, layer: int, sigma: float, branch: str, info: dict):
        if self._paused or info.get('cap') is None:
            return
        self.cap_records.append({
            'step': int(step),
            'layer': int(layer),
            'sigma': float(sigma),
            'branch': branch,
            **info,
        })

    def record_block_branches(
        self,
        *,
        step: int,
        layer: int,
        sigma: float,
        hidden: torch.Tensor | None,
        branch_deltas: dict[str, torch.Tensor],
        masks,
        valid_mask: torch.Tensor | None,
    ):
        if self._paused:
            return
        self.set_reference(absolute=hidden is None)
        rois = _roi_masks(masks, valid_mask)
        if not rois:
            sample = next(iter(branch_deltas.values()))
            base_valid = torch.ones(sample.shape[:2], device=sample.device, dtype=torch.bool) if valid_mask is None else (valid_mask > 0.05)
            rois = {'global': base_valid}

        # 1. Per-branch, per-ROI RMS Ratio R_b(l, sigma)
        for branch, delta in branch_deltas.items():
            entry = {
                'step': int(step),
                'layer': int(layer),
                'sigma': float(sigma),
                'phase': _phase_bucket(sigma),
                'branch': branch,
                'rois': {roi_name: _rms_ratio(delta, hidden, roi_mask, self.eps) for roi_name, roi_mask in rois.items()},
            }
            self.roi_records.append(entry)

        # 2. Same-space pairwise cosine similarity C_ij(l, sigma, roi)
        names = [k for k in branch_deltas if k != 'total_native']
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                bi, bj = names[i], names[j]
                cos_by_roi = {roi_name: _cosine(branch_deltas[bi], branch_deltas[bj], roi_mask, self.eps)
                              for roi_name, roi_mask in rois.items()}
                if any(v is not None for v in cos_by_roi.values()):
                    self.cosine_records.append({
                        'step': int(step),
                        'layer': int(layer),
                        'sigma': float(sigma),
                        'phase': _phase_bucket(sigma),
                        'pair': f'{bi}__vs__{bj}',
                        'branch_a': bi,
                        'branch_b': bj,
                        'rois': cos_by_roi,
                    })

    def record_hand_attention(
        self,
        *,
        step: int,
        layer: int,
        qwen_layer: int,
        sigma: float,
        effective_delta: torch.Tensor,
        roi_hidden: torch.Tensor | None,
        effective_strength: float,
        external_multiplier: float,
        cap_info: dict | None = None,
    ):
        if self._paused:
            return
        self.set_reference(absolute=roi_hidden is None)
        stats = _rms_ratio(effective_delta, roi_hidden, None, self.eps)
        self.hand_attention_records.append({
            'step': int(step),
            'adapter_layer': int(layer),
            'qwen_layer': int(qwen_layer),
            'sigma': float(sigma),
            'phase': _phase_bucket(sigma),
            'effective_strength': float(effective_strength),
            'external_multiplier': float(external_multiplier),
            'cap_scale': 1.0 if not cap_info else float(cap_info.get('scale', 1.0)),
            **stats,
        })

    def record_hand_block_impact(
        self,
        *,
        step: int,
        qwen_layer: int,
        sigma: float,
        hand_block_delta: torch.Tensor,
        hidden_hand_off: torch.Tensor,
        masks,
        valid_mask: torch.Tensor | None,
        native_deltas: dict[str, torch.Tensor] | None = None,
        body_perturbation: dict | None = None,
    ):
        if self._paused:
            return
        rois = _roi_masks(masks, valid_mask)
        if not rois:
            base_valid = torch.ones(hidden_hand_off.shape[:2], device=hidden_hand_off.device, dtype=torch.bool)
            rois = {'global': base_valid}
        impact_rois = {roi_name: _rms_ratio(hand_block_delta, hidden_hand_off, roi_mask, self.eps)
                       for roi_name, roi_mask in rois.items()}
        cosines = {}
        if native_deltas:
            for bname, bdelta in native_deltas.items():
                if bname == 'total_native':
                    continue
                cosines[bname] = {
                    roi_name: _cosine(hand_block_delta, bdelta, roi_mask, self.eps)
                    for roi_name, roi_mask in rois.items()
                }
        self.hand_impact_records.append({
            'step': int(step),
            'qwen_layer': int(qwen_layer),
            'sigma': float(sigma),
            'phase': _phase_bucket(sigma),
            'rois': impact_rois,
            'same_space_cosine_with_native': cosines,
            'body_perturbation_by_hand': body_perturbation,
        })

    def summary(self) -> dict:
        metric = 'delta_rms' if self._absolute else 'rms_ratio'
        rms_acc: dict[tuple[str, str, str], list[float]] = {}
        for row in self.roi_records:
            b, ph = row['branch'], row['phase']
            for roi_name, stats in row['rois'].items():
                if stats['tokens'] > 0:
                    rms_acc.setdefault((b, ph, roi_name), []).append(stats[metric])
        rms_summary: dict[str, dict] = {}
        for (b, ph, roi_name), vals in sorted(rms_acc.items()):
            rms_summary.setdefault(b, {}).setdefault(ph, {})[roi_name] = {
                'mean': float(sum(vals) / len(vals)),
                'max': float(max(vals)),
                'count': len(vals),
            }

        # Aggregate cosine similarity by (pair, phase, roi)
        cos_acc: dict[tuple[str, str, str], list[float]] = {}
        for row in self.cosine_records:
            pair, ph = row['pair'], row['phase']
            for roi_name, val in row['rois'].items():
                if val is not None and math.isfinite(val):
                    cos_acc.setdefault((pair, ph, roi_name), []).append(val)
        cos_summary: dict[str, dict] = {}
        for (pair, ph, roi_name), vals in sorted(cos_acc.items()):
            neg = sum(1 for v in vals if v < 0.0)
            cos_summary.setdefault(pair, {}).setdefault(ph, {})[roi_name] = {
                'mean': float(sum(vals) / len(vals)),
                'min': float(min(vals)),
                'max': float(max(vals)),
                'negative_fraction': float(neg / len(vals)),
                'count': len(vals),
            }

        # Aggregate hand attention residual by phase
        hand_attn_acc: dict[str, list[float]] = {}
        for row in self.hand_attention_records:
            if row['tokens'] > 0:
                hand_attn_acc.setdefault(row['phase'], []).append(row[metric])
        hand_attn_summary = {
            ph: {f'mean_{metric}': float(sum(v) / len(v)), f'max_{metric}': float(max(v)), 'count': len(v)}
            for ph, v in sorted(hand_attn_acc.items())
        }

        # Aggregate hand block-output impact
        impact_acc: dict[str, list[float]] = {}
        for row in self.hand_impact_records:
            hr = row['rois'].get('hand_roi', {})
            if hr.get('tokens', 0) > 0:
                impact_acc.setdefault(row['phase'], []).append(hr['rms_ratio'])
        hand_impact_summary = {
            ph: {'mean_hand_roi_rms_ratio': float(sum(v) / len(v)), 'max_hand_roi_rms_ratio': float(max(v)), 'count': len(v)}
            for ph, v in sorted(impact_acc.items())
        }

        cap_triggered = sum(1 for r in self.cap_records if r.get('capped'))
        return {
            'steps_recorded': self.step_count,
            'reference_space': 'absolute_rms' if self._absolute else 'qwen_hidden',
            f'{metric}_by_branch_phase_roi': rms_summary,
            'cosine_by_pair_phase_roi': cos_summary,
            'hand_attention_by_phase': hand_attn_summary,
            'hand_block_impact_by_phase': hand_impact_summary,
            'residual_cap_events': {'total_checked': len(self.cap_records), 'triggered': cap_triggered},
        }

    def report(self) -> dict:
        base = super().report()
        return {
            **base,
            'schema': 'native_v91_static_diagnostics_v1' if self._absolute else 'native_v9_diagnostics_v1',
            'summary': self.summary(),
            'roi_records': list(self.roi_records),
            'cosine_records': list(self.cosine_records),
            'hand_attention_records': list(self.hand_attention_records),
            'hand_impact_records': list(self.hand_impact_records),
            'cap_records': list(self.cap_records),
            'attenuation_records': list(self.attenuation_records),
        }
