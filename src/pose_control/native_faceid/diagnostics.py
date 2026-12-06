"""Scalar-only FaceID diagnostics separating Attention space from Block-Output space."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch

_faceid_observer: ContextVar['FaceIDDiagnostics | None'] = ContextVar('native_faceid_diagnostics', default=None)


def current_faceid_diagnostics() -> 'FaceIDDiagnostics | None':
    return _faceid_observer.get()


def _rms_ratio_1d(delta: torch.Tensor, hidden: torch.Tensor, eps: float = 1e-6) -> dict:
    with torch.no_grad():
        if delta.numel() == 0:
            return {'tokens': 0, 'delta_rms': 0.0, 'hidden_rms': 0.0, 'rms_ratio': 0.0}
        d = delta.detach().float()
        h = hidden.detach().float()
        d_rms = float(d.square().mean().sqrt().item())
        h_rms = float(h.square().mean().sqrt().item())
        return {
            'tokens': int(d.shape[0]),
            'delta_rms': d_rms,
            'hidden_rms': h_rms,
            'rms_ratio': float(d_rms / (h_rms + eps)),
        }


class FaceIDDiagnostics:
    """Opt-in scalar FaceID diagnostics with strict separation of Attention vs Block-Output spaces."""

    def __init__(
        self,
        *,
        probe_faceid_block_impact: bool = False,
        probe_step_indices: tuple[int, ...] = (0, 9, 18),
        eps: float = 1e-6,
    ):
        self.probe_faceid_block_impact = bool(probe_faceid_block_impact)
        self.probe_step_indices = tuple(int(i) for i in probe_step_indices)
        self.eps = float(eps)
        self._paused = False
        self.condition_records: list[dict] = []
        self.attention_records: list[dict] = []
        self.block_impact_records: list[dict] = []
        self.routing_violation_records: list[dict] = []

    @contextmanager
    def capture(self):
        token = _faceid_observer.set(self)
        try:
            yield self
        finally:
            _faceid_observer.reset(token)

    @contextmanager
    def pause(self):
        prev = self._paused
        self._paused = True
        try:
            yield
        finally:
            self._paused = prev

    def should_probe_step(self, step_index: int) -> bool:
        return (not self._paused) and self.probe_faceid_block_impact and (step_index in self.probe_step_indices)

    def record_condition(self, memory) -> None:
        if self._paused:
            return
        with torch.no_grad():
            r = memory.routing
            b, p, n = r.person_weights.shape
            rows = []
            for row in range(b):
                persons = []
                for slot in range(p):
                    w = r.person_weights[row, slot]
                    vis = r.visibility[row, slot]
                    own = r.ownership[row, slot]
                    active_tok = int((w > 0).sum().item())
                    persons.append({
                        'person_slot': slot,
                        'person_id': memory.person_ids[row][slot] if memory.person_ids else None,
                        'valid': bool(memory.id_valid[row, slot].item()),
                        'quality': float(memory.quality[row, slot].item()),
                        'visibility_mean_on_roi': float(vis[w > 0].mean().item()) if active_tok else 0.0,
                        'ownership_mean_on_roi': float(own[w > 0].mean().item()) if active_tok else 0.0,
                        'roi_tokens': active_tok,
                        'roi_coverage_ratio': float(active_tok / max(n, 1)),
                    })
                rows.append({'row': row, 'token_hw': list(r.token_hw), 'persons': persons})

                # A/B routing overlap / violation audit
                if p >= 2:
                    wa, wb = r.person_weights[row, 0], r.person_weights[row, 1]
                    overlap_mask = (wa > 0.05) & (wb > 0.05)
                    self.routing_violation_records.append({
                        'row': row,
                        'ab_overlap_tokens_gt_005': int(overlap_mask.sum().item()),
                        'ab_max_product': float((wa * wb).max().item()) if n else 0.0,
                        'reference_tokens_touched': 0,
                        'background_tokens_touched': 0,
                    })
            self.condition_records.append({'batch': rows})

    def record_attention_step(
        self,
        *,
        step: int,
        adapter_layer: int,
        qwen_layer: int,
        sigma: float,
        effective_strength: float,
        pre_attn_target_hidden: torch.Tensor,   # [B, N, 4096]
        attn_meta: dict,
        cap_info: dict | None = None,
    ) -> None:
        if self._paused:
            return
        with torch.no_grad():
            person_rows = []
            for st in attn_meta.get('person_stats', []):
                row_idx = st['row']
                if st['active']:
                    roi = st['roi_indices']
                    h_roi = pre_attn_target_hidden[row_idx].index_select(0, roi)
                    rms_info = _rms_ratio_1d(st['delta_roi'], h_roi, self.eps)
                else:
                    rms_info = {'tokens': 0, 'delta_rms': 0.0, 'hidden_rms': 0.0, 'rms_ratio': 0.0}
                person_rows.append({
                    'row': row_idx,
                    'person': st['person'],
                    'active': st['active'],
                    'valid': st['valid'],
                    'quality': st['quality'],
                    'roi_tokens': st['roi_tokens'],
                    'sem_gate_mean': st['sem_gate_mean'],
                    'sem_gate_min': st.get('sem_gate_min', 0.0),
                    'sem_gate_max': st.get('sem_gate_max', 0.0),
                    'eff_gate_mean': st['eff_gate_mean'],
                    'eff_gate_max': st.get('eff_gate_max', 0.0),
                    'cap_mode': st.get('cap_mode', 'none'),
                    'cap_reference_space': st.get('cap_reference_space'),
                    'cap_threshold': st.get('cap_threshold'),
                    'pre_cap_rms': st.get('pre_cap_rms', rms_info['delta_rms']),
                    'post_cap_rms': st.get('post_cap_rms', rms_info['delta_rms']),
                    'pre_cap_ratio': st.get('pre_cap_ratio', rms_info['rms_ratio']),
                    'post_cap_ratio': st.get('post_cap_ratio', rms_info['rms_ratio']),
                    'cap_scale': st.get('cap_scale', 1.0),
                    'cap_triggered': bool(st.get('cap_triggered', False)),
                    **rms_info,
                })
            self.attention_records.append({
                'space': 'qwen_attention_output',
                'reference_space': 'qwen_pre_attention_hidden',
                'step': int(step),
                'adapter_layer': int(adapter_layer),
                'qwen_layer': int(qwen_layer),
                'sigma': float(sigma),
                'effective_strength': float(effective_strength),
                'cap_mode': 'none' if not cap_info else str(cap_info.get('mode', 'joint_roi_rms')),
                'cap_scale': 1.0 if not cap_info else float(cap_info.get('scale', 1.0)),
                'persons': person_rows,
            })

    def record_block_impact(
        self,
        *,
        step: int,
        qwen_layer: int,
        sigma: float,
        block_delta: torch.Tensor,       # [B, N, 4096] = H_block(faceid=ON) - H_block(faceid=OFF)
        hidden_off: torch.Tensor,        # [B, N, 4096]
        routing,
    ) -> None:
        if self._paused:
            return
        with torch.no_grad():
            b, p, n = routing.person_weights.shape
            per_person = []
            for slot in range(p):
                mask = routing.person_weights[0, slot] > 0.05
                if bool(mask.any()):
                    per_person.append({
                        'person': slot,
                        **_rms_ratio_1d(block_delta[0][mask], hidden_off[0][mask], self.eps),
                    })
                else:
                    per_person.append({'person': slot, 'tokens': 0, 'delta_rms': 0.0, 'hidden_rms': 0.0, 'rms_ratio': 0.0})
            self.block_impact_records.append({
                'space': 'qwen_block_output',
                'step': int(step),
                'qwen_layer': int(qwen_layer),
                'sigma': float(sigma),
                'global': _rms_ratio_1d(block_delta[0], hidden_off[0], self.eps),
                'per_person_roi': per_person,
            })

    def report(self) -> dict:
        attn_ratios = [
            p['rms_ratio']
            for rec in self.attention_records
            for p in rec['persons']
            if p['active'] and p['tokens'] > 0
        ]
        sem_gates = [
            p['sem_gate_mean']
            for rec in self.attention_records
            for p in rec['persons']
            if p['active']
        ]
        block_ratios = [
            p['rms_ratio']
            for rec in self.block_impact_records
            for p in rec['per_person_roi']
            if p['tokens'] > 0
        ]
        active_persons = [
            p for rec in self.attention_records for p in rec['persons'] if p['active']
        ]
        cap_triggers = [1.0 if p.get('cap_triggered', False) else 0.0 for p in active_persons]
        return {
            'schema': 'native_faceid_diagnostics_v1',
            'tensor_retention': False,
            'spaces_separated': True,
            'summary': {
                'attention_space_records': len(self.attention_records),
                'attention_space_mean_rms_ratio': float(sum(attn_ratios) / len(attn_ratios)) if attn_ratios else 0.0,
                'attention_space_max_rms_ratio': float(max(attn_ratios)) if attn_ratios else 0.0,
                'semantic_gate_mean': float(sum(sem_gates) / len(sem_gates)) if sem_gates else 0.0,
                'per_person_cap_trigger_rate': float(sum(cap_triggers) / len(cap_triggers)) if cap_triggers else 0.0,
                'block_output_probe_records': len(self.block_impact_records),
                'block_output_mean_roi_rms_ratio': float(sum(block_ratios) / len(block_ratios)) if block_ratios else 0.0,
                'routing_violation_audits': len(self.routing_violation_records),
            },
            'condition_records': list(self.condition_records),
            'attention_records': list(self.attention_records),
            'block_impact_records': list(self.block_impact_records),
            'routing_violation_records': list(self.routing_violation_records),
        }
