"""Structural parameter catalog for Native Full V9.1 / V9.1.1 runtimes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ...native_v62.training.config import digest


@dataclass(frozen=True)
class ParameterRowV91:
    name: str
    runtime_group: str
    rl_branch: str
    role: str
    rl_head: bool
    lineage: str
    shape: tuple[int, ...]
    dtype: str
    elements: int
    optimizer_group: str


def classify_v91_parameter(name: str, runtime_group: str) -> tuple[str, str, bool]:
    """Classify every V9.1/V9.1.1 parameter structurally without fuzzy unfreezing.

    Returns (rl_branch, role, is_rl_trainable).
    """
    if runtime_group == 'inactive':
        return 'inactive', 'inactive', False

    # Body branch
    if name.startswith('base.body.output_heads.'):
        return 'body', 'head', True
    if runtime_group == 'native_body' or name.startswith('base.body.'):
        return 'body', 'encoder', False

    # PoseLink branch
    if name.startswith('poselink.output_heads.'):
        return 'poselink', 'head', True
    if runtime_group == 'poselink_controller' or name.startswith('poselink.'):
        return 'poselink', 'controller', False

    # Interaction branch
    if name.startswith('interaction_head.output_heads.'):
        return 'interaction', 'head', True
    if runtime_group == 'interaction_controller' or name.startswith('interaction_head.'):
        return 'interaction', 'controller', False

    # Contact Hand V3 branch
    if name.startswith('contact_hand_adapter.output.'):
        return 'hand', 'head', True
    if name.startswith(('contact_hand_adapter.gate.', 'contact_hand_adapter.typed_gate.')):
        return 'hand_gate', 'gate', True
    if name.startswith('contact_hand_adapter.') or runtime_group == 'contact_hand':
        return 'hand', 'encoder', False

    # Native FaceID Adapter branch
    if name.startswith('faceid_adapter.attention.output_heads.'):
        return 'faceid', 'head', True
    if name.startswith('faceid_adapter.attention.semantic_gate.'):
        return 'semantic_gate', 'gate', True
    if name.startswith('faceid_adapter.attention.'):
        return 'faceid_kv', 'controller', False
    if name.startswith('faceid_adapter.resampler.') or runtime_group == 'face_id_core':
        return 'faceid_resampler', 'encoder', False

    # Remaining frozen base / geometry / strength / depth modules
    if runtime_group.startswith('strength_'):
        return 'strength', 'strength', False
    return runtime_group, 'encoder', False


class ParameterCatalogV91:
    """Exact structural catalog covering every parameter of NativeFullRuntimeV91."""

    def __init__(self, runtime):
        params = dict(runtime.named_parameters())
        groups = runtime.named_parameter_groups()
        report = getattr(runtime, 'inheritance_report', None) or {}
        fresh = set(report.get('new_keys', ())) | set(report.get('new_faceid_keys', ())) | set(report.get('new_initialized', ()))
        inherited = set(report.get('inherited', ())) | set(report.get('adapted', ()))

        seen: dict[str, str] = {}
        object_names: dict[int, str] = {}
        rows: list[ParameterRowV91] = []

        for runtime_group, items in groups.items():
            for name, p in items:
                if name in seen or id(p) in object_names:
                    raise ValueError(f'Duplicate/shared parameter registered twice: {name}')
                if params.get(name) is not p:
                    raise ValueError(f'Catalog path does not identify runtime parameter: {name}')
                seen[name] = runtime_group
                object_names[id(p)] = name
                rl_branch, role, rl_head = classify_v91_parameter(name, runtime_group)
                lineage = 'new' if name in fresh else 'inherited' if name in inherited else 'runtime'
                rows.append(
                    ParameterRowV91(
                        name=name,
                        runtime_group=runtime_group,
                        rl_branch=rl_branch,
                        role=role,
                        rl_head=rl_head,
                        lineage=lineage,
                        shape=tuple(p.shape),
                        dtype=str(p.dtype),
                        elements=p.numel(),
                        optimizer_group=f'{rl_branch}|{role}',
                    )
                )

        if set(seen) != set(params):
            missing = sorted(set(params) - set(seen))
            raise ValueError(f'Catalog omits Native V9.1 parameters: {missing[:5]}')

        self.rows = tuple(sorted(rows, key=lambda r: r.name))
        self.parameters = params
        self.runtime = runtime

    def record(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.rows]

    def signature(self) -> str:
        return digest(self.record())

    def branch_summary(self) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for r in self.rows:
            entry = summary.setdefault(
                r.rl_branch,
                {'tensors': 0, 'total_params': 0, 'trainable_params': 0, 'rl_head_params': 0},
            )
            p = self.parameters[r.name]
            entry['tensors'] += 1
            entry['total_params'] += r.elements
            if p.requires_grad:
                entry['trainable_params'] += r.elements
            if r.rl_head:
                entry['rl_head_params'] += r.elements
        return summary

    def assert_flags(self, active_names: set[str]) -> None:
        current = dict(self.runtime.named_parameters())
        if any(current.get(n) is not p for n, p in self.parameters.items()):
            raise RuntimeError('Parameter objects changed after catalog binding')
        wrong = [n for n, p in self.parameters.items() if p.requires_grad != (n in active_names)]
        if wrong:
            raise RuntimeError('Frozen mask differs after selection: ' + str(wrong[:8]))
