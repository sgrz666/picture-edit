"""Deterministic ranking for dual-gate Contact Hand operating points."""


def rank_dual_gate_candidates(candidates):
    eligible = [row for row in candidates if row["gate_passed"] and row["gate3d_passed"]]
    return sorted(eligible, key=lambda row: (row["relative_delta"], -row["wrist"]))
