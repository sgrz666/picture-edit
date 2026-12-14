"""Compare absolute and rank-mixed signals on a single frozen assessment."""

from .rank_compiler import fuse_score_and_rank_advantages


def compare_signals(integer, expected, ranks, severe, names, *, min_valid, floors):
    if integer.shape != expected.shape or not integer.isfinite().equal(expected.isfinite()):
        raise ValueError("Score variants must share eligible regions")
    results = {}
    for floor in dict.fromkeys(floors):
        report = {"region_ids": list(names)}
        for key, scores, mode, weight in [
            ("E1_group_integer", integer, "integer", 0.0),
            ("E2_group_expected", expected, "expected", 0.0),
            ("E4_expected_plus_rank_0.2", expected, "expected_rank", 0.2),
        ]:
            advantage, stats = fuse_score_and_rank_advantages(
                scores,
                ranks,
                score_mode=mode,
                lambda_rank=weight,
                min_valid=min_valid,
                std_floor=floor,
                severe_mask=severe,
            )
            report[key] = dict(
                active_regions=sum(stats["active_regions"]),
                active_ids=[name for name, on in zip(names, stats["active_regions"], strict=True) if on],
                stds=stats["std"],
                valid_counts=stats["valid_counts"],
                nonzero_adv_entries=int((advantage != 0).sum()),
            )
        results[str(floor)] = report
    return results
