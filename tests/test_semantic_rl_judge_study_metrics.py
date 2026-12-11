"""Offline contract tests for Stage 1 Judge study statistics."""

import json

import pytest


def _region(part, score, *, bbox=None, evaluable=True, visibility="visible"):
    return {"region_id": f"p1.{part}", "body_part": part, "score": score, "evaluable": evaluable,
            "visibility": visibility, "bbox": bbox}


def _row(candidate, repeat, regions=(), *, group="g", scene="single", steps=6, status="ok", refs=None, **result):
    return {
        "group_id": group, "candidate_id": candidate, "scene": scene, "steps": steps, "repeat_index": repeat,
        "result": {"status": status, "data": {"regions": list(regions), "overall": 3, "preservation": {"pose": 4}},
                   "latency_s": 0.0, "attempts": 0, "cache_hit": False, "usage": None,
                   "cost_cny_upper_bound": None, **result},
        "reference_regions": refs or {},
    }


def test_repeatability_uses_population_std_and_visible_coverage():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    rows = [_row("c1", i, [_region("left_hand", score), _region("body", 3)])
            for i, score in enumerate((0, 2, 4))]
    rows += [_row("c1", i, [_region("left_hand", 3)], group="other", scene="dual") for i in (0, 1)]
    rows.append(_row("c1", 2, [_region("left_hand", 0)], group="other", scene="dual", status="invalid"))
    rows.append(_row("c2", 0, status="invalid", refs={"p1.left_hand": {"bbox_1000": None}}))
    summary = summarize_study(rows)

    assert summary["repeat_coverage"]["complete_candidates"] == 1
    assert summary["repeat_coverage"]["partial_candidates"] == 1
    assert summary["repeat_coverage"]["invalid_candidates"] == 1
    assert summary["repeat_coverage"]["attempted_repeats"] == 7
    assert summary["repeat_coverage"]["invalid_repeats"] == 2
    assert summary["repeat_coverage"]["missing_repeats"] == 2
    hands = summary["repeatability"]["by_part"]["left_hand"]
    assert hands["candidate_regions"] == 3
    assert hands["eligible_candidate_regions"] == 2
    assert hands["median_std"] == pytest.approx((8 / 3) ** 0.5 / 2)
    assert summary["repeatability"]["by_scene"]["single"]["median_std"] == pytest.approx((8 / 3) ** 0.5 / 2)
    assert summary["gate"]["median_std"] == 0
    assert summary["gate"]["passed"] is True


def test_non_evaluable_and_insufficient_repetitions_never_pass_gate():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    rows = [_row("c1", 0, [_region("face", 4)]),
            _row("c1", 1, [_region("face", 0, evaluable=False)]),
            _row("c1", 2, [_region("face", 0)], status="invalid")]
    summary = summarize_study(rows)
    assert summary["gate"]["passed"] is None
    assert summary["gate"]["median_std"] is None
    assert summary["gate"]["eligible_candidate_regions"] == 0

    unstable = [_row("c1", 0, [_region("face", 0)]), _row("c1", 1, [_region("face", 4)])]
    assert summarize_study(unstable)["gate"]["passed"] is False


def test_effective_score_stability_and_sources_do_not_change_discrete_gate():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    raw_regions = [
        {**_region("face", 0), "score_value": 1.9, "score_source": "logprob_expected"},
        {**_region("face", 4), "score_value": 2.1, "score_source": "logprob_expected"},
        _region("face", 2),
    ]
    summary = summarize_study([_row("c1", repeat, [region]) for repeat, region in enumerate(raw_regions)])
    pooled = summary["repeatability"]["pooled"]

    assert pooled["effective_median_std"] == pytest.approx((0.02 / 3) ** 0.5)
    assert pooled["score_source_counts"] == {"discrete": 1, "logprob_expected": 2}
    assert summary["gate"]["median_std"] == pytest.approx((8 / 3) ** 0.5)
    assert summary["gate"]["passed"] is False


def test_pairwise_weighted_kappa_uses_matched_raw_scores():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    rows = [_row(f"c{candidate}", repeat, [{**_region("body", raw), "expected_score": 1.5}])
            for candidate, pair in enumerate(((0, 0), (2, 3), (4, 4)))
            for repeat, raw in enumerate(pair)]
    kappas = summarize_study(rows)["repeatability"]["pooled"]["pairwise_kappa"]

    assert kappas[0]["repeat_indices"] == [0, 1]
    assert kappas[0]["paired_candidate_regions"] == 3
    assert kappas[0]["candidate_regions"] == 3
    assert kappas[0]["kappa"] == pytest.approx(16 / 17)
    assert kappas[1]["paired_candidate_regions"] == 0
    assert kappas[1]["kappa"] is None

    constants = [_row(c, i, [_region("body", 4)]) for c in ("c1", "c2") for i in (0, 1)]
    fixed = summarize_study(constants)["repeatability"]["pooled"]["pairwise_kappa"][0]
    assert fixed["paired_candidate_regions"] == 2
    assert fixed["kappa"] is None


def test_spearman_uses_one_paired_mean_per_candidate_even_with_two_hands():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    cases = [([(4, 0), (0, 0), (2, 0)], (0.1, 0.3)),
             ([(1, 3), (3, 3)], (0.5, 0.7)), ([(4, 4), (4, 4)], (0.8, 1.0))]
    rows = []
    for candidate, (repeats, hand_refs) in enumerate(cases):
        refs = {f"p1.{part}": {"pose_oks": value, "hand_plausibility": value}
                for part, value in zip(("left_hand", "right_hand"), hand_refs)}
        refs["p1.body"] = {"pose_oks": 0.7}
        for repeat, (left, right) in enumerate(repeats):
            regions = [_region("left_hand", left), _region("right_hand", right), _region("body", candidate)]
            rows.append(_row(f"c{candidate}", repeat, regions, refs=refs))

    correlations = summarize_study(rows)["correlations"]
    assert correlations["hand_plausibility"]["paired_candidates"] == 3
    assert correlations["hand_plausibility"]["paired_candidate_regions"] == 6
    assert correlations["hand_plausibility"]["rho"] == pytest.approx(1)
    assert correlations["pose_oks"]["paired_candidates"] == 3
    assert correlations["pose_oks"]["paired_candidate_regions"] == 3
    assert correlations["pose_oks"]["rho"] is None


def test_iou_pairs_only_valid_boxes_and_counts_missing_boxes():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    refs = {"p1.body": {"bbox_1000": [0, 0, 1000, 1000]}, "p1.face": {"bbox_1000": [0, 0, 0, 100]}}
    rows = [_row("c1", 0, [_region("body", 3, bbox=[0, 0, 500, 1000]), _region("face", 4, bbox=[0, 0, 10, 10])], refs=refs),
            _row("c1", 1, [_region("body", 3, bbox=[10, 0, 0, 1000])], refs=refs),
            _row("c1", 2, [_region("body", 0, bbox=[0, 0, 1000, 1000])], refs=refs, status="invalid")]
    bbox = summarize_study(rows)["bbox_iou"]
    assert bbox["paired_boxes"] == 1
    assert bbox["reference_box_opportunities"] == 3
    assert bbox["missing_judge_boxes"] == 2
    assert bbox["missing_reference_boxes"] == 1
    assert bbox["mean_iou"] == bbox["median_iou"] == 0.5


@pytest.mark.parametrize(("evaluable", "visibility"), [
    (False, "occluded_normal"), (True, "missing_abnormal"), (False, "low_resolution"),
    (False, "not_visible"), (False, "visible"),
])
def test_iou_excludes_boxes_that_do_not_localize_a_visible_evaluable_region(evaluable, visibility):
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    bbox = [0, 0, 1000, 1000]
    refs = {"p1.left_hand": {"bbox_1000": bbox}}
    rows = [_row("c1", 0, [_region("left_hand", 0 if evaluable else None, bbox=bbox,
                                   evaluable=evaluable, visibility=visibility)], refs=refs),
            _row("c1", 1, [_region("left_hand", 4, bbox=bbox, visibility="partial")], refs=refs)]
    summary = summarize_study(rows, expected_repeats=2)

    assert summary["bbox_iou"]["paired_boxes"] == 1
    assert summary["bbox_iou"]["reference_box_opportunities"] == 2
    assert summary["bbox_iou"]["missing_judge_boxes"] == 1
    assert summary["repeatability"]["pooled"]["evaluable_scores"] == 1 + evaluable


def test_not_run_rows_preserve_planned_denominators_as_missing():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import render_study_summary, summarize_study

    bbox = [0, 0, 1000, 1000]
    refs = {"p1.body": {"bbox_1000": bbox}}
    rows = [_row("c1", 0, [_region("body", 4, bbox=bbox)], refs=refs),
            _row("c1", 1, status="invalid", refs=refs, attempts=1, cost_cny_upper_bound=0.02),
            _row("c1", 2, status="not_run", refs=refs)]
    rows.extend(_row("c2", i, status="not_run", refs=refs, attempts=1, cost_cny_upper_bound=0.9) for i in range(3))
    rows.extend(_row("c3", i, status="invalid" if i == 0 else "not_run", refs=refs) for i in range(3))
    summary = summarize_study(rows)

    coverage = summary["repeat_coverage"]
    assert coverage["candidates"] == 3
    assert coverage["partial_candidates"] == coverage["invalid_candidates"] == coverage["unattempted_candidates"] == 1
    assert coverage["expected_repeats"] == 9
    assert coverage["attempted_repeats"] == 3
    assert coverage["invalid_repeats"] == 2
    assert coverage["missing_repeats"] == 6
    assert summary["repeatability"]["pooled"]["expected_scores"] == 9
    assert summary["bbox_iou"]["reference_box_opportunities"] == 9
    assert summary["bbox_iou"]["missing_judge_boxes"] == 8
    assert summary["provider"]["metered_attempts"] == 1
    assert "未开始" in render_study_summary(summary)


def test_provider_metrics_exclude_cache_and_include_invalid_metered_attempts():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    rows = [_row("c1", 0, latency_s=5.0, attempts=2, status="invalid", usage={"total_tokens": 80}, cost_cny_upper_bound=0.04),
            _row("c1", 1, latency_s=1.0, attempts=1, usage={"total_tokens": 20}, cost_cny_upper_bound=0.01),
            _row("c1", 2, latency_s=99.0, attempts=1, cache_hit=True, usage={"total_tokens": 900}, cost_cny_upper_bound=0.90),
            _row("c2", 0, latency_s=100.0, attempts=1),
            _row("c2", 1, latency_s=100.0, attempts=0, status="invalid")]
    provider = summarize_study(rows)["provider"]

    assert provider["cached_repeats"] == 1
    assert provider["live_repeats"] == 2
    assert provider["invalid_live_repeats"] == 1
    assert provider["metered_attempts"] == 3
    assert provider["latency_p50_s"] == 3.0
    assert provider["latency_p95_s"] == pytest.approx(4.8)
    assert provider["reported_tokens"]["total_tokens"] == 100
    assert provider["cost_cny_upper_bound"] == pytest.approx(0.05)
    assert provider["mean_cost_cny_upper_bound_per_attempt"] == pytest.approx(0.05 / 3)


def test_empty_summary_serializes_nulls_and_labels_human_blind_ratings_pending():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import render_study_summary, summarize_study

    summary = summarize_study([])
    assert summary["gate"]["passed"] is None
    assert summary["provider"]["latency_p95_s"] is None
    assert summary["provider"]["reported_tokens"]["total_tokens"] is None
    assert summary["human_blind_ratings"]["status"] == "pending"
    json.dumps(summary, allow_nan=False)

    markdown = render_study_summary(summary)
    assert "人工盲评待录入" in markdown
    assert "SDPose OKS" in markdown
    assert "P95" in markdown
    assert "0.50" in markdown


def test_duplicate_candidate_repeat_is_rejected():
    from src.pose_control.qwen21_semantic_rl.judge_study_metrics import summarize_study

    row = _row("c1", 0)
    with pytest.raises(ValueError, match="Duplicate.*repeat"):
        summarize_study([row, row])
