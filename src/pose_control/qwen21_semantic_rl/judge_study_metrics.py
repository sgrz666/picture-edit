"""Summaries of Stage 1 Judge repeats, independent references, and live metering."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
import math
from statistics import fmean, median, pstdev

from numpy import percentile
from scipy.stats import spearmanr

from .judge.schema import PARTS, validate_box


_SCENES = ("single", "dual")
_MIN_REPEATS = 2
_STD_THRESHOLD = 0.50
_TOKEN_FIELDS = ("prompt_tokens", "cached_prompt_tokens", "completion_tokens", "total_tokens")
_PART_LABELS = {
    "left_hand": "左手", "right_hand": "右手", "face": "脸部", "interaction": "交互",
    "body": "身体", "background": "背景", "unknown": "未标注部位",
}


def _number(value, *, minimum: float = -math.inf, maximum: float = math.inf) -> float | None:
    if type(value) in (int, float) and minimum <= value <= maximum and -math.inf < value < math.inf:
        return float(value)
    return None


def _integer_score(value) -> bool:
    return type(value) is int and 0 <= value <= 4


def _box(value) -> tuple[int, int, int, int] | None:
    try:
        validate_box(value)
    except ValueError:
        return None
    return tuple(value)


@dataclass(frozen=True)
class _Reference:
    bbox: tuple[int, int, int, int] | None = None
    pose_oks: float | None = None
    hand_plausibility: float | None = None


@dataclass
class _Region:
    part: str
    reference: _Reference | None = None
    scores: dict[int, int] = field(default_factory=dict)
    effective_scores: list[float] = field(default_factory=list)
    score_sources: Counter[str] = field(default_factory=Counter)
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


@dataclass
class _Candidate:
    scene: str
    steps: int
    repeats: dict[int, dict | None] = field(default_factory=dict)
    regions: dict[str, _Region] = field(default_factory=dict)
    attempted_repeats: int = 0


def _valid_data(result: dict) -> dict | None:
    data = result.get("data")
    if result.get("status") == "ok" and isinstance(data, dict) and isinstance(data.get("regions"), list):
        return data
    return None


def _collect_regions(candidate: _Candidate, data: dict, repeat: int) -> None:
    seen = set()
    for raw in data["regions"]:
        region_id = raw["region_id"]
        part = raw["body_part"]
        if region_id in seen or part not in PARTS:
            raise ValueError("Duplicate region or unknown body part in Judge result")
        seen.add(region_id)
        region = candidate.regions.setdefault(region_id, _Region(part))
        if region.part not in ("unknown", part):
            raise ValueError("Judge repeats disagree on the body part for one region")
        region.part = part
        score = raw.get("score")
        evaluable = raw.get("evaluable") is True
        if evaluable and _integer_score(score):
            region.scores[repeat] = score
            effective = _number(raw.get("score_value"), minimum=0, maximum=4)
            source = raw.get("score_source")
            if effective is None:
                effective, source = float(score), "discrete"
            if source not in ("discrete", "logprob_expected", "hand_attributes"):
                source = "unspecified"
            region.effective_scores.append(effective)
            region.score_sources[source] += 1
        if evaluable and raw.get("visibility") in ("visible", "partial"):
            bbox = _box(raw.get("bbox"))
            if bbox is not None:
                region.boxes.append(bbox)


def _read_candidates(rows: list[dict], expected: int) -> list[_Candidate]:
    candidates = {}
    for row in rows:
        key = (row["group_id"], row["candidate_id"])
        scene, steps, repeat = row["scene"], row["steps"], row["repeat_index"]
        if scene not in _SCENES or type(steps) is not int or steps <= 0:
            raise ValueError("Judge study rows require a single/dual scene and positive step count")
        if type(repeat) is not int or not 0 <= repeat < expected:
            raise ValueError("Judge study repeat_index is outside the planned zero-based range")
        candidate = candidates.setdefault(key, _Candidate(scene, steps))
        if (scene, steps) != (candidate.scene, candidate.steps):
            raise ValueError("Judge repeats disagree on the candidate scene or step count")
        if repeat in candidate.repeats:
            raise ValueError("Duplicate candidate repeat in Judge study rows")
        result = row["result"]
        data = _valid_data(result)
        candidate.repeats[repeat] = data
        if result.get("status") != "not_run":
            candidate.attempted_repeats += 1
        for region_id, raw in row["reference_regions"].items():
            suffix = region_id.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
            region = candidate.regions.setdefault(region_id, _Region(suffix if suffix in PARTS else "unknown"))
            ref = _Reference(_box(raw.get("bbox_1000")), _number(raw.get("pose_oks")),
                             _number(raw.get("hand_plausibility")))
            if region.reference is not None and region.reference != ref:
                raise ValueError("Independent same-image references disagree across Judge repeats")
            region.reference = ref
        if data is not None:
            _collect_regions(candidate, data, repeat)
    return list(candidates.values())


def _repeat_coverage(candidates: list[_Candidate], expected: int) -> dict:
    counts = [sum(result is not None for result in candidate.repeats.values()) for candidate in candidates]
    attempted = sum(candidate.attempted_repeats for candidate in candidates)
    unattempted = sum(candidate.attempted_repeats == 0 for candidate in candidates)
    eligible = sum(counts)
    complete = counts.count(expected)
    invalid = counts.count(0) - unattempted
    return {
        "candidates": len(candidates),
        "complete_candidates": complete,
        "partial_candidates": len(candidates) - complete - invalid - unattempted,
        "invalid_candidates": invalid,
        "unattempted_candidates": unattempted,
        "expected_repeats": len(candidates) * expected,
        "attempted_repeats": attempted,
        "valid_repeats": eligible,
        "invalid_repeats": attempted - eligible,
        "missing_repeats": len(candidates) * expected - attempted,
    }


def _weighted_kappa(pairs: list[tuple[int, int]]) -> float | None:
    n = len(pairs)
    if n < 2:
        return None
    left, right = zip(*pairs)
    # Squared ordinal disagreement against independent draws from both marginals.
    chance = n * sum(a * a + b * b for a, b in pairs) - 2 * sum(left) * sum(right)
    observed = n * sum((a - b) ** 2 for a, b in pairs)
    return 1 - observed / chance if chance else None


def _repeatability(regions: list[_Region], expected: int) -> dict:
    eligible = [region for region in regions if len(region.scores) >= _MIN_REPEATS]
    stds = [pstdev(region.scores.values()) for region in eligible]
    effective_stds = [pstdev(region.effective_scores) for region in eligible]
    counts = [len(region.scores) for region in regions]
    complete = counts.count(expected)
    no_score = counts.count(0)
    score_sources = Counter()
    for region in regions:
        score_sources.update(region.score_sources)
    kappas = []
    for first, second in combinations(range(expected), 2):
        pairs = [(region.scores[first], region.scores[second]) for region in regions
                 if first in region.scores and second in region.scores]
        kappas.append({"repeat_indices": [first, second], "paired_candidate_regions": len(pairs),
                       "candidate_regions": len(regions), "kappa": _weighted_kappa(pairs)})
    return {
        "candidate_regions": len(regions),
        "eligible_candidate_regions": len(stds),
        "complete_candidate_regions": complete,
        "partial_candidate_regions": len(regions) - complete - no_score,
        "invalid_candidate_regions": no_score,
        "evaluable_scores": sum(counts),
        "expected_scores": len(regions) * expected,
        "median_std": median(stds) if stds else None,
        "effective_median_std": median(effective_stds) if effective_stds else None,
        "score_source_counts": dict(sorted(score_sources.items())),
        "pairwise_kappa": kappas,
    }


def _correlation(candidates: list[_Candidate], parts: tuple[str, ...], metric: str) -> dict:
    reference_regions = paired_regions = 0
    scores, references = [], []
    for candidate in candidates:
        pairs = []
        for region in candidate.regions.values():
            if region.part not in parts or region.reference is None:
                continue
            value = getattr(region.reference, metric)
            if value is None:
                continue
            reference_regions += 1
            if len(region.scores) >= _MIN_REPEATS:
                pairs.append((fmean(region.scores.values()), value))
        if pairs:
            paired_regions += len(pairs)
            judge, reference = zip(*pairs)
            scores.append(fmean(judge))
            references.append(fmean(reference))

    rho = None
    if len(set(scores)) >= 2 and len(set(references)) >= 2:
        rho = float(spearmanr(scores, references).statistic)
    return {
        "rho": rho,
        "paired_candidates": len(scores),
        "candidate_count": len(candidates),
        "paired_candidate_regions": paired_regions,
        "reference_candidate_regions": reference_regions,
    }


def _iou(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    overlap_x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = overlap_x * overlap_y
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def _bbox_iou(regions: list[_Region], expected: int) -> dict:
    ious = []
    reference_opportunities = missing_reference = 0
    for region in regions:
        reference = region.reference.bbox if region.reference else None
        if reference is None:
            missing_reference += len(region.boxes)
            continue
        reference_opportunities += expected
        ious.extend(_iou(bbox, reference) for bbox in region.boxes)
    return {
        "paired_boxes": len(ious),
        "judge_boxes": len(ious) + missing_reference,
        "reference_box_opportunities": reference_opportunities,
        "missing_judge_boxes": reference_opportunities - len(ious),
        "missing_reference_boxes": missing_reference,
        "mean_iou": fmean(ious) if ious else None,
        "median_iou": median(ious) if ious else None,
    }


def _provider_summary(rows: list[dict]) -> dict:
    cached = invalid = attempts = usage_rows = 0
    costs, latencies = [], []
    tokens = {name: [] for name in _TOKEN_FIELDS}
    for row in rows:
        result = row["result"]
        if result.get("status") == "not_run":
            continue
        if result.get("cache_hit") is True:
            cached += 1
            continue
        count = result.get("attempts")
        cost = _number(result.get("cost_cny_upper_bound"), minimum=0)
        if type(count) is not int or count <= 0 or cost is None:
            continue
        attempts += count
        costs.append(cost)
        invalid += _valid_data(result) is None
        latency = _number(result.get("latency_s"), minimum=0)
        if latency is not None:
            latencies.append(latency)
        usage = result.get("usage")
        if isinstance(usage, dict):
            for name in tokens:
                value = usage.get(name)
                if type(value) is int and value >= 0:
                    tokens[name].append(value)
            total = usage.get("total_tokens")
            usage_rows += type(total) is int and total >= 0

    p50, p95 = map(float, percentile(latencies, [50, 95])) if latencies else (None, None)
    cost_total = math.fsum(costs) if costs else None
    return {
        "cached_repeats": cached,
        "live_repeats": len(costs),
        "invalid_live_repeats": invalid,
        "metered_attempts": attempts,
        "mean_attempts_per_live_repeat": attempts / len(costs) if costs else None,
        "latency_rows": len(latencies),
        "latency_p50_s": p50,
        "latency_p95_s": p95,
        "reported_usage_rows": usage_rows,
        "missing_usage_rows": len(costs) - usage_rows,
        "reported_tokens": {name: sum(values) if values else None for name, values in tokens.items()},
        "cost_cny_upper_bound": cost_total,
        "mean_cost_cny_upper_bound_per_attempt": cost_total / attempts if attempts else None,
    }


def summarize_study(rows: list[dict], *, expected_repeats: int = 3) -> dict:
    """Aggregate Judge repeats keyed by group, candidate, and zero-based repeat index."""
    if type(expected_repeats) is not int or expected_repeats < 1:
        raise ValueError("expected_repeats must be a positive integer")
    candidates = _read_candidates(rows, expected_repeats)
    coverage = _repeat_coverage(candidates, expected_repeats)
    by_scene_steps = defaultdict(list)
    by_scene = {scene: [] for scene in _SCENES}
    by_part = defaultdict(list)
    by_scene_part = {scene: defaultdict(list) for scene in _SCENES}
    pooled = []
    for candidate in candidates:
        by_scene_steps[(candidate.scene, candidate.steps)].append(candidate)
        for region in candidate.regions.values():
            pooled.append(region)
            by_scene[candidate.scene].append(region)
            by_part[region.part].append(region)
            by_scene_part[candidate.scene][region.part].append(region)

    coverage["by_scene_and_steps"] = [
        {"scene": scene, "steps": steps, **_repeat_coverage(group, expected_repeats)}
        for (scene, steps), group in sorted(by_scene_steps.items())
    ]
    pooled_stats = _repeatability(pooled, expected_repeats)
    median_std = pooled_stats["median_std"]
    return {
        "expected_repeats": expected_repeats,
        "repeat_coverage": coverage,
        "gate": {"passed": median_std <= _STD_THRESHOLD if median_std is not None else None,
                 "threshold": _STD_THRESHOLD, "minimum_evaluable_repeats": _MIN_REPEATS,
                 "median_std": median_std, "eligible_candidate_regions": pooled_stats["eligible_candidate_regions"]},
        "repeatability": {
            "pooled": pooled_stats,
            "by_scene": {scene: _repeatability(regions, expected_repeats) for scene, regions in by_scene.items()},
            "by_part": {part: _repeatability(regions, expected_repeats) for part, regions in sorted(by_part.items())},
            "by_scene_and_part": {
                scene: {part: _repeatability(regions, expected_repeats) for part, regions in sorted(parts.items())}
                for scene, parts in by_scene_part.items()
            },
        },
        "correlations": {
            "pose_oks": _correlation(candidates, ("body",), "pose_oks"),
            "hand_plausibility": _correlation(candidates, ("left_hand", "right_hand"), "hand_plausibility"),
        },
        "bbox_iou": _bbox_iou(pooled, expected_repeats),
        "provider": _provider_summary(rows),
        "human_blind_ratings": {"status": "pending", "completed_ratings": 0},
    }


def _display(value, digits: int = 3) -> str:
    if value is None:
        return "未定义"
    return str(value) if type(value) is int else f"{value:.{digits}f}"


def render_study_summary(summary: dict) -> str:
    """Render Stage 1 evidence and denominators as Chinese Markdown."""
    scenes = {"single": "单人", "dual": "双人"}
    coverage, gate = summary["repeat_coverage"], summary["gate"]
    repeatability = summary["repeatability"]
    gate_text = {True: "通过", False: "未通过", None: "有效重复不足"}[gate["passed"]]
    lines = [
        "# Stage 1 Judge 校准汇总",
        "",
        f"区域重复标准差门槛为 {gate['threshold']:.2f}。门禁结果为**{gate_text}**。"
        f"纳入 {gate['eligible_candidate_regions']} 个候选图与区域组合，中位标准差 {_display(gate['median_std'])}。",
        "",
        "## 重复覆盖",
        "",
        f"每个已登记的候选图计划评审 {summary['expected_repeats']} 次。完整候选图的各次评审均返回结构化结果。"
        "计划中尚未开始的重复计为缺失。",
        "",
        "| 场景与步数 | 候选图 | 完整 | 部分 | 已尝试但无有效结果 | 未开始 | 有效重复 | 无效重复 | 缺失重复 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, entry in [("合计", coverage)] + [
        (f"{scenes[entry['scene']]} {entry['steps']} 步", entry) for entry in coverage["by_scene_and_steps"]
    ]:
        lines.append(f"| {label} | {entry['candidates']} | {entry['complete_candidates']} | {entry['partial_candidates']} | "
                     f"{entry['invalid_candidates']} | {entry['unattempted_candidates']} | {entry['valid_repeats']} | "
                     f"{entry['invalid_repeats']} | {entry['missing_repeats']} |")

    lines += [
        "", "## 区域重复评分", "",
        "对同一候选图和区域的 0–4 整数分计算总体标准差，再取中位数。每个纳入组合至少有两次可评估结果。",
        "",
        "| 范围 | 候选图与区域组合 | 有效统计组合 | 完整评分组合 | 部分评分组合 | 无评分组合 | 整数分中位标准差 | 训练分中位标准差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    stats = [("合计", repeatability["pooled"])]
    stats.extend((scenes[scene], entry) for scene, entry in repeatability["by_scene"].items())
    stats.extend((_PART_LABELS[part], entry) for part, entry in repeatability["by_part"].items())
    for label, entry in stats:
        lines.append(f"| {label} | {entry['candidate_regions']} | {entry['eligible_candidate_regions']} | "
                     f"{entry['complete_candidate_regions']} | {entry['partial_candidate_regions']} | "
                     f"{entry['invalid_candidate_regions']} | {_display(entry['median_std'])} | "
                     f"{_display(entry['effective_median_std'])} |")

    sources = repeatability["pooled"]["score_source_counts"]
    lines += [
        "",
        "训练分优先使用 `score_value`，缺失时沿用整数分。"
        f"可评估评分中，logprob 期望分 {sources.get('logprob_expected', 0)} 次，整数分 {sources.get('discrete', 0)} 次，"
        f"手部属性加权分 {sources.get('hand_attributes', 0)} 次，来源未标注 {sources.get('unspecified', 0)} 次。",
        "", "## 两两二次加权 Cohen κ", "",
        "同一候选图和区域在两次重复中均有可评估整数分时才进入配对。",
        "", "| 重复序号 | 配对数 | 组合总数 | κ |", "| --- | ---: | ---: | ---: |",
    ]
    for pair in repeatability["pooled"]["pairwise_kappa"]:
        first, second = pair["repeat_indices"]
        lines.append(f"| {first + 1} 与 {second + 1} | {pair['paired_candidate_regions']} | "
                     f"{pair['candidate_regions']} | {_display(pair['kappa'])} |")

    box = summary["bbox_iou"]
    lines += [
        "", "## 独立指标", "",
        "Spearman 先在同区域合并可评估的重复评分，再在有对应参考值的区域内求均值。每个候选图贡献一个配对点。",
        "", "| 指标 | 配对候选图 / 总数 | 配对区域 / 有参考区域 | Spearman ρ |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, key in [("SDPose OKS（身体）", "pose_oks"), ("手部合理性（左右手）", "hand_plausibility")]:
        entry = summary["correlations"][key]
        lines.append(f"| {label} | {entry['paired_candidates']} / {entry['candidate_count']} | "
                     f"{entry['paired_candidate_regions']} / {entry['reference_candidate_regions']} | {_display(entry['rho'])} |")
    lines += [
        "",
        "定位仅计入 Judge 可评估且标为可见或部分可见的有效框。",
        f"同图 BBox IoU 共配对 {box['paired_boxes']} 个框，均值 {_display(box['mean_iou'])}，"
        f"中位数 {_display(box['median_iou'])}。{box['reference_box_opportunities']} 个有参考框的重复位置中，"
        f"Judge 缺框 {box['missing_judge_boxes']} 个。另有 {box['missing_reference_boxes']} 个 Judge 框缺独立参考。",
    ]

    provider = summary["provider"]
    tokens = provider["reported_tokens"]
    lines += [
        "", "## API 延迟与用量", "",
        f"计量重复 {provider['live_repeats']} 次，其中无效 {provider['invalid_live_repeats']} 次。"
        f"共 {provider['metered_attempts']} 次已计量尝试，每次计量重复平均 {_display(provider['mean_attempts_per_live_repeat'])} 次尝试。"
        f"缓存命中另计 {provider['cached_repeats']} 次。",
        "",
        "| 指标 | 实测或估算值 |", "| --- | ---: |",
        f"| P50 端到端延迟（秒） | {_display(provider['latency_p50_s'])} |",
        f"| P95 端到端延迟（秒） | {_display(provider['latency_p95_s'])} |",
        f"| 用量已上报 / 缺用量的重复次数 | {provider['reported_usage_rows']} / {provider['missing_usage_rows']} |",
        f"| 输入 / 缓存命中输入 / 输出 tokens | {_display(tokens['prompt_tokens'])} / "
        f"{_display(tokens['cached_prompt_tokens'])} / {_display(tokens['completion_tokens'])} |",
        f"| 已上报总 tokens | {_display(tokens['total_tokens'])} |",
        f"| 峰时成本上界（元） | {_display(provider['cost_cny_upper_bound'], 6)} |",
        f"| 每次已计量尝试的平均成本上界（元） | {_display(provider['mean_cost_cny_upper_bound_per_attempt'], 6)} |",
        "",
        f"延迟样本为 {provider['latency_rows']} 次计量重复，包含重试。成本上界含缺少供应商用量时保留的预留额。",
        "",
        "## 人工盲评",
        "",
        f"人工盲评待录入，已录入评分 {summary['human_blind_ratings']['completed_ratings']} 份。",
    ]
    return "\n".join(lines) + "\n"
