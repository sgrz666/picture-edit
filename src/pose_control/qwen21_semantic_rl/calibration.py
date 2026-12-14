"""Offline human-vs-judge calibration. Only verified, explicitly thresholded evidence can enable body credit."""

from __future__ import annotations

from collections import defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import mean

from .config import assert_no_secrets, sha256_bytes, sha256_json
from .judge.prompts import ANATOMY_VERSION, HAND_VERSION, HAND_PROMPT, separated_version
from .judge.schema import ANATOMY_ERRORS, VISIBILITY, validate_box
from .judge_study_metrics import _weighted_kappa
from .regions import _iou

SCHEMA = "semantic_human_calibration_v1"
GROUP_SCHEMA = "semantic_group_human_calibration_v1"
GROUP_GEMINI_SCHEMA = "semantic_group_gemini_calibration_v1"


def group_judge_signature(cfg) -> str:
    """Pin the complete Group Semantic Reward Agent contract for independent calibration."""
    from .judge.group_reward.group_schema import GROUP_PRESERVATION, GROUP_SEVERITY, GROUP_VISIBILITY
    from .judge.group_reward.prompts import GEMINI_EVALUATION_PROMPT_TEMPLATE, GROUP_PROMPT_VERSION

    gr = cfg.judge.group_reward
    return sha256_json(
        dict(
            evaluation_mode="group_workspace",
            backend=cfg.judge.backend,
            model=cfg.judge.model,
            model_revision=cfg.judge.model_revision,
            reasoning_effort=cfg.judge.reasoning_effort,
            group_size=cfg.judge.group_size,
            protocol=gr.protocol,
            prompt_version=GROUP_PROMPT_VERSION,
            prompt_template_sha256=sha256_bytes(GEMINI_EVALUATION_PROMPT_TEMPLATE.encode("utf-8")),
            schema_enums=dict(
                visibility=list(GROUP_VISIBILITY),
                severity=list(GROUP_SEVERITY),
                preservation=list(GROUP_PRESERVATION),
            ),
            require_all_images=gr.require_all_images,
            allow_roi_recheck=gr.allow_roi_recheck,
            max_roi_reads=gr.max_roi_reads,
            validate_tool_events=gr.validate_tool_events,
            require_score_distribution=gr.require_score_distribution,
            strict_anatomy_gate=gr.strict_anatomy_gate,
            score_mode=gr.score_mode,
            rank_advantage_weight=gr.rank_advantage_weight,
        )
    )


def judge_signature(cfg):
    from .judge.prompts import ANATOMY_PROMPT, CRITIQUE_PROMPT_V1, RUBRIC_PROMPT_V1
    from .judge.schema import critique_schema, HAND_WEIGHTS

    keys = (
        "base_url",
        "backend",
        "model",
        "model_revision",
        "input_mode",
        "temperature",
        "max_tokens",
        "reasoning_effort",
        "local_model_path",
        "use_json_schema",
        "logprobs",
        "top_logprobs",
    )
    return sha256_json(
        dict(
            judge={k: getattr(cfg.judge, k) for k in keys},
            instructions=[RUBRIC_PROMPT_V1, CRITIQUE_PROMPT_V1, ANATOMY_PROMPT]
                + ([HAND_PROMPT, HAND_WEIGHTS] if cfg.judge.hand_attributes else []),
            schema=critique_schema(True, cfg.judge.hand_attributes),
            dynamic=cfg.enable_dynamic_rubric,
        )
    )


def _passes(metrics, limits):
    if not limits:
        return False
    fields = ("precision", "recall", "mean_iou")
    if (
        set(limits) != {"min_per_class", *fields}
        or type(limits["min_per_class"]) is not int
        or limits["min_per_class"] < 1
        or any(type(limits[f]) not in (int, float) or not 0 < limits[f] <= 1 for f in fields)
    ):
        raise ValueError("Explicit positive calibration thresholds required")
    return (
        min(metrics["positives"], metrics["negatives"]) >= limits["min_per_class"]
        and metrics["abstained"] == 0
        and all(metrics[f] is not None and metrics[f] >= limits[f] for f in fields)
    )


def calibrate(study: Path, ratings: Path, limits: dict | None = None):
    """Use first judgments, not the most favorable repeat. Missing predictions stay in coverage."""
    meta = json.loads((study / "study.json").read_bytes())
    hashes = meta["evidence_sha256"]

    def verified(name):
        data = (study / name).read_bytes()
        if sha256_bytes(data) != hashes[name]:
            raise ValueError(f"Changed study evidence: {name}")
        return data

    key = json.loads(verified("blind_key.json"))
    expected, asset_hashes = {}, set()
    for code, case in key.items():
        if Path(code).name != code or not code.startswith("case-"):
            raise ValueError("Unsafe blind identifier")
        for role in ("source", "pose", "candidate"):
            digest = sha256_bytes((study / "blind" / code / (role + ".png")).read_bytes())
            if digest != case[role + "_sha256"]:
                raise ValueError("Blind image SHA mismatch")
            asset_hashes.add(digest)
        for region, pair in case["regions"].items():
            expected[code, region] = (case["group_id"], case["candidate_id"], *pair)
    locks = {
        x["group_id"]: x["result"].get("sha256") for x in map(json.loads, verified("rubrics.jsonl").splitlines())
    }
    predictions = {}
    for row in map(json.loads, verified("judgments.jsonl").splitlines()):
        if row["repeat_index"] != 0:
            continue
        k = row["group_id"], row["candidate_id"]
        if k in predictions:
            raise ValueError("Duplicate first judgment")
        result = row["result"]
        if result["status"] == "ok":
            if not locks.get(k[0]) or locks[k[0]] != result["rubric_sha"]:
                raise ValueError("Unbound rubric")
            predictions[k] = {r["region_id"]: r for r in result["data"]["regions"]}
        else:
            predictions[k] = {}
    if set(predictions) != {(row[0], row[1]) for row in expected.values()}:
        raise ValueError("First judgments do not match the blind image set")
    raw = ratings.read_bytes()
    groups = defaultdict(list)
    seen = set()
    tp = fp = fn = tn = abstained = 0
    overlaps = []
    for row in csv.DictReader(StringIO(raw.decode("utf-8-sig"))):
        k = row["blind_id"], row["region_id"]
        if k not in expected or k in seen:
            raise ValueError("Unknown or duplicate human annotation")
        seen.add(k)
        group, candidate, person, part = expected[k]
        if (person, part) != (row["person_id"], row["body_part"]):
            raise ValueError("Human region assignment changed")
        vis, score = row["visibility"], row["score"].strip()
        if vis not in VISIBILITY:
            raise ValueError("Incomplete human visibility label")
        valid = vis in ("visible", "partial", "missing_abnormal")
        if (
            (valid and score not in ("0", "1", "2", "3", "4"))
            or (not valid and score)
            or (vis == "missing_abnormal" and int(score) > 1)
        ):
            raise ValueError("Human score conflicts with visibility")
        pred = predictions.get((group, candidate), {}).get(k[1])
        if pred and (pred["body_part"] != part or pred["person_id"] != person):
            raise ValueError("Judge region assignment changed")
        available = bool(pred and pred["evaluable"] and pred["confidence"] >= meta["min_confidence"])
        groups[part].append(
            (
                int(score) if valid else None,
                pred["score"] if available else None,
                vis,
                pred["visibility"] if pred else None,
            )
        )
        if part != "body" or not valid:
            continue
        label = row["body_error"]
        if label not in ANATOMY_ERRORS | {"none"}:
            raise ValueError("Expected an explicit body error or none")
        positive = label != "none"
        if positive:
            box = json.loads(row["defect_bbox"])
            validate_box(box)
        if not available:
            abstained += 1
        detected = available and pred["error_type"] in ANATOMY_ERRORS
        if positive and detected:
            tp += 1
            overlaps.append(_iou(box, pred["bbox"]) if pred["bbox"] else 0.0)
        elif positive:
            fn += 1
        elif detected:
            fp += 1
        else:
            tn += 1
    if not seen or seen != expected.keys():
        raise ValueError("Incomplete human annotation coverage")
    parts = {}
    for part, rows in groups.items():
        pairs = [(a, b) for a, b, _, _ in rows if a is not None and b is not None]
        parts[part] = dict(
            total=len(rows),
            paired=len(pairs),
            kappa=_weighted_kappa(pairs),
            mae=mean(abs(a - b) for a, b in pairs) if pairs else None,
            severe_disagreements=sum((a <= 1) != (b <= 1) for a, b in pairs),
            visibility_agreement=mean(int(v == w) for _, _, v, w in rows),
            occlusion_as_missing=sum(v == "occluded_normal" and w == "missing_abnormal" for _, _, v, w in rows),
        )
    anatomy = dict(
        positives=tp + fn,
        negatives=tn + fp,
        true_positive=tp,
        false_positive=fp,
        abstained=abstained,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        mean_iou=mean(overlaps) if overlaps else None,
    )
    passed = _passes(anatomy, limits)
    return dict(
        schema=SCHEMA,
        ratings_sha256=sha256_bytes(raw),
        evidence_sha256=hashes,
        limits=limits,
        parts=parts,
        anatomy=anatomy,
        completed_ratings=len(seen),
        asset_hashes=sorted(asset_hashes),
        judge_signature=meta["judge_signature"],
        approved=passed
        and meta["mock"] is False
        and not meta["failure"]
        and meta["gate"]["passed"] is True
        and not meta["missing_rows"]
        and meta["prompt_version"] in (ANATOMY_VERSION, HAND_VERSION),
        **{
            k: meta[k]
            for k in (
                "manifest_sha256",
                "model",
                "model_revision",
                "backend",
                "min_confidence",
                "prompt_version",
                "request_settings",
            )
        },
    )


def export_group_calibration_template(
    group_dirs: list[Path] | tuple[Path, ...],
    output_csv: Path,
) -> dict:
    """Export a blank blind human-rating CSV template from verified frozen group directories."""
    if not group_dirs:
        raise ValueError("At least one verified group directory is required")
    rows: list[list[str]] = []
    group_ids: list[str] = []
    for raw_dir in group_dirs:
        gdir = Path(raw_dir)
        ws = gdir / "judge_workspace"
        jr = gdir / "judge_results"
        ws_manifest = json.loads((ws / "manifest.json").read_bytes())
        metrics = json.loads((jr / "metrics.json").read_bytes())
        gid = ws_manifest["group_id"]
        if (
            metrics.get("status") != "ok"
            or metrics.get("group_id") != gid
            or metrics.get("required_files_read_count") != metrics.get("required_files_expected_count")
        ):
            raise ValueError(f"Group {gid} failed workspace audit and cannot be exported for calibration")
        group_ids.append(gid)
        for cid in ws_manifest["read_order"]:
            for reg in ws_manifest["applicable_regions"]:
                rows.append([gid, cid, reg["region_id"], reg["person_id"], reg["body_part"], "", "", "", ""])
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "group_id", "candidate_id", "region_id", "person_id", "body_part",
            "visibility", "score", "body_error", "defect_bbox",
        ])
        writer.writerows(rows)
    return {"groups": group_ids, "rows": len(rows), "path": str(out)}


def calibrate_group(
    group_dirs: list[Path] | tuple[Path, ...],
    ratings: Path,
    limits: dict | None = None,
    *,
    cfg=None,
    min_confidence: float | None = None,
    manifest_sha256s: list[str] | tuple[str, ...] = (),
) -> dict:
    """Independently calibrate Group Semantic Reward outputs against blind human ratings.

    Every group directory must be a complete, SHA256-verified group review with zero
    validation warnings and zero ranking conflicts. Legacy per-candidate studies cannot
    produce this schema.
    """
    from .judge.group_reward.reward_adapter import _VISIBILITY_TO_LEGACY

    if not group_dirs:
        raise ValueError("Independent group calibration requires at least one verified group directory")
    conf_floor = cfg.region.min_confidence if (min_confidence is None and cfg is not None) else (
        0.5 if min_confidence is None else min_confidence
    )
    if type(conf_floor) not in (int, float) or not 0 <= conf_floor <= 1:
        raise ValueError("Invalid min_confidence for group calibration")

    evidence_sha256: dict[str, str] = {}
    asset_hashes: set[str] = set()
    expected: dict[tuple[str, str, str], tuple[str, str]] = {}
    predictions: dict[tuple[str, str, str], dict] = {}
    group_meta: dict | None = None
    group_ids: list[str] = []

    for raw_dir in group_dirs:
        gdir = Path(raw_dir)
        ws = gdir / "judge_workspace"
        jr = gdir / "judge_results"
        priv = gdir / "private"
        manifest_bytes = (ws / "manifest.json").read_bytes()
        metrics_bytes = (jr / "metrics.json").read_bytes()
        resp_bytes = (jr / "response_validated.json").read_bytes()
        mapping_bytes = (priv / "candidate_mapping.json").read_bytes()

        ws_manifest = json.loads(manifest_bytes)
        metrics = json.loads(metrics_bytes)
        resp = json.loads(resp_bytes)
        mapping = json.loads(mapping_bytes)

        gid = ws_manifest["group_id"]
        if gid in group_ids:
            raise ValueError(f"Duplicate group_id in calibration set: {gid}")
        group_ids.append(gid)
        if (
            metrics.get("status") != "ok"
            or metrics.get("group_id") != gid
            or resp.get("group_id") != gid
            or mapping.get("group_id") != gid
            or metrics.get("required_files_read_count") != metrics.get("required_files_expected_count")
            or metrics.get("validation_warnings")
            or metrics.get("ranking_conflicts")
        ):
            raise ValueError(f"Group {gid} failed workspace/integrity audit and cannot be calibrated")

        model = metrics.get("model")
        effort = metrics.get("reasoning_effort")
        cli_ver = metrics.get("cli_version")
        model_rev = f"{model}@{cli_ver}" if (model and cli_ver) else None
        protocol = metrics.get("protocol_version")
        ws_allows_roi = bool(ws_manifest.get("optional_files"))
        if cfg is not None and bool(cfg.judge.group_reward.allow_roi_recheck) != ws_allows_roi:
            raise ValueError(f"Group {gid} workspace ROI policy disagrees with cfg.judge.group_reward")
        cur_meta = dict(
            backend="gemini_cli",
            model=model,
            model_revision=model_rev,
            reasoning_effort=effort,
            protocol_version=protocol,
            allow_roi_recheck=ws_allows_roi,
            max_roi_reads=(
                cfg.judge.group_reward.max_roi_reads
                if cfg is not None
                else ws_manifest.get("max_roi_reads")
            ),
        )
        if group_meta is None:
            group_meta = cur_meta
        elif cur_meta != group_meta:
            raise ValueError(f"Inconsistent judge metadata across calibrated groups ({gid})")

        evidence_sha256[f"{gid}/manifest.json"] = sha256_bytes(manifest_bytes)
        evidence_sha256[f"{gid}/metrics.json"] = sha256_bytes(metrics_bytes)
        evidence_sha256[f"{gid}/response_validated.json"] = sha256_bytes(resp_bytes)
        evidence_sha256[f"{gid}/candidate_mapping.json"] = sha256_bytes(mapping_bytes)

        for ref_key in ("source", "target_pose"):
            ref_rel = ws_manifest["references"][ref_key]
            ref_sha = sha256_bytes((ws / ref_rel).read_bytes())
            if ref_sha != ws_manifest["file_sha256"][ref_rel]:
                raise ValueError(f"Reference image SHA mismatch in group {gid}: {ref_rel}")
            asset_hashes.add(ref_sha)

        applicable = {r["region_id"]: (r["person_id"], r["body_part"]) for r in ws_manifest["applicable_regions"]}
        by_cid = {c["candidate_id"]: c for c in resp["candidates"]}
        if set(by_cid) != set(mapping["mapping"]):
            raise ValueError(f"Candidate ID mismatch in group {gid}")
        for cid, entry in mapping["mapping"].items():
            full_rel = f"candidates/{cid}/full.png"
            full_sha = sha256_bytes((ws / full_rel).read_bytes())
            if full_sha != entry["workspace_full_sha256"] or full_sha != ws_manifest["file_sha256"][full_rel]:
                raise ValueError(f"Candidate image SHA mismatch in group {gid}/{cid}")
            asset_hashes.add(full_sha)
            reg_map = {r["region_id"]: r for r in by_cid[cid]["regions"]}
            for rid, (person, part) in applicable.items():
                expected[(gid, cid, rid)] = (person, part)
                if rid in reg_map:
                    predictions[(gid, cid, rid)] = reg_map[rid]

    assert group_meta is not None
    raw = Path(ratings).read_bytes()
    groups_by_part = defaultdict(list)
    seen = set()
    tp = fp = fn = tn = abstained = 0
    overlaps: list[float] = []

    for row in csv.DictReader(StringIO(raw.decode("utf-8-sig"))):
        k = (row["group_id"], row["candidate_id"], row["region_id"])
        if k not in expected or k in seen:
            raise ValueError("Unknown or duplicate group human annotation")
        seen.add(k)
        person, part = expected[k]
        if (person, part) != (row["person_id"], row["body_part"]):
            raise ValueError("Human region assignment changed")
        vis_raw, score = row["visibility"], row["score"].strip()
        vis = _VISIBILITY_TO_LEGACY.get(vis_raw, vis_raw)
        if vis not in VISIBILITY:
            raise ValueError("Incomplete human visibility label")
        valid = vis in ("visible", "partial", "missing_abnormal")
        if (
            (valid and score not in ("0", "1", "2", "3", "4"))
            or (not valid and score)
            or (vis == "missing_abnormal" and int(score) > 1)
        ):
            raise ValueError("Human score conflicts with visibility")
        pred = predictions.get(k)
        if pred and (pred["body_part"] != part or pred["person_id"] != person):
            raise ValueError("Judge region assignment changed")
        available = bool(pred and pred["evaluable"] and pred["confidence"] >= conf_floor)
        pred_vis = _VISIBILITY_TO_LEGACY.get(pred["visibility"], pred["visibility"]) if pred else None
        groups_by_part[part].append(
            (
                int(score) if valid else None,
                pred["score"] if available else None,
                vis,
                pred_vis,
            )
        )
        if part != "body" or not valid:
            continue
        label = row["body_error"]
        if label not in ANATOMY_ERRORS | {"none"}:
            raise ValueError("Expected an explicit body error or none")
        positive = label != "none"
        if positive:
            box = json.loads(row["defect_bbox"])
            validate_box(box)
        if not available:
            abstained += 1
        detected = available and (pred["error_type"] in ANATOMY_ERRORS)
        if positive and detected:
            tp += 1
            overlaps.append(_iou(box, pred["bbox"]) if pred["bbox"] else 0.0)
        elif positive:
            fn += 1
        elif detected:
            fp += 1
        else:
            tn += 1

    if not seen or seen != expected.keys():
        raise ValueError("Incomplete group human annotation coverage")

    parts = {}
    for part, rows in groups_by_part.items():
        pairs = [(a, b) for a, b, _, _ in rows if a is not None and b is not None]
        parts[part] = dict(
            total=len(rows),
            paired=len(pairs),
            kappa=_weighted_kappa(pairs),
            mae=mean(abs(a - b) for a, b in pairs) if pairs else None,
            severe_disagreements=sum((a <= 1) != (b <= 1) for a, b in pairs),
            visibility_agreement=mean(int(v == w) for _, _, v, w in rows),
            occlusion_as_missing=sum(v == "occluded_normal" and w == "missing_abnormal" for _, _, v, w in rows),
        )
    anatomy = dict(
        positives=tp + fn,
        negatives=tn + fp,
        true_positive=tp,
        false_positive=fp,
        abstained=abstained,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        mean_iou=mean(overlaps) if overlaps else None,
    )
    passed = _passes(anatomy, limits)
    sig = group_judge_signature(cfg) if cfg is not None else None
    return dict(
        schema=GROUP_SCHEMA,
        evaluation_mode="group_workspace",
        group_ids=group_ids,
        manifest_sha256s=list(manifest_sha256s),
        ratings_sha256=sha256_bytes(raw),
        evidence_sha256=evidence_sha256,
        limits=limits,
        parts=parts,
        anatomy=anatomy,
        completed_ratings=len(seen),
        asset_hashes=sorted(asset_hashes),
        judge_signature=sig,
        min_confidence=conf_floor,
        approved=bool(passed and sig is not None),
        **group_meta,
    )


def calibrate_group_with_gemini(
    target_group_dirs: list[Path] | tuple[Path, ...],
    adjudicator_group_dirs: list[Path] | tuple[Path, ...],
    limits: dict | None = None,
    *,
    cfg=None,
    min_confidence: float | None = None,
    manifest_sha256s: list[str] | tuple[str, ...] = (),
) -> dict:
    """Calibrate a target Group Judge against an independent Gemini adjudicator session.

    Replaces manual CSV labeling with a cryptographically disjoint Gemini adjudication run
    (e.g., stronger reasoning tier or independent blind re-evaluation). Rejects self-same
    sessions (`session_sha256` overlap) and always stamps `calibration_authority="gemini_adjudicator"`
    so it is never confused with human-labeled `semantic_group_human_calibration_v1`.
    """
    from .judge.group_reward.reward_adapter import _VISIBILITY_TO_LEGACY

    if not target_group_dirs or len(target_group_dirs) != len(adjudicator_group_dirs):
        raise ValueError("Independent Gemini calibration requires paired target and adjudicator group directories")
    conf_floor = cfg.region.min_confidence if (min_confidence is None and cfg is not None) else (
        0.5 if min_confidence is None else min_confidence
    )
    if type(conf_floor) not in (int, float) or not 0 <= conf_floor <= 1:
        raise ValueError("Invalid min_confidence for Gemini group calibration")

    def _load_verified_group(gdir: Path, *, check_cfg):
        ws = gdir / "judge_workspace"
        jr = gdir / "judge_results"
        priv = gdir / "private"
        manifest_bytes = (ws / "manifest.json").read_bytes()
        metrics_bytes = (jr / "metrics.json").read_bytes()
        resp_bytes = (jr / "response_validated.json").read_bytes()
        mapping_bytes = (priv / "candidate_mapping.json").read_bytes()
        ws_manifest = json.loads(manifest_bytes)
        metrics = json.loads(metrics_bytes)
        resp = json.loads(resp_bytes)
        mapping = json.loads(mapping_bytes)
        gid = ws_manifest["group_id"]
        if (
            metrics.get("status") != "ok"
            or metrics.get("group_id") != gid
            or resp.get("group_id") != gid
            or mapping.get("group_id") != gid
            or metrics.get("required_files_read_count") != metrics.get("required_files_expected_count")
            or metrics.get("validation_warnings")
            or metrics.get("ranking_conflicts")
            or not metrics.get("session_sha256")
        ):
            raise ValueError(f"Group {gid} failed workspace/session audit")
        assets: set[str] = set()
        for ref_key in ("source", "target_pose"):
            rel = ws_manifest["references"][ref_key]
            digest = sha256_bytes((ws / rel).read_bytes())
            if digest != ws_manifest["file_sha256"][rel]:
                raise ValueError(f"Reference image SHA mismatch in {gid}: {rel}")
            assets.add(digest)
        by_cid = {c["candidate_id"]: c for c in resp["candidates"]}
        if set(by_cid) != set(mapping["mapping"]):
            raise ValueError(f"Candidate ID mismatch in {gid}")
        by_true_index: dict[int, tuple[str, dict[str, dict]]] = {}
        for cid, entry in mapping["mapping"].items():
            full_rel = f"candidates/{cid}/full.png"
            full_sha = sha256_bytes((ws / full_rel).read_bytes())
            if full_sha != entry["workspace_full_sha256"] or full_sha != ws_manifest["file_sha256"][full_rel]:
                raise ValueError(f"Candidate image SHA mismatch in {gid}/{cid}")
            assets.add(full_sha)
            by_true_index[entry["true_index"]] = (full_sha, {r["region_id"]: r for r in by_cid[cid]["regions"]})
        ws_allows_roi = bool(ws_manifest.get("optional_files"))
        if check_cfg is not None and bool(check_cfg.judge.group_reward.allow_roi_recheck) != ws_allows_roi:
            raise ValueError(f"Group {gid} workspace ROI policy disagrees with cfg.judge.group_reward")
        meta = dict(
            backend="gemini_cli",
            model=metrics.get("model"),
            model_revision=(
                f"{metrics.get('model')}@{metrics.get('cli_version')}"
                if metrics.get("model") and metrics.get("cli_version")
                else None
            ),
            reasoning_effort=metrics.get("reasoning_effort"),
            protocol_version=metrics.get("protocol_version"),
            allow_roi_recheck=ws_allows_roi,
            max_roi_reads=(
                check_cfg.judge.group_reward.max_roi_reads
                if check_cfg is not None
                else ws_manifest.get("max_roi_reads")
            ),
        )
        digests = {
            "manifest.json": sha256_bytes(manifest_bytes),
            "metrics.json": sha256_bytes(metrics_bytes),
            "response_validated.json": sha256_bytes(resp_bytes),
            "candidate_mapping.json": sha256_bytes(mapping_bytes),
        }
        applicable = {r["region_id"]: (r["person_id"], r["body_part"]) for r in ws_manifest["applicable_regions"]}
        return gid, meta, metrics["session_sha256"], applicable, by_true_index, assets, digests

    evidence_sha256: dict[str, str] = {}
    asset_hashes: set[str] = set()
    target_meta: dict | None = None
    group_ids: list[str] = []
    target_sessions: list[str] = []
    adjudicator_sessions: list[str] = []
    adjudicator_models: set[str] = set()
    groups_by_part = defaultdict(list)
    tp = fp = fn = tn = abstained = 0
    overlaps: list[float] = []
    compared = 0

    for t_dir, a_dir in zip(target_group_dirs, adjudicator_group_dirs, strict=True):
        tgid, tmeta, tsess, tapp, tmap, tassets, tdig = _load_verified_group(Path(t_dir), check_cfg=cfg)
        agid, ameta, asess, aapp, amap, aassets, adig = _load_verified_group(Path(a_dir), check_cfg=None)
        if tgid != agid or tapp != aapp or set(tmap) != set(amap):
            raise ValueError(f"Target and adjudicator groups do not match ({tgid} vs {agid})")
        if tsess == asess:
            raise ValueError(
                f"Independent Gemini calibration forbids self-grading the same session ({tgid}: {tsess})"
            )
        if tgid in group_ids:
            raise ValueError(f"Duplicate group_id in Gemini calibration set: {tgid}")
        group_ids.append(tgid)
        target_sessions.append(tsess)
        adjudicator_sessions.append(asess)
        if ameta.get("model"):
            adjudicator_models.add(str(ameta["model"]))
        if target_meta is None:
            target_meta = tmeta
        elif tmeta != target_meta:
            raise ValueError(f"Inconsistent target judge metadata across calibrated groups ({tgid})")
        asset_hashes.update(tassets)
        asset_hashes.update(aassets)
        for k, v in tdig.items():
            evidence_sha256[f"{tgid}/target/{k}"] = v
        for k, v in adig.items():
            evidence_sha256[f"{tgid}/adjudicator/{k}"] = v

        for idx in sorted(tmap):
            t_sha, t_regs = tmap[idx]
            a_sha, a_regs = amap[idx]
            if t_sha != a_sha:
                raise ValueError(f"Candidate image SHA mismatch between target and adjudicator ({tgid} idx={idx})")
            for rid, (person, part) in tapp.items():
                t_row = t_regs.get(rid)
                a_row = a_regs.get(rid)
                if a_row is None or (a_row["person_id"], a_row["body_part"]) != (person, part):
                    raise ValueError(f"Adjudicator missing or mismatched region {rid}")
                if t_row is not None and (t_row["person_id"], t_row["body_part"]) != (person, part):
                    raise ValueError(f"Target judge mismatched region {rid}")
                a_vis = _VISIBILITY_TO_LEGACY.get(a_row["visibility"], a_row["visibility"])
                t_vis = _VISIBILITY_TO_LEGACY.get(t_row["visibility"], t_row["visibility"]) if t_row else None
                a_avail = bool(a_row["evaluable"] and a_row["confidence"] >= conf_floor)
                t_avail = bool(t_row and t_row["evaluable"] and t_row["confidence"] >= conf_floor)
                groups_by_part[part].append((
                    a_row["score"] if a_avail else None,
                    t_row["score"] if t_avail else None,
                    a_vis,
                    t_vis,
                ))
                compared += 1
                if part != "body" or not a_avail:
                    continue
                a_err = a_row["error_type"]
                positive = a_err in ANATOMY_ERRORS or (a_vis == "missing_abnormal" and a_row["bbox"] is not None)
                if positive and a_row["bbox"] is None:
                    continue
                if not t_avail:
                    abstained += 1
                t_err = t_row["error_type"] if t_avail else None
                detected = t_avail and (
                    t_err in ANATOMY_ERRORS or (t_vis == "missing_abnormal" and t_row["bbox"] is not None)
                )
                if positive and detected:
                    tp += 1
                    overlaps.append(_iou(a_row["bbox"], t_row["bbox"]) if t_row["bbox"] else 0.0)
                elif positive:
                    fn += 1
                elif detected:
                    fp += 1
                else:
                    tn += 1

    if set(target_sessions).intersection(adjudicator_sessions):
        raise ValueError("Adjudicator and target Gemini sessions must be strictly disjoint")
    assert target_meta is not None
    parts = {}
    for part, rows in groups_by_part.items():
        pairs = [(a, b) for a, b, _, _ in rows if a is not None and b is not None]
        parts[part] = dict(
            total=len(rows),
            paired=len(pairs),
            kappa=_weighted_kappa(pairs),
            mae=mean(abs(a - b) for a, b in pairs) if pairs else None,
            severe_disagreements=sum((a <= 1) != (b <= 1) for a, b in pairs),
            visibility_agreement=mean(int(v == w) for _, _, v, w in rows),
            occlusion_as_missing=sum(v == "occluded_normal" and w == "missing_abnormal" for _, _, v, w in rows),
        )
    anatomy = dict(
        positives=tp + fn,
        negatives=tn + fp,
        true_positive=tp,
        false_positive=fp,
        abstained=abstained,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        mean_iou=mean(overlaps) if overlaps else None,
    )
    passed = _passes(anatomy, limits)
    sig = group_judge_signature(cfg) if cfg is not None else None
    return dict(
        schema=GROUP_GEMINI_SCHEMA,
        calibration_authority="gemini_adjudicator",
        evaluation_mode="group_workspace",
        group_ids=group_ids,
        manifest_sha256s=list(manifest_sha256s),
        adjudicator_models=sorted(adjudicator_models),
        adjudicator_session_sha256s=adjudicator_sessions,
        target_session_sha256s=target_sessions,
        evidence_sha256=evidence_sha256,
        limits=limits,
        parts=parts,
        anatomy=anatomy,
        completed_ratings=compared,
        asset_hashes=sorted(asset_hashes),
        judge_signature=sig,
        min_confidence=conf_floor,
        approved=bool(passed and sig is not None),
        **target_meta,
    )


def validate_body_calibration(cfg, manifests=()):
    if cfg.region.credit_protocol != "localized_body":
        return
    group_mode = cfg.judge.evaluation_mode == "group_workspace"
    if not cfg.region.calibration_path or not cfg.region.calibration_sha256:
        if group_mode:
            raise ValueError(
                "Group anatomy cost requires independent group calibration; per-candidate approval cannot transfer"
            )
        raise ValueError("Localized body rewards require pinned human calibration")
    raw = Path(cfg.region.calibration_path).read_bytes()
    if sha256_bytes(raw) != cfg.region.calibration_sha256:
        raise ValueError("Calibration SHA mismatch")
    doc = json.loads(raw)
    assert_no_secrets(doc, context="calibration")
    if group_mode:
        authority = getattr(cfg.region, "calibration_authority", "human")
        allowed_schemas = (GROUP_SCHEMA,) if authority == "human" else (GROUP_SCHEMA, GROUP_GEMINI_SCHEMA)
        if doc.get("schema") not in allowed_schemas:
            raise ValueError(
                "Group anatomy cost requires independent group calibration; per-candidate approval cannot transfer"
            )
        if doc.get("schema") == GROUP_GEMINI_SCHEMA:
            t_sess = doc.get("target_session_sha256s") or []
            a_sess = doc.get("adjudicator_session_sha256s") or []
            if (
                doc.get("calibration_authority") != "gemini_adjudicator"
                or not t_sess
                or not a_sess
                or set(t_sess).intersection(a_sess)
            ):
                raise ValueError("Gemini group calibration requires disjoint adjudicator and target sessions")
        gr = cfg.judge.group_reward
        if (
            doc.get("approved") is not True
            or doc.get("evaluation_mode") != "group_workspace"
            or doc.get("judge_signature") != group_judge_signature(cfg)
            or doc.get("protocol_version") != gr.protocol
            or doc.get("backend") != cfg.judge.backend
            or cfg.judge.backend != "gemini_cli"
            or not cfg.judge.model_revision
            or doc.get("model_revision") != cfg.judge.model_revision
            or doc.get("model") != cfg.judge.model
            or doc.get("reasoning_effort") != cfg.judge.reasoning_effort
            or doc.get("allow_roi_recheck") != gr.allow_roi_recheck
            or doc.get("max_roi_reads") != gr.max_roi_reads
            or doc.get("min_confidence") != cfg.region.min_confidence
            or not _passes(doc["anatomy"], doc["limits"])
        ):
            raise ValueError("Group calibration not approved for this group judge")
        cal_manifests = set(doc.get("manifest_sha256s") or [])
        cal_assets = set(doc.get("asset_hashes") or [])
        for path in manifests:
            manifest = json.loads(Path(path).read_bytes())
            images = {g[k]["sha256"] for g in manifest["groups"] for k in ("source", "pose", "target") if k in g}
            if manifest["manifest_sha256"] in cal_manifests or images.intersection(cal_assets):
                raise ValueError("Calibration data cannot be used for training")
        return
    if (
        doc.get("schema") != SCHEMA
        or doc.get("approved") is not True
        or doc.get("judge_signature") != judge_signature(cfg)
        or doc.get("prompt_version") != separated_version(cfg.judge)
        or doc.get("backend") != cfg.judge.backend
        or cfg.judge.backend == "mock"
        or not cfg.judge.model_revision
        or doc.get("model_revision") != cfg.judge.model_revision
        or doc.get("model") != cfg.judge.model
        or doc.get("request_settings", {}).get("mode") != cfg.judge.input_mode
        or doc.get("min_confidence") != cfg.region.min_confidence
        or not _passes(doc["anatomy"], doc["limits"])
    ):
        raise ValueError("Calibration not approved for this judge")
    for path in manifests:
        manifest = json.loads(Path(path).read_bytes())
        images = {g[k]["sha256"] for g in manifest["groups"] for k in ("source", "pose", "target") if k in g}
        if manifest["manifest_sha256"] == doc["manifest_sha256"] or images.intersection(doc["asset_hashes"]):
            raise ValueError("Calibration data cannot be used for training")
