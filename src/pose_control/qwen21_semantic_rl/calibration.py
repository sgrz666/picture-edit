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


def validate_body_calibration(cfg, manifests=()):
    if cfg.region.credit_protocol != "localized_body":
        return
    if not cfg.region.calibration_path or not cfg.region.calibration_sha256:
        raise ValueError("Localized body rewards require pinned human calibration")
    raw = Path(cfg.region.calibration_path).read_bytes()
    if sha256_bytes(raw) != cfg.region.calibration_sha256:
        raise ValueError("Calibration SHA mismatch")
    doc = json.loads(raw)
    assert_no_secrets(doc, context="calibration")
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
