"""Shared Stage 2 schemas, constants, confounder metrics, and HAD usage gate."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from prepare_had import ROOT, SEED, dhash, read_rows, sha256, short_side, size_bin, write_json, write_rows
from review import CROP_PIXELS, MIN_HAND_SIDE, PHASH_MAX_DISTANCE, box_area, d_distance, intersect, square_crop


PROTOCOL_VERSION = "had-hand-blind-v2.0"

GLIMMER_PROMPT = (
    "只检查局部图中央指定手的可见结构。"
    "A 可见部分未见结构异常，B 明确轻微结构异常，C 明确严重结构异常，D 证据不足。"
    "遮挡、握持、自然并指或画质问题本身不能判为结构异常。"
    "仅返回一个 JSON 对象，label 填 A、B、C 或 D。"
)

VALID_LABELS = ("A", "B", "C", "D")
ANSWER_PREFIX = '{"label":"'
PILOT_QUOTAS = {"A": 24, "B": 6, "C": 24, "D": 6}
FULL_TRAIN_QUOTAS = {"A": 120, "B": 30, "C": 120, "D": 30}
DEV_QUOTAS = {"A": 24, "B": 6, "C": 24, "D": 6}
SEALED_TEST_QUOTAS = {"A": 60, "B": 10, "C": 40, "D": 10}
MIN_HARD_NORMAL_PER_SPLIT = 12

LOCALIZATION_STATUSES = ("matched", "wrong_target", "ambiguous_target", "box_offset")
STEP1_SELECTIONS = ("point_clicked", "ambiguous_target")
REVIEW_ROLES = ("primary", "secondary", "adjudicator")
VISIBILITY_VALUES = ("clear", "partial", "insufficient")
OCCLUSION_VALUES = ("none", "mild", "heavy")
BLUR_VALUES = ("sharp", "mild_blur", "severe_blur")
NEIGHBOR_HAND_VALUES = ("no", "yes_same_person", "yes_other_person", "yes_uncertain")
APPEARANCE_VALUES = ("natural", "minor", "major", "unknown")
HARD_NORMAL_TAGS = (
    "holding",
    "occlusion",
    "natural_finger_contact",
    "fist",
    "two_hands_overlap",
    "foreshortening",
)
STRUCTURE_FIELDS = (
    "extra",
    "missing",
    "fusion",
    "joint_proportion",
    "palm_thumb",
    "wrist",
    "contact",
)
STRUCTURE_VALUES = ("defect", "suspect", "clear", "unknown")
CONTACT_VALUES = ("defect", "suspect", "clear", "unknown", "not_applicable")

# Exact Stage 1 v2 frozen inputs verified by the supervisor (commit 67aa7790).
STAGE1_V2_FIXED_INPUTS = {
    "candidates.jsonl": "e09b773606240880310216fc65259b293a67ebc3f942c8d1e7912177b95b308b",
    "audit/dev_eligible.jsonl": "5e415d9b221ed7154bfb9f72ef5966d3f71bd68399b170fc554e99e7156ae24f",
    "audit/candidate_exclusions.jsonl": "3e52975d48f23e32f88295bd7db40205b386e570fa8a4d1dbecfb16613cbe2a7",
}

POPULATION_SHA256 = "3ad93debbb00c326fa8a92757bb1cee5d0f5b857fc2f6de9fa6f053316ec32ad"
HAD_ARCHIVE_SHA256 = "8a76df510d00cf245e9703575af0dc8db836ace1b4b4ae87556aae4815a3bb73"
HAD_README_SHA256 = "427a29f2026145783257b7d5bebd972fc2b6bfc2369579f5a87ed858dc0aaf71"
BF16_SHARDS_MANIFEST_SHA256 = "c535362e117c63fc398e453264ec58920a5d4165f0dfe604be3bde13f7068f02"
BF16_REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
EXPECTED_GPU_UUID = "GPU-0201739f-3526-3e03-20da-8dc3872b56ec"
EXPECTED_GPU_PCI = "00000000:B8:00.0"

AI_ACTOR_PATTERN = re.compile(
    r"(?:^|[\W_])(ai|assistant|bot|auto|model|gpt|claude|gemini|codex|glimmer|had|hadm|sdpose|prelabel|synthetic)(?:$|[\W_])",
    re.IGNORECASE,
)


def format_label_json(label: str) -> str:
    if label not in VALID_LABELS:
        raise ValueError(f"Invalid structure label: {label!r}")
    return f'{{"label":"{label}"}}'


def is_valid_human_reviewer_id(reviewer_id: object) -> bool:
    if not isinstance(reviewer_id, str):
        return False
    cleaned = reviewer_id.strip()
    if not cleaned or len(cleaned) > 64:
        return False
    if AI_ACTOR_PATTERN.search(cleaned):
        return False
    return True


def crop_oob_fraction(crop_window_xyxy: list[float], image_size: list[int] | tuple[int, int]) -> float:
    x1, y1, x2, y2 = crop_window_xyxy
    w, h = image_size
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        raise ValueError(f"Invalid crop window area: {crop_window_xyxy}")
    inside = intersect([x1, y1, x2, y2], [0.0, 0.0, float(w), float(h)])
    return max(0.0, min(1.0, (area - inside) / area))


def other_had_hands_in_crop(
    crop_window_xyxy: list[float],
    local_hands: list[dict],
    target_instance_id: int | None = None,
) -> list[dict]:
    hits = []
    for hand in local_hands:
        if target_instance_id is not None and hand["instance_id"] == target_instance_id:
            continue
        ov = intersect(crop_window_xyxy, hand["box"])
        if ov > 0:
            hand_area = box_area(hand["box"])
            hits.append({
                "instance_id": hand["instance_id"],
                "level": hand["level"],
                "overlap_fraction_of_other": ov / hand_area if hand_area > 0 else 0.0,
            })
    return hits


def other_pose_hands_in_crop(
    crop_window_xyxy: list[float],
    hand_box_xyxy: list[float],
    pose_hands: list[dict] | None,
) -> list[dict]:
    if not pose_hands:
        return []
    hits = []
    target_area = box_area(hand_box_xyxy)
    for idx, hand in enumerate(pose_hands):
        pbox = hand["box"]
        if intersect(crop_window_xyxy, pbox) <= 0:
            continue
        ov_target = intersect(hand_box_xyxy, pbox)
        p_area = box_area(pbox)
        min_area = min(target_area, p_area)
        # Skip the target hand itself (high IoU / containment with target box).
        if min_area > 0 and (ov_target / min_area) >= 0.45:
            continue
        hits.append({
            "pose_index": idx,
            "side": hand.get("side"),
            "person_index": hand.get("person_index"),
            "overlap_with_crop_fraction": intersect(crop_window_xyxy, pbox) / p_area if p_area > 0 else 0.0,
        })
    return hits


def summarize_confounders(records: list[dict], group_key: str) -> dict:
    """Summarize neighbor hands, generator, scale bin, and OOB >= 20% by group_key."""
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        key = str(rec.get(group_key) or "unassigned")
        grouped.setdefault(key, []).append(rec)
    summary = {}
    for key, items in sorted(grouped.items()):
        by_gen = Counter(item.get("generator", "unknown") for item in items)
        by_bin = Counter(item.get("hand_short_side_bin", "unknown") for item in items)
        by_neighbor_human = Counter(item.get("visible_neighbor_hand") or "unreviewed" for item in items)
        single_had = sum(1 for item in items if int(item.get("other_had_hands_in_crop", 0)) == 0)
        multi_had = len(items) - single_had
        single_pose = sum(
            1 for item in items
            if item.get("other_pose_hands_in_crop") is not None and int(item["other_pose_hands_in_crop"]) == 0
        )
        multi_pose = sum(
            1 for item in items
            if item.get("other_pose_hands_in_crop") is not None and int(item["other_pose_hands_in_crop"]) > 0
        )
        oob_ge20 = sum(1 for item in items if float(item.get("crop_oob_fraction", 0.0)) >= 0.20)
        summary[key] = {
            "count": len(items),
            "generators": dict(sorted(by_gen.items())),
            "hand_short_side_bins": dict(sorted(by_bin.items())),
            "crop_oob_ge_20pct": oob_ge20,
            "crop_oob_ge_20pct_rate": round(oob_ge20 / len(items), 4) if items else 0.0,
            "single_hand_by_had_boxes": single_had,
            "multi_hand_by_had_boxes": multi_had,
            "single_hand_by_sdpose": single_pose,
            "multi_hand_by_sdpose": multi_pose,
            "human_visible_neighbor_hand": dict(sorted(by_neighbor_human.items())),
        }
    return summary


def build_usage_document(
    dataset_root: Path = ROOT,
    hadm_repo_dir: Path | None = None,
) -> dict:
    """Build usage.json recording checked HAD license / authorization status."""
    readme_path = dataset_root.parent / "README.md"
    archive_path = dataset_root.parent / "human_artifact_dataset.zip"
    readme_sha = sha256(readme_path) if readme_path.is_file() else None
    archive_size = archive_path.stat().st_size if archive_path.is_file() else None
    license_files_found: list[str] = []
    for search_dir in [dataset_root.parent, dataset_root, hadm_repo_dir]:
        if search_dir is None or not search_dir.is_dir():
            continue
        for child in sorted(search_dir.iterdir()):
            if child.is_file() and re.search(r"licen[cs]e|copying|terms|notice", child.name, re.I):
                license_files_found.append(str(child))
    return {
        "schema_version": "had-usage-v1",
        "dataset": "Human Artifact Dataset (HAD)",
        "dataset_root": str(dataset_root),
        "archive_path": str(archive_path),
        "archive_size_bytes": archive_size,
        "archive_reference_sha256": HAD_ARCHIVE_SHA256,
        "source_readme_path": str(readme_path),
        "source_readme_sha256": readme_sha,
        "source_readme_expected_sha256": HAD_README_SHA256,
        "paper": "https://arxiv.org/html/2411.13842v2",
        "author_release": "https://github.com/wangkaihong/HADM#dataset-human-artifact-dataset-had",
        "checked_hadm_repo_commit": "d09f66758e169a9271efadf6233c7bb912eb1a9e",
        "license_files_found_in_checked_dirs": license_files_found,
        "training_authorization": "unverified",
        "training_gate": "closed",
        "permitted_scope": [
            "sg 本地只读筛选与统计核验",
            "sg 本地匿名人工逐手盲审",
            "离线评估与 CPU 代码/单测验证",
        ],
        "prohibited_until_authorized": [
            "使用 HAD 图像对 Glimmer 1.5 30B 进行正式或试跑 LoRA 权重训练",
            "将 HAD 原图或裁片上传至外部第三方服务",
            "公开发布包含 HAD 图像的派生数据集",
        ],
        "evidence": [
            "sg 数据目录 README.md 明确限定当前用途为筛选与离线评测，训练前须核实授权。",
            "核查作者 GitHub 仓库 wangkaihong/HADM（本地镜像 commit d09f66758e169a9271efadf6233c7bb912eb1a9e 及公开页）：无 LICENSE 文件，README 未声明适用于 HAD 图像微调下游视觉语言模型的授权条款（默认保留所有权利）。",
            "arXiv:2411.13842v2 论文正文说明图像来自 Midjourney / SDXL / DALL-E 2 / DALL-E 3，论文阅读许可不构成 HAD 图像集合的训练授权。",
            "仓库 docs/、experiments/ 及 models.lock.json 中未记录针对 HAD 训练微调的新增项目授权。",
        ],
        "required_to_open_training_gate": [
            "由项目负责人或法务核实 HAD 用于内部模型微调的书面授权依据，更新 usage.json 中 training_authorization='verified' 与 training_gate='open' 并附依据索引。",
            "完成 60 个训练手位与 60 个开发手位的人工逐手盲审与独立复核（C 类及分歧项双人确认），通过监工第二关复验。",
        ],
        "offline_preparation_preserved": True,
    }


def check_usage_gate(usage_doc: dict) -> None:
    """Raise ValueError unless HAD training authorization is explicitly verified and open."""
    if usage_doc.get("training_authorization") != "verified" or usage_doc.get("training_gate") != "open":
        raise ValueError(
            "HAD training gate is closed: "
            f"training_authorization={usage_doc.get('training_authorization')!r}, "
            f"training_gate={usage_doc.get('training_gate')!r}. "
            "Verify dataset training license and update usage.json before launching training."
        )


def make_blank_response_row(candidate: dict, protocol_version: str = PROTOCOL_VERSION) -> dict:
    """Create a strictly blind, unsubmitted answer record with null human fields."""
    row = {
        "hand_id": candidate["hand_id"],
        "split": candidate["split"],
        "crop_sha256": candidate["crop_sha256"],
        "crop_pixels_sha256": candidate["crop_pixels_sha256"],
        "locator_sha256": candidate["locator_sha256"],
        "protocol_version": protocol_version,
        "calibration_batch": candidate.get("calibration_batch"),
        "reviewer_id": None,
        "review_role": None,
        "submitted": False,
        "step1_crop_selection": None,
        "step1_click_xy": None,
        "step1_saved_at": None,
        "localization_status": None,
        "rework_required": False,
        "rework_note": "",
        "structure_grade": None,
        "hard_normal_tags": [],
        "visibility": None,
        "occlusion": None,
        "occlusion_sources": [],
        "blur_defocus": None,
        "visible_neighbor_hand": None,
        "appearance": None,
        "appearance_evidence": "",
        "structure_checklist": {field: None for field in STRUCTURE_FIELDS},
        "visible_evidence": "",
        "defect_location": "",
        "visible_contradiction": "",
        "occlusion_exclusion": "",
        "whole_image_only_defect": False,
        "submitted_at": None,
    }
    return row


def file_sha256_or_none(path: Path) -> str | None:
    return sha256(path) if path.is_file() else None


def deterministic_id_digest(items: list[str]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update(item.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


__all__ = [
    "ANSWER_PREFIX",
    "APPEARANCE_VALUES",
    "BF16_REVISION",
    "BF16_SHARDS_MANIFEST_SHA256",
    "BLUR_VALUES",
    "CONTACT_VALUES",
    "CROP_PIXELS",
    "DEV_QUOTAS",
    "EXPECTED_GPU_PCI",
    "EXPECTED_GPU_UUID",
    "FULL_TRAIN_QUOTAS",
    "GLIMMER_PROMPT",
    "HAD_ARCHIVE_SHA256",
    "HAD_README_SHA256",
    "HARD_NORMAL_TAGS",
    "LOCALIZATION_STATUSES",
    "MIN_HAND_SIDE",
    "MIN_HARD_NORMAL_PER_SPLIT",
    "NEIGHBOR_HAND_VALUES",
    "OCCLUSION_VALUES",
    "PHASH_MAX_DISTANCE",
    "PILOT_QUOTAS",
    "POPULATION_SHA256",
    "PROTOCOL_VERSION",
    "REVIEW_ROLES",
    "ROOT",
    "SEALED_TEST_QUOTAS",
    "SEED",
    "STAGE1_V2_FIXED_INPUTS",
    "STEP1_SELECTIONS",
    "STRUCTURE_FIELDS",
    "STRUCTURE_VALUES",
    "VALID_LABELS",
    "VISIBILITY_VALUES",
    "box_area",
    "build_usage_document",
    "check_usage_gate",
    "crop_oob_fraction",
    "d_distance",
    "deterministic_id_digest",
    "dhash",
    "file_sha256_or_none",
    "format_label_json",
    "intersect",
    "is_valid_human_reviewer_id",
    "make_blank_response_row",
    "other_had_hands_in_crop",
    "other_pose_hands_in_crop",
    "read_rows",
    "sha256",
    "short_side",
    "size_bin",
    "square_crop",
    "summarize_confounders",
    "write_json",
    "write_rows",
]
