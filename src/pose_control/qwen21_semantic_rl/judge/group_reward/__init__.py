"""Workspace-based Group Semantic Reward Agent package."""
from __future__ import annotations

from .body_cost_sim import BODY_COST_SIM_SCHEMA, simulate_localized_body_cost
from .cli_runner import GroupCLIRunner, GroupEvaluationResult, GroupRewardJudge, SUPPORTED_CLI_MODELS
from .event_validator import EventValidationReport, validate_tool_events
from .group_schema import GROUP_PRESERVATION, GROUP_SEVERITY, GROUP_VISIBILITY, build_group_schema
from .manifest import (
    FACE_HAND_PROTOCOL,
    GROUP_CACHE_NAMESPACE,
    GROUP_PROTOCOL_VERSION,
    GROUP_SCHEMA_VERSION,
    build_manifest,
    group_cache_key,
    ranking_dimensions_for_anchors,
    verify_manifest,
)
from .panels import PanelBuildResult, ROICropInfo, build_detail_panel, extract_candidate_rois, verify_roi_pixel_match
from .prompts import GROUP_PROMPT_VERSION, build_judge_prompt_md, build_rubric_md, build_task_md
from .rank_compiler import (
    compile_group_rankings,
    compile_ranking_dimension,
    fuse_score_and_rank_advantages,
    rank_reward_tensor_for_regions,
)
from .report import render_evaluation_markdown, render_severe_defects_board, write_group_artifacts
from .response_validator import GroupValidationReport, is_severe_region_row, validate_group_response, validate_score_distribution
from .reward_adapter import adapt_group_to_critiques, resolve_candidate_mapping
from .score_compiler import (
    SOURCE_DISCRETE,
    SOURCE_SELF_REPORTED,
    SOURCE_TOKEN_LOGPROB,
    VALID_SCORE_MODES,
    compile_expected_scores,
    expected_score_from_distribution,
)
from .workspace import GroupWorkspace, build_group_workspace, verify_workspace_integrity

__all__ = [
    "BODY_COST_SIM_SCHEMA",
    "EventValidationReport",
    "FACE_HAND_PROTOCOL",
    "GROUP_CACHE_NAMESPACE",
    "GROUP_PRESERVATION",
    "GROUP_PROMPT_VERSION",
    "GROUP_PROTOCOL_VERSION",
    "GROUP_SCHEMA_VERSION",
    "GROUP_SEVERITY",
    "GROUP_VISIBILITY",
    "GroupCLIRunner",
    "GroupEvaluationResult",
    "GroupRewardJudge",
    "GroupValidationReport",
    "GroupWorkspace",
    "PanelBuildResult",
    "ROICropInfo",
    "SOURCE_DISCRETE",
    "SOURCE_SELF_REPORTED",
    "SOURCE_TOKEN_LOGPROB",
    "SUPPORTED_CLI_MODELS",
    "VALID_SCORE_MODES",
    "adapt_group_to_critiques",
    "build_detail_panel",
    "build_group_schema",
    "build_group_workspace",
    "build_judge_prompt_md",
    "build_manifest",
    "build_rubric_md",
    "build_task_md",
    "compile_expected_scores",
    "compile_group_rankings",
    "compile_ranking_dimension",
    "expected_score_from_distribution",
    "extract_candidate_rois",
    "fuse_score_and_rank_advantages",
    "group_cache_key",
    "is_severe_region_row",
    "rank_reward_tensor_for_regions",
    "ranking_dimensions_for_anchors",
    "render_evaluation_markdown",
    "render_severe_defects_board",
    "resolve_candidate_mapping",
    "simulate_localized_body_cost",
    "validate_group_response",
    "validate_score_distribution",
    "validate_tool_events",
    "verify_manifest",
    "verify_roi_pixel_match",
    "verify_workspace_integrity",
    "write_group_artifacts",
]
