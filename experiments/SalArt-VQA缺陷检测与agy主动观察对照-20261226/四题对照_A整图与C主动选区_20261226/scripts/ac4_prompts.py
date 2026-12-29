"""Prompt builder for AC4 (Arms A and C across Q1, Q2, Q3, Q4).

Reuses the exact observation instructions and section assembly order from Pilot `scripts/prompts.py`.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Mapping

PARENT_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(PARENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PARENT_SCRIPTS))

from prompts import WINDOW_LAYOUT_SPEC, build_prompt as _pilot_build_prompt

FORBIDDEN_PROMPT_TOKENS = (
    "SalArt",
    "salart_",
    "clean_reference",
    "paired_generated",
    "artifact_type",
    "Arm A",
    "Arm B",
    "Arm C",
    "只看整图",
    "固定选区",
    "自主选区",
    "直接观察整图",
    "Agent主动选区",
    "q1_answer",
    "q2_answer",
    "q3_answer",
    "q4_answer",
    "pair_id",
    "pilot",
)


def build_ac4_prompt(
    *,
    arm: str,
    system_prompt: str,
    question_prompt: str,
    full_image_path: str,
    window_paths: Mapping[int, str] | None = None,
) -> str:
    """Build exact A/C prompt reusing Pilot template verbatim, with anti-leakage verification."""
    if arm not in ("A", "C"):
        raise ValueError(f"AC4 only allows arms 'A' and 'C', got {arm!r}")
    prompt = _pilot_build_prompt(
        arm=arm,
        system_prompt=system_prompt,
        question_prompt=question_prompt,
        full_image_path=full_image_path,
        window_paths=window_paths if arm == "C" else None,
        fixed_windows=None,
    )
    low = prompt.lower()
    for token in FORBIDDEN_PROMPT_TOKENS:
        # "arm appears" and "arm and" occur in official English questions.
        # A group label ends after the letter, including before punctuation.
        if token.startswith("Arm "):
            leaked = re.search(r"arm[^\S\r\n]+" + token[-1].lower() + r"(?![a-z])", low)
        else:
            leaked = token.lower() in low
        if leaked:
            raise RuntimeError(f"Forbidden leakage token detected in AC4 prompt: {token!r}")
    return prompt


__all__ = ["WINDOW_LAYOUT_SPEC", "FORBIDDEN_PROMPT_TOKENS", "build_ac4_prompt"]
