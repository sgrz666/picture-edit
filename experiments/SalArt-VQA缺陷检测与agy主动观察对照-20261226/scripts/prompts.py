"""Exact prompt builders for Arms A, B, and C.

Guarantees:
- Preserves official `system_prompt` and `q1_prompt` (or `q4_prompt`) verbatim in separate sections.
- Arms B and C receive the exact same 9-window spatial layout specification.
- Never discloses arm name, dataset name, image role, ground-truth label, or pairing status.
"""
from __future__ import annotations

from typing import Mapping, Sequence

WINDOW_LAYOUT_SPEC = """Window layout (9 overlapping local views cropped losslessly from the full image; each window has exactly half the width and half the height of the full image, numbered row-by-row 1 to 9):
- Window 1: top-left (left=0%, top=0%, width=50%, height=50%)
- Window 2: top-center (left=25%, top=0%, width=50%, height=50%)
- Window 3: top-right (left=50%, top=0%, width=50%, height=50%)
- Window 4: middle-left (left=0%, top=25%, width=50%, height=50%)
- Window 5: center (left=25%, top=25%, width=50%, height=50%)
- Window 6: middle-right (left=50%, top=25%, width=50%, height=50%)
- Window 7: bottom-left (left=0%, top=50%, width=50%, height=50%)
- Window 8: bottom-center (left=25%, top=50%, width=50%, height=50%)
- Window 9: bottom-right (left=50%, top=50%, width=50%, height=50%)"""


def _validate_arm(arm: str) -> str:
    if arm not in ("A", "B", "C"):
        raise ValueError(f"Unsupported arm: {arm!r}")
    return arm


def build_prompt(
    *,
    arm: str,
    system_prompt: str,
    question_prompt: str,
    full_image_path: str,
    window_paths: Mapping[int, str] | None = None,
    fixed_windows: Sequence[int] | None = None,
) -> str:
    """Build the full user input prompt passed to `agy -p` for a single isolated question."""
    _validate_arm(arm)

    if arm == "A":
        obs_block = (
            "[Image Observation Instructions]\n"
            f"1. Call `read_file` once to view the full image at:\n"
            f"   `{full_image_path}`\n"
            "2. Do not read any other files and do not use any other tools.\n"
            "3. After inspecting the full image, directly answer the visual question below in the exact JSON format required."
        )
    elif arm == "B":
        if not window_paths or not fixed_windows or len(fixed_windows) != 2:
            raise ValueError("Arm B requires exactly 2 fixed_windows and their window_paths")
        w1, w2 = int(fixed_windows[0]), int(fixed_windows[1])
        if w1 == w2 or w1 not in window_paths or w2 not in window_paths:
            raise ValueError(f"Invalid fixed_windows={fixed_windows} for window_paths")
        obs_block = (
            "[Image Observation Instructions]\n"
            f"{WINDOW_LAYOUT_SPEC}\n\n"
            "Follow this exact step-by-step observation procedure (make ONLY ONE `read_file` call per turn, waiting for each image to be returned before the next call):\n"
            f"1. First, call `read_file` ONLY on the full image:\n"
            f"   `{full_image_path}`\n"
            "   Wait for the full image to be returned before making your next tool call.\n"
            f"2. Second, call `read_file` ONLY on designated Window {w1}:\n"
            f"   `{window_paths[w1]}`\n"
            "   Wait for Window {w1} to be returned before making your next tool call.\n".format(w1=w1)
            + f"3. Third, call `read_file` ONLY on designated Window {w2}:\n"
            f"   `{window_paths[w2]}`\n"
            "   Wait for it to be returned.\n"
            "4. Do not read any other files and do not use any other tools. Using the full image together with both local views, answer the visual question below in the exact JSON format required."
        )
    else:  # Arm C
        if not window_paths or set(window_paths.keys()) != set(range(1, 10)):
            raise ValueError("Arm C requires all 9 window_paths (1..9)")
        file_lines = "\n".join(
            f"   - Window {wid}: `{window_paths[wid]}`" for wid in range(1, 10)
        )
        obs_block = (
            "[Image Observation Instructions]\n"
            f"{WINDOW_LAYOUT_SPEC}\n\n"
            "Available local window files:\n"
            f"{file_lines}\n\n"
            "Follow this exact step-by-step observation procedure (STRICTLY ONE `read_file` call per turn; NEVER request two images in the same turn):\n"
            f"1. First, call `read_file` ONLY on the full image:\n"
            f"   `{full_image_path}`\n"
            "   Do NOT read any window file in this first turn. Wait for the full image to be returned and inspect it.\n"
            "2. Second, based on inspecting the full image, choose ONE window (from 1 to 9) that you want to inspect more closely, and call `read_file` ONLY on that single window file. "
            "Do NOT request a second window in the same turn — wait for the first chosen window to be returned and inspect it.\n"
            "3. Third, after inspecting the returned first window, choose ONE DIFFERENT window (from the remaining 8 windows) and call `read_file` ONLY on that single window file. Wait for it to be returned.\n"
            "4. Do not read any additional files (you must read the full image plus exactly 2 distinct local windows, 3 files total) and do not use any other tools. "
            "Using the full image together with both chosen local views, answer the visual question below in the exact JSON format required."
        )

    return (
        "[System Instruction]\n"
        f"{system_prompt}\n\n"
        f"{obs_block}\n\n"
        "[Question]\n"
        f"{question_prompt}"
    )
