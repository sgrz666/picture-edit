#!/usr/bin/env python3
"""Architecture-agnostic Native RL rollout/replay entry point (V6.2, V7, V9.1, V9.1.1)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == '__main__':
    from src.pose_control.qwen21_full.native_rl.cli import main

    main()
