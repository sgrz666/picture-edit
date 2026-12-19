"""Confirm the Body effect while retaining full PoseLink and Interaction."""
import sys
from pathlib import Path

import torch
import split_global as sweep


if __name__ == "__main__":
    sweep.check(torch.cuda.mem_get_info()[0] >= 34 * 1024**3, "insufficient GPU headroom")
    sweep.ARMS = {"without-body": (0,1,1), "weak-body": (.25,1,1)}
    sweep.main(Path(sys.argv[1]),sys.argv[2:])
