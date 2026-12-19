"""Include a second partially observed pose, with a single shared weight load."""
from pathlib import Path
import sys

import split_global as sweep
import torch


if __name__ == "__main__":
    sweep.check(torch.cuda.mem_get_info()[0] >= 36 * 1024**3, "insufficient GPU headroom")
    sweep.ARMS.update({"without-body": (0,1,1), "weak-body": (.25,1,1)})
    sweep.main(Path(sys.argv[1]), ["heart"])
