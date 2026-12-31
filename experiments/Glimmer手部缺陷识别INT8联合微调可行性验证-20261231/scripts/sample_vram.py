"""Observe only the selected single_30b.py PID via NVML, outside of PyTorch."""

import argparse
import json
from pathlib import Path
import time
import pynvml as nv

INTERVAL = 0.1


def observe(pid, gpu):
    proc = Path("/proc") / str(pid)
    if b"scripts/single_30b.py" not in (proc / "cmdline").read_bytes().split(b"\0"):
        raise ValueError("expected a running single_30b.py process")
    birth = proc.stat().st_ino
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(gpu)
        total = nv.nvmlDeviceGetMemoryInfo(handle).total
        samples = peak = 0
        while proc.exists():
            try:
                if proc.stat().st_ino != birth or not (proc / "cmdline").read_bytes():
                    break
            except FileNotFoundError:
                break
            for row in nv.nvmlDeviceGetComputeRunningProcesses(handle):
                if row.pid == pid and row.usedGpuMemory is not None:
                    if not 0 <= row.usedGpuMemory <= total:
                        raise RuntimeError("NVML memory accounting unavailable")
                    samples += 1
                    peak = max(peak, row.usedGpuMemory)
            time.sleep(INTERVAL)
        if samples == 0:
            raise ValueError("no GPU samples")
        return dict(
            pid=pid,
            visible_device=gpu,
            interval_s=INTERVAL,
            samples=samples,
            peak_process_bytes=peak,
            device_bytes=total,
        )
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("gpu")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stats = observe(args.pid, args.gpu)
    with args.out.open("x") as f:
        json.dump(stats, f, indent=2)
    print(stats)
