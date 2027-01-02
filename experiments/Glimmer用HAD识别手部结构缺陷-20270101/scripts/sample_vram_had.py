"""Observe only the selected train_had.py PID via NVML, outside of PyTorch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

INTERVAL = 0.1
EXPECTED_SCRIPT_NAME = b"train_had.py"


def verify_cmdline_matches(cmdline_bytes: bytes, expected_name: bytes = EXPECTED_SCRIPT_NAME) -> bool:
    tokens = [tok for tok in cmdline_bytes.split(b"\0") if tok]
    return any(tok == expected_name or tok.endswith(b"/" + expected_name) or tok.endswith(b"\\" + expected_name) for tok in tokens)


def observe(pid: int, gpu_uuid: str) -> dict:
    import pynvml as nv

    proc = Path("/proc") / str(pid)
    if not verify_cmdline_matches((proc / "cmdline").read_bytes()):
        raise ValueError("expected a running train_had.py process")
    birth = proc.stat().st_ino
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(gpu_uuid)
        total = nv.nvmlDeviceGetMemoryInfo(handle).total
        samples = 0
        peak = 0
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
        return {
            "pid": pid,
            "visible_device": gpu_uuid,
            "interval_s": INTERVAL,
            "samples": samples,
            "peak_process_bytes": peak,
            "peak_process_gib": round(peak / (1024**3), 3),
            "device_bytes": total,
        }
    finally:
        nv.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("gpu_uuid")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stats = observe(args.pid, args.gpu_uuid)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(stats, stream, indent=2)
        stream.write("\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
