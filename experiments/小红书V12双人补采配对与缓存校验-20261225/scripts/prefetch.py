"""在空闲设备上从末尾预计算慢分片。主进程保持唯一验收权，不改进度文件。"""
from pathlib import Path
import argparse
import os
import sys
import time
import cv2
import torch
import numpy as np
import cache_binding
import features
from inventory import BASE, load, sha, signature, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    args = p.parse_args()
    root = BASE / "output" / args.run
    sys.path[:0] = [str(features.REPO), str(BASE / "source")]
    from src.evaluation import sdpose
    import two_man_pair_mine as m
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if torch.cuda.mem_get_info()[0] < 21 * 2**30:
        raise RuntimeError("insufficient GPU memory")
    tag = signature(features.identity(sdpose))
    if signature(load(root / f"models-{args.rank}.json")) != tag:
        raise RuntimeError("not the same model")
    runtime = cache_binding.setup_models(m.PM, m.B)
    d = root / f"prefetch-{args.rank}"
    d.mkdir()
    save(d/"source.json", dict(model=tag, helper=sha(Path(__file__)),
                               init=sha(Path(cache_binding.__file__))))
    rows = load(BASE / "data/v12.json")["images"]
    subset = list({r["sha"]: r for r in rows}.values())[args.rank::args.world]
    cache = BASE / "data/cache" / tag
    start = time.monotonic()
    with (d / "log.jsonl").open("x") as log:
        for i in reversed(range(len(subset))):
            # 至少留 10 个样本给主分片。链接发布前再次检查，绝不覆盖正在计算的结果。
            def near_front():
                return any((cache/(subset[k]["sha"]+".npz")).is_file() for k in range(max(0, i-10), i+1))
            if near_front():
                break
            row = subset[i]
            key = row["sha"]
            tmp = d / (key + ".npz")
            result = features.extract(row, sdpose, runtime, m)
            with tmp.open("xb") as f:
                np.savez_compressed(f, model_sha=tag, image_sha=key, **result)
            features.read_feature(tmp, key, tag)
            if near_front():
                break
            os.link(tmp, cache / tmp.name)
            print('"' + key + '"', file=log, flush=True)
            if i % 10 == 0:
                print(i, time.monotonic()-start, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
