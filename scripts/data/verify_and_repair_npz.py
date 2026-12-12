#!/usr/bin/env python3
import argparse
import numpy as np
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("dir", type=Path)
ap.add_argument("--keys", nargs="*", default=[])
ap.add_argument("--delete", action="store_true")
ap.add_argument("--meta-suffix", default="_meta.json")
a = ap.parse_args()

files = list(a.dir.glob("*.npz"))
bad = []
for p in files:
    try:
        with np.load(p) as z:
            for k in a.keys:
                _ = z[k]
    except Exception:
        bad.append(p)
print("checked=%d bad=%d" % (len(files), len(bad)))
if a.delete:
    for p in bad:
        p.unlink()
        m = p.with_name(p.stem + a.meta_suffix)
        if m.exists():
            m.unlink()
    print("deleted:", len(bad))
