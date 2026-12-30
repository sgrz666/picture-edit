"""Does a worse hand get a lower expected score for the same task and anatomical slot?"""

import argparse
from pathlib import Path

from freeze import require, save
from metrics import read_rows


def relative_order(rows, truth, score):
    out = dict(correct=0, reversed=0, tied=0, unavailable=0)
    for pos in rows:
        if pos[truth] is not True:
            continue
        for neg in rows:
            if neg[truth] is not False or neg["slot"] != pos["slot"]:
                continue
            if neg["id"].split("/")[0] != pos["id"].split("/")[0]:
                continue
            a, b = pos[score], neg[score]
            if a is None or b is None:
                out["unavailable"] += 1
            elif float(a) < float(b):
                out["correct"] += 1
            elif float(a) == float(b):
                out["tied"] += 1
            else:
                out["reversed"] += 1
    return out


def evaluate(rows):
    paired = [r for r in rows if r["severe"] is not None]
    require(
        len(paired) == len({(r["id"], r["slot"]) for r in paired}) == 160,
        "paired records",
    )
    return {
        truth: {
            code: relative_order(paired, truth, code + "_score")
            for code in ("gg", "qg", "gs", "qs")
        }
        for truth in ("severe", "gap")
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, evaluate(read_rows(args.csv)))
