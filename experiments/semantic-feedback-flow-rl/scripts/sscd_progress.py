"""Read completed SSCD study groups without creating or approving Teacher evidence."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
from statistics import median


def summarize(root):
    selection = json.loads((root / "selection.json").read_bytes())["rows"]
    summaries = defaultdict(list)
    seen = set()
    completed = actionable = 0
    for folder in sorted(root.glob("group-*")):
        path = folder / "study.json"
        if not path.is_file():
            continue
        item = json.loads(path.read_bytes())
        if item["group_id"] != selection[int(folder.name.split("-")[-1])][1]:
            raise ValueError("Unexpected condition in study")
        completed += 1
        cases = item["cases"]
        if not cases:
            continue
        first = cases["velocity-middle"]
        key = first["condition_key"]
        if key in seen or len(cases) != 12 or any(c["binding"] != first["binding"] for c in cases.values()):
            raise ValueError("Duplicate condition or incomplete paired sweep")
        seen.add(key)
        actionable += 1
        for arm in ("A0", "A1", "A5", "corrector"):
            summaries[arm].append(first["arms"][arm]["gate"])
        for arm, case in cases.items():
            summaries[arm].append(case["arms"]["intervention"]["gate"])
    arms = {}
    for name, gates in summaries.items():
        gains = [g["target"]["delta"] for g in gates if g["target"]["comparable"]]
        reasons = Counter(reason for g in gates for reason in set(g["reasons"]))
        arms[name] = {"passed": sum(g["passed"] for g in gates), "comparable": len(gains),
                      "median_gain": median(gains) if gains else None,
                      "degraded": sum(g["degraded"] for g in gates), "reasons": dict(reasons)}
    return {"diagnostic_only": True, "planned": len(selection), "completed": completed, "actionable": actionable,
            "missing_target_comparisons": [name for name, arm in arms.items() if arm["comparable"] < actionable],
            "arms": arms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    print(json.dumps(summarize(parser.parse_args().run), ensure_ascii=False, indent=2))
