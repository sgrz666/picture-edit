"""Verify and combine Phase 1 (D1-D5) and Phase 2 (D6 same-latent) metrics."""
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ARMS_D = ["base", "full", "weak-body", "body-raw", "body-match", "global-match",
          "early-match", "late-match"]
ARMS_D6 = ["same-latent-match", "same-latent-global-match"]
ALL_ARMS = [*ARMS_D, *ARMS_D6]
CASES = {"open": "b", "overlap": "b", "heart": "d", "table": "a", "grass": "a"}
FIELDS = ["bg", "pose", "appearance", "identity", "binding", "hands", "gesture", "count", "mae"]
SHA = "45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b"


def read(path: Path):
    return json.loads(path.read_bytes())


def avg(rows):
    return {
        k: statistics.mean(r[k] for r in rows if r[k] is not None)
        for k in FIELDS
        if any(r[k] is not None for r in rows)
    }


def review(d_root: Path, d6_root: Path):
    old = d_root.parent / "split-global-20261219T1100Z"
    assert read(d_root / "appearance/bind.json")["appearance"] == read(old / "appearance/bind.json")["appearance"]
    assert read(d6_root / "appearance/bind.json")["appearance"] == read(old / "appearance/bind.json")["appearance"]
    rows = []
    d6_diagnostics = {}
    for case, shard in CASES.items():
        d_folder, = [p for p in d_root.glob("*/" + case) if p.parent.name != "appearance" and (p / "late-match.json").is_file()]
        d6_folder, = [p for p in d6_root.glob("*/" + case) if p.parent.name != "appearance" and (p / "same-latent-global-match.json").is_file()]
        prev = old / shard / case
        target = read(prev / "target.json")
        assert target == read(d_folder / "target.json") == read(d6_folder / "target.json")
        baseline = np.asarray(Image.open(d_folder / "full.png"), dtype=float)
        d6_baseline = np.asarray(Image.open(d6_folder / "full.png"), dtype=float)
        grid = read(d_folder / "base.trace.json")["times"]
        noise = read(prev / "base.json")["noise"]
        assert read(d6_folder / "base.trace.json")["times"] == grid
        for arm in ARMS_D6:
            trace = read(d6_folder / (arm + ".trace.json"))
            assert trace["times"] == grid and trace["noise"] == noise
            assert trace["clean_steps"] == 40
            assert trace["step0_q_max"] < 1e-4 and trace["step0_h_max"] < 1e-4
            expected_rep = dict(body=1280) if arm == "same-latent-match" else dict(body=1280, interaction=240, poselink=240)
            assert trace["replace"] == expected_rep
            assert len(trace["rows"]) == 1760
            for step, layer, branch, b, raw, y, matched in trace["rows"]:
                expected = arm == "same-latent-global-match" or branch == "body"
                assert matched == expected and abs(y - (b if matched else raw)) <= 1e-5 * max(y, 1e-8)
            cell = read(d6_folder / (arm + ".json"))
            assert cell["gains"] == [1, 1, 1]
            assert cell["condition"] == target["condition"]["sha256"] and cell["noise"] == noise and cell["seed"] == 42
            pic = d6_folder / (arm + ".png")
            app = read(d6_root / "appearance" / case / (arm + ".json"))
            sha = hashlib.sha256(pic.read_bytes()).hexdigest()
            assert sha == cell["sha256"] == app["sha256"]
            r, d = cell["rewards"], cell["detail"]
            assert d["background_reference"] == "source_a"
            rows.append(dict(
                case=case,
                arm=arm,
                bg=d.get("source_background_l1"),
                pose=r["pose"],
                appearance=app["score"],
                identity=r.get("identity"),
                binding=r.get("binding"),
                hands=r.get("hands"),
                gesture=d.get("hands_gesture"),
                count=r["person_count"],
                mae=float(abs(np.asarray(Image.open(pic), dtype=float) - d6_baseline).mean() / 255),
                mae_vs_own_b=float(abs(np.asarray(Image.open(pic), dtype=float) - d6_baseline).mean() / 255),
                mae_vs_d_b=float(abs(np.asarray(Image.open(pic), dtype=float) - baseline).mean() / 255),
                query=trace["relative_query_difference"],
                step0_q_max=trace["step0_q_max"],
                step0_h_max=trace["step0_h_max"],
                sha256=sha,
                pic=pic.relative_to(d6_root.parent).as_posix(),
            ))
            d6_diagnostics[f"{case}:{arm}"] = dict(
                relative_query_difference=trace["relative_query_difference"],
                step0_q_max=trace["step0_q_max"],
                step0_h_max=trace["step0_h_max"],
                step_query_diffs=trace["step_query_diffs"],
            )
        # Also record D6 full replay diff against D1-D5 full and historical full
        d6_full_mae_vs_d = float(abs(d6_baseline - baseline).mean() / 255)
        d6_diagnostics[f"{case}:full_replay_mae_vs_d1_d5"] = d6_full_mae_vs_d
        assert d6_full_mae_vs_d <= 0.035

    # Merge D1-D5 rows from Phase 1 summary.json
    d_summary = read(d_root / "summary.json")
    merged = []
    for r in d_summary["rows"]:
        merged.append({**r, "mae_vs_own_b": r["mae"], "mae_vs_d_b": r["mae"]})
    merged.extend(rows)

    result = dict(rows=merged, d6_diagnostics=d6_diagnostics)
    for key, subset in (("all", merged), ("val", [r for r in merged if r["case"] != "grass"])):
        result[key] = {a: avg([r for r in subset if r["arm"] == a]) for a in ALL_ARMS}

    out_csv = d6_root / "combined_results.csv"
    out_json = d6_root / "combined_summary.json"
    with out_csv.open("x", newline="", encoding="utf-8-sig") as f:
        fields = ["case", "arm", *FIELDS, "mae_vs_own_b", "mae_vs_d_b", "query", "sha256", "pic"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)
    out_json.open("x", encoding="utf8").write(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    print("=== VAL (4 scenes) ===")
    print(json.dumps(result["val"], indent=2))
    print("=== ALL (5 scenes) ===")
    print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O for evidence checks")
    review(Path(sys.argv[1]), Path(sys.argv[2]))
