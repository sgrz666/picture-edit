"""Read archived U100 runs only. Keep each validation pair and person slot fixed."""
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "output"
BASE = ROOT / "split-global-20261219T1100Z"
FACE = ROOT / "face-audit-20261219T1243Z"
LORA = ROOT / "mayradai-20261219T1346Z"
PARENT = "45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b"
QWEN = "ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5"
CASES = {"heart": "a", "open": "b", "overlap": "b", "table": "a"}
GAINS = {"base": None, "repeat": [1, 1], "face-half": [1, 0.5], "face-off": [1, 0]}
SCALES = {"plain": [0, 0], "quality": [1, 0], "both": [1, 0.6]}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect():
    rows = {}
    conditions, noises = {}, {}
    evaluators = read(FACE / "a/lock.json")["evaluators"]
    if read(FACE / "landmarks/lock.json") != read(LORA / "landmarks/lock.json"):
        raise ValueError("SCRFD/w600k locks differ across runs")
    for case, shard in CASES.items():
        for folder, arms, seed in [
            (BASE / ("d" if case == "heart" else shard), ["base"], 42),
            (FACE / shard, ["repeat", "face-half", "face-off"], 42),
            (FACE / "confirm", ["repeat", "face-off"], 43),
            (LORA / shard, ["plain-f1", "both-f1", "plain-f0", "quality-f0", "both-f0"], 42),
        ]:
            if seed == 42:
                lock = read(folder / "lock.json")
                if (
                    lock["parent"], lock["policy"]["qwen_base_sha256"], lock["evaluators"],
                    lock["pose_backend"], lock["threshold"], lock["steps"], lock["sampler"],
                    lock["slots"],
                ) != (
                    PARENT, QWEN, evaluators, "sdpose", 0.30, 40, "ODE", "geometry134"
                ):
                    raise ValueError(f"Unexpected run metadata in {folder}")
            for arm in arms:
                path = folder / case / arm
                data = read(path.with_suffix(".json"))
                if folder.parent == LORA:
                    name, face = arm.split("-f")
                    if data["scales"] != SCALES[name] or data["face"] != int(face):
                        raise ValueError(f"Wrong LoRA scales or FaceID gain at {path}")
                elif seed == 42 and data["gains"] != GAINS[arm]:
                    raise ValueError(f"Wrong gains at {path}")
                key = arm if seed == 42 else arm + "43"
                lm_root = LORA if folder.parent == LORA else FACE
                lm = read(lm_root / "landmarks" / case / (key + ".json"))
                digest = hashlib.sha256(path.with_suffix(".png").read_bytes()).hexdigest()
                if not (data["sha256"] == lm["sha256"] == digest and data["seed"] == seed
                        and data["arm"] == arm and (seed == 42 or data["parent"] == PARENT)
                        and data["condition"] == conditions.setdefault(case, data["condition"])
                        and data["noise"] == noises.setdefault((case, seed), data["noise"])):
                    raise ValueError(f"Archive mismatch at {path}")
                faces, detail = lm["rows"], data["detail"]
                if (len(faces) != 2 or len(detail["id_cosine"]) != 2
                        or any(None in (f["score"], f["cross"], f["nme"]) for f in faces)):
                    raise ValueError(f"Expected two complete w600k and NME slots at {path}")
                rows.setdefault(key, {})[case] = {
                    "w": [f["score"] for f in faces], "nme": [f["nme"] for f in faces],
                    "margin": [f["score"] - f["cross"] for f in faces],
                    "glint": detail["id_cosine"], "pose": data["rewards"]["pose"],
                    "bg": detail["source_background_l1"], "two": detail["two_person_detected"],
                    "detections": detail["detections"],
                }
    return rows


def report(rows):
    print("arm | w600k | mean of pair minima | margin | NME | pose | BG L1 | two people")
    for key, group in rows.items():
        pair = list(group.values())
        values = [mean(mean(r["w"]) for r in pair), mean(min(r["w"]) for r in pair),
                  mean(mean(r["margin"]) for r in pair), mean(mean(r["nme"]) for r in pair),
                  mean(r["pose"] for r in pair), mean(r["bg"] for r in pair)]
        print(key, *(f"{v:.4f}" for v in values), sum(r["two"] for r in pair))
        for case, r in group.items():
            if not r["two"]:
                print("  count warning", case, r["detections"], "pose", round(r["pose"], 4))
    for new, old in [("face-off", "repeat"), ("face-off43", "repeat43"),
                     ("both-f0", "plain-f0"), ("both-f0", "base"),
                     ("both-f0", "both-f1"), ("both-f0", "quality-f0")]:
        print(f"\n{new} minus {old}")
        joint = wins = pair_wins = 0
        glint = []
        for case in CASES:
            a, b = rows[new][case], rows[old][case]
            pair_wins += min(a["w"]) > min(b["w"])
            dw = [x-y for x, y in zip(a["w"], b["w"])]
            dn = [x-y for x, y in zip(a["nme"], b["nme"])]
            glint.extend(x-y for x, y in zip(a["glint"], b["glint"]) if None not in (x, y))
            joint += sum(w > 0 and n <= 0 for w, n in zip(dw, dn))
            wins += sum(w > 0 for w in dw)
            print(case, "delta w600k / NME by slot", *(f"{w:+.4f}/{n:+.4f}" for w, n in zip(dw, dn)))
        print(f"w600k up {wins}/8, also NME no worse {joint}/8, pair minimum up {pair_wins}/4, "
              f"paired Glint {mean(glint):+.4f} n={len(glint)}")


if __name__ == "__main__":
    report(collect())
