"""Verify the pinned single_2ref archive without modifying it."""

from pathlib import Path
from hashlib import sha256
import json
import os
from functools import lru_cache

ROOT = Path("/data/shangguanrz")
DATA = Path(os.environ.get("QWEN_NATIVE_DATA", ROOT / "pic-edit-experiments/one/单人原图分辨率人脸训练缓存/data"))
MODEL = ROOT / "pic-edit-models/Qwen-Image-2.1"
BASE = "ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5"
EVAL = ROOT / "pic-edit-models/repo-models"
ARC = EVAL / "face_eval/identity_encoder.ts"
ANTELOPE = EVAL / "antelopev2"
W600 = ROOT / "models/insightface/models/buffalo_l/w600k_r50.onnx"
PINS = {
    ARC: "75a5b7c0f76f999c7d11a1575f71d3a9da8ff97ec6574d0288a866086598771e",
    W600: "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    ANTELOPE / "glintr100.onnx": "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
    ANTELOPE / "scrfd_10g_bnkps.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
}


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def rows(split):
    return [json.loads(s) for s in (DATA / (split + ".jsonl")).read_text().splitlines() if s.strip()]


def verify_pins():
    # Seal all split hashes at cache creation, then bind the audit to the training run.
    lock = read(DATA / "native_files.json")
    require(lock["policy"] == "native_pad" and set(lock["files"]) == {
        "frame_faceid_index.json", "train_full.jsonl", "val_40.jsonl", "test_64.jsonl"
    }, "Expected a native_pad archive. Rebuild all splits.")
    for name, value in lock["files"].items():
        PINS[DATA/name] = value
    for path, expected in PINS.items():
        require(digest(path) == expected, path)


@lru_cache(maxsize=80000)
def check(path, expected):
    require(digest(path) == expected, path)


def verify(ref):
    check(ref["path"], ref["sha256"])
    return Path(ref["path"])


def audit(row):
    key = row["pair_id"]
    v4 = read(verify(row["v4_manifest"]))
    cond = read(verify(row["qwen_condition"]))
    require(key == v4["pair_id"] == cond["pair_id"] and cond["profile"] == "single_2ref", key)
    require(cond["images"][0]["file"]["sha256"] == v4["source_rgb"]["sha256"], key)
    from src.data.canvas_contract import CanvasSpec
    for image in cond["images"]:
        canvas = CanvasSpec.from_record(image["canvas"])
        require(canvas.resized_hw == canvas.original_hw and canvas.policy == "native_pad", key)
    verify(row["faceid_cache"])
    verify(row["qwen_cache"])
    verify(v4["local"])
    for tag in ("source_rgb", "target_rgb"):
        verify(v4[tag])
    return v4, cond


def run(out):
    import concurrent.futures
    from collections import Counter

    verify_pins()
    frames = read(DATA / "frame_faceid_index.json")
    splits = {s: rows(s) for s in ("train_full", "val_40", "test_64")}
    seen, result = set(), {}
    for split, group in splits.items():
        notes = {r["note_id"] for r in group}
        require(not notes.intersection(seen), "note overlap")
        seen.update(notes)
        require(len({r["pair_id"] for r in group}) == len(group), "duplicate pair")
        counter = Counter()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for row, (v, cond) in zip(group, pool.map(audit, group)):
                for tag in ("source_rgb", "target_rgb"):
                    ref = v[tag]
                    entry = frames.get(Path(ref["path"]).stem)
                    if (
                        entry
                        and entry.get("valid")
                        and entry["rgb_sha256"] == ref["sha256"]
                        and entry["landmarks5"]
                    ):
                        counter[tag] += 1
                counter[str(cond.get("target_pose_backend"))] += 1
        result[split] = dict(pairs=len(group), notes=len(notes), coverage=dict(counter))
        print(split, result[split], flush=True)
    require(
        result["train_full"]["coverage"].get("target_rgb") == len(splits["train_full"]), "target metadata"
    )
    write(out, dict(splits=result, pins={str(k): v for k, v in PINS.items()}))


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
