"""Immutable face/hand collections. Keep the original evidence independent of each update."""
from pathlib import Path
import hashlib
import json
import os
import torch

from .config import sha256_json, assert_no_secrets
from .sampler import Rollout
from .flow_sde import TokenReplay

MARKER = "bank.commit.json"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    assert_no_secrets(value, context="face_hand_bank")
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode()
    with Path(path).open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(Path(path).read_bytes())


def inventory(root):
    files = {}
    for f in sorted(root.rglob("*")):
        if f.is_symlink():
            raise ValueError("Rollout bank cannot contain symlinks")
        if f.is_file() and f != root / MARKER:
            files[f.relative_to(root).as_posix()] = digest(f)
    return files


def seal(root, binding, *, status):
    if status not in ("skipped","eligible","error"):
        raise ValueError("Invalid bank status")
    files = inventory(root)
    if status == "eligible":
        required = {"credit.json","credit.pt","advantage.pt","private/candidate_mapping.json",
                    "judge_results/response_validated.json","judge_results/metrics.json",
                    "judge_workspace/face_roi_board.png","judge_workspace/hand_roi_board.png"}
        required.update(f"{i:04d}/{name}" for i in range(8)
                        for name in ("trajectory.pt","rollout.json","masks.pt","image.png"))
        if not required.issubset(files):
            raise ValueError(f"Incomplete rollout: {sorted(required-set(files))}")
        metrics = read(root/"judge_results/metrics.json")
        if (metrics.get("status")!="ok" or metrics.get("required_files_read_count")!=20
                or metrics.get("required_files_expected_count")!=20):
            raise ValueError("Incomplete judge image audit")
    record = dict(schema="face_hand_bank_v1",binding=binding,status=status,files=files)
    record["sha256"] = sha256_json(record)
    write(root/MARKER, record)
    return record


def verify(root, expected, *, training=True):
    root = Path(root)
    record = read(root/MARKER)
    if (record.pop("sha256") != expected or sha256_json(record)!=expected
            or record["schema"]!="face_hand_bank_v1" or record["files"]!=inventory(root)):
        raise ValueError("Rollout bank SHA mismatch")
    if training and record["status"]!="eligible":
        raise ValueError("Unapproved bank entry")
    return record


def index(bank):
    """Reconstruct the index from committed objects, including skips after an interrupted run."""
    for path in sorted(Path(bank).rglob(MARKER)):
        record = read(path)
        yield dict(path=str(path.parent), sha256=record["sha256"],status=record["status"],
                   binding=record["binding"])


def restore_batch(directory, expected, condition, binding):
    from .spatial_rl import SpatialBatch
    record = verify(directory,expected)
    if record["binding"] != binding:
        raise ValueError("Bank policy, source, sampling or judge signature changed")
    condition.verify_identity()
    condition.verify_frozen()
    meta = read(directory/"credit.json")
    if (meta["condition_sha256"] != condition.condition_sha256
            or meta["policy_version"] != binding["policy"] or meta["steps"]!=40):
        raise ValueError("Bank replay condition mismatch")
    rows = []
    for i in range(8):
        p = directory / f"{i:04d}"
        row = read(p/"rollout.json")
        if (row["condition"]["condition_sha256"]!=condition.condition_sha256
                or row["policy_version"]!=binding["policy"] or row["seed"]!=binding["seed"]+i
                or row["schedule"]["sde_steps"]!=binding["sde"] or len(row["schedule"]["timesteps"])!=40
                or row["trajectory"]["sha256"] != record["files"][f"{i:04d}/trajectory.pt"]):
            raise ValueError("Candidate replay binding mismatch")
        tr = torch.load(p/"trajectory.pt",map_location="cpu",weights_only=True)
        replay = tuple(TokenReplay(**item) for item in tr["replay"])
        if [a.step_index for a in replay]!=binding["sde"]:
            raise ValueError("Unexpected replay indices")
        rows.append(Rollout(row["seed"],row["initial_noise_sha256"],tr["final_latent"],replay,(),
                            condition.condition_sha256,binding["policy"],row["noise_level"],row["schedule"]))
    tensors = torch.load(directory/"credit.pt",map_location="cpu",weights_only=True)
    batch = SpatialBatch(condition,rows,tensors["masks"],torch.tensor(meta["advantage"]),
                         region_ids=tuple(meta["region_ids"]),severe_regions=tensors["severe_regions"],
                         severe_tokens=tensors["severe_tokens"],anatomy=meta["anatomy"])
    return batch
