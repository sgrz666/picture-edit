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
        yield dict(path=str(path.parent), sha256=record["sha256"], status=record["status"],
                   binding=record["binding"])


def rebuild_index(bank, index_path=None):
    """Atomically rebuild index.jsonl from verified bank.commit.json files, ignoring partial dirs."""
    bank = Path(bank)
    rows = []
    for entry in index(bank):
        parent = Path(entry["path"])
        verify(parent, entry["sha256"], training=False)
        rows.append(entry)
    if index_path is not None:
        index_path = Path(index_path)
        lock_path = index_path.with_suffix(".lock")
        with lock_path.open("a+b") as lfh:
            try:
                import fcntl
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                locked = True
            except ImportError:
                locked = False
            try:
                tmp = index_path.with_name(f"{index_path.name}.{os.getpid()}.tmp")
                with tmp.open("wb") as f:
                    for row in rows:
                        assert_no_secrets(row, context="rollout_bank_index")
                        f.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, index_path)
            finally:
                if locked:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    return rows


def save_derived_reward(derived_dir, *, bank_sha, reward_signature, payload):
    """Write a derived reward version outside the sealed raw rollout object."""
    derived_dir = Path(derived_dir)
    derived_dir.mkdir(parents=True, exist_ok=False)
    record = {
        "schema": "face_hand_derived_reward_v1",
        "bank_sha256": bank_sha,
        "reward_signature": reward_signature,
        "payload": payload,
    }
    record["sha256"] = sha256_json(record)
    write(derived_dir / "derived_reward.json", record)
    return record


def verify_derived_reward(derived_dir, expected_sha, *, bank_sha=None, reward_signature=None):
    record = read(Path(derived_dir) / "derived_reward.json")
    stored = record.pop("sha256", None)
    if stored != expected_sha or sha256_json(record) != expected_sha or record.get("schema") != "face_hand_derived_reward_v1":
        raise ValueError("Derived reward SHA mismatch")
    if bank_sha is not None and record.get("bank_sha256") != bank_sha:
        raise ValueError("Derived reward bank_sha256 mismatch")
    if reward_signature is not None and record.get("reward_signature") != reward_signature:
        raise ValueError("Derived reward signature mismatch")
    return {**record, "sha256": stored}


def restore_batch(directory, expected, condition, binding, *, check_pending_reviews=True):
    from .spatial_rl import SpatialBatch
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError("Rollout bank directory cannot be a symlink")
    record = verify(directory, expected)
    if record["binding"] != binding:
        raise ValueError("Bank policy, source, sampling or judge signature changed")
    condition.verify_identity()
    condition.verify_frozen()
    meta = read(directory / "credit.json")
    if (meta["condition_sha256"] != condition.condition_sha256
            or meta["policy_version"] != binding["policy"] or meta["steps"] != 40):
        raise ValueError("Bank replay condition mismatch")
    if binding.get("protocol") and (meta.get("group_reward") or {}).get("protocol") not in (None, binding["protocol"]):
        raise ValueError("Bank judge protocol mismatch")
    if binding.get("hw") and list(meta.get("hw", ())) != list(binding["hw"]):
        raise ValueError("Bank canvas hw mismatch")
    pending = 0
    vis_path = directory / "visibility_review.json"
    if vis_path.is_file():
        vis = read(vis_path)
        pending = len(vis.get("pending") or ())
        if check_pending_reviews and pending > 0 and binding.get("require_zero_pending_reviews"):
            raise ValueError(f"Unresolved pending visibility reviews: {pending}")
    mapping = read(directory / "private/candidate_mapping.json")["mapping"]
    by_true = {entry["true_index"]: entry for entry in mapping.values()}
    if len(by_true) != 8:
        raise ValueError("Incomplete anonymous candidate mapping in bank")
    rows = []
    for i in range(8):
        p = directory / f"{i:04d}"
        row = read(p / "rollout.json")
        if (row["condition"]["condition_sha256"] != condition.condition_sha256
                or row["policy_version"] != binding["policy"] or row["seed"] != binding["seed"] + i
                or row["schedule"]["sde_steps"] != binding["sde"] or len(row["schedule"]["timesteps"]) != 40
                or row["trajectory"]["sha256"] != record["files"][f"{i:04d}/trajectory.pt"]):
            raise ValueError("Candidate replay binding mismatch")
        if by_true[i]["candidate_dir"] != f"{i:04d}":
            raise ValueError(f"Candidate directory mismatch in mapping for index {i}")
        if "seed" in by_true[i] and int(by_true[i]["seed"]) != binding["seed"] + i:
            raise ValueError(f"Candidate seed mismatch in mapping for index {i}")
        if "asset_sha256" in by_true[i] and "image" in row:
            from .output_image import rollout_canvas_asset
            canvas_asset = rollout_canvas_asset(row)
            canvas_rel = f"{i:04d}/{canvas_asset['path']}"
            if canvas_rel in record["files"] and by_true[i]["asset_sha256"] != record["files"][canvas_rel]:
                raise ValueError(f"Candidate image SHA256 mismatch in mapping for index {i}")
        tr = torch.load(p / "trajectory.pt", map_location="cpu", weights_only=True)
        replay = tuple(TokenReplay(**item) for item in tr["replay"])
        if [a.step_index for a in replay] != binding["sde"]:
            raise ValueError("Unexpected replay indices")
        rows.append(Rollout(row["seed"], row["initial_noise_sha256"], tr["final_latent"], replay, (),
                            condition.condition_sha256, binding["policy"], row["noise_level"], row["schedule"]))
    tensors = torch.load(directory / "credit.pt", map_location="cpu", weights_only=True)
    if tensors["masks"].shape[0] != 8 or len(meta["advantage"]) != 8:
        raise ValueError("Bank credit tensor batch size mismatch")
    batch = SpatialBatch(condition, rows, tensors["masks"], torch.tensor(meta["advantage"]),
                         region_ids=tuple(meta["region_ids"]), severe_regions=tensors["severe_regions"],
                         severe_tokens=tensors["severe_tokens"], anatomy=meta["anatomy"],
                         pending_reviews=pending)
    return batch
