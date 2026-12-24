#!/usr/bin/env python3
"""Black-box contract & integrity tests for 2026-12-24 XHS visual review & sync."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEW_SCRIPTS_DIR = REPO_ROOT / "docs" / "xhs-pair-visual-review-20261224" / "scripts"
SYNC_SCRIPT_PATH = REPO_ROOT / "scripts" / "data" / "sync_xhs_review_20261224.py"


def _load_module(name: str, path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Module under test not found: {path}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(content, encoding="utf-8")
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_rgb_jpeg(path: Path, size: tuple[int, int] = (320, 480), color: tuple[int, int, int] = (180, 90, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG", quality=90)
    return path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_valid_dataset(
    root: Path,
    pairs: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    *,
    with_rl_splits: bool = False,
    legacy_pair_dirs: tuple[str, ...] = (),
) -> Path:
    """Create a minimal schema-aligned dataset tree under `root`."""
    (root / "frames" / "images").mkdir(parents=True, exist_ok=True)
    (root / "pairs" / "pairs").mkdir(parents=True, exist_ok=True)

    for fr in frames:
        rgb = Path(fr["rgb_path"])
        if not rgb.exists():
            _make_rgb_jpeg(rgb, size=(64, 64))

    _write_jsonl(root / "pairs" / "pairs.jsonl", pairs)
    _write_jsonl(root / "frames" / "frames.jsonl", frames)

    rel_frames = []
    for fr in frames:
        rfr = dict(fr)
        try:
            rfr["rgb_path"] = str(Path(fr["rgb_path"]).relative_to(root)).replace("\\", "/")
        except ValueError:
            pass
        rel_frames.append(rfr)
    _write_jsonl(root / "frames" / "frames_relative.jsonl", rel_frames)

    geo_rows = []
    for p in pairs:
        gp = root / "geometry" / f"{p['pair_id']}.json"
        _write_json(gp, {"pair_id": p["pair_id"]})
        geo_rows.append({"pair_id": p["pair_id"], "geometry_path": str(gp)})
    _write_jsonl(root / "pairs" / "pairs_index_geometry.jsonl", geo_rows)
    _write_jsonl(root / "pairs" / "geometry_missing_frames.jsonl", [])

    manifest_pairs = [
        {"pair_id": p["pair_id"], "note": p.get("note_id", "n1"), "source_tag": p.get("source_tag", "src")}
        for p in pairs
    ]
    sources: dict[str, int] = {}
    for p in pairs:
        st = p.get("source_tag", "src")
        sources[st] = sources.get(st, 0) + 1

    _write_json(
        root / "pairs" / "pairs_manifest.json",
        {
            "total_pairs": len(pairs),
            "total_notes": len({p.get("note_id", "n1") for p in pairs}),
            "sources": sources,
            "photo_pairs": sum(1 for p in pairs if not p["pair_id"].startswith("vpair_")),
            "video_pairs": sum(1 for p in pairs if p["pair_id"].startswith("vpair_")),
            "pairs": manifest_pairs,
        },
    )
    _write_json(
        root / "pairs" / "summary.json",
        {
            "selected_pairs": len(pairs),
            "unique_frames": len(frames),
            "sources": sources,
            "photo_pairs": sum(1 for p in pairs if not p["pair_id"].startswith("vpair_")),
            "video_pairs": sum(1 for p in pairs if p["pair_id"].startswith("vpair_")),
            "total_notes": len({p.get("note_id", "n1") for p in pairs}),
            "frames_with_geometry": len(frames),
            "pairs_with_complete_geometry": len(pairs),
        },
    )

    if with_rl_splits:
        sft_rows = [p for p in pairs if p.get("is_sft")]
        rl_rows = [p for p in pairs if not p.get("is_sft")]
        _write_jsonl(root / "pairs" / "sft.jsonl", sft_rows)
        _write_jsonl(root / "pairs" / "rl_only.jsonl", rl_rows)
        _write_jsonl(root / "pairs" / "added_20261224.jsonl", [])
        _write_jsonl(root / "pairs" / "single_v1_approved.jsonl", [])

    for dname in legacy_pair_dirs:
        pdir = root / "pairs" / "pairs" / dname
        pdir.mkdir(parents=True, exist_ok=True)
        _make_rgb_jpeg(pdir / "a_001.jpg", size=(32, 32))
        _make_rgb_jpeg(pdir / "b_002.jpg", size=(32, 32))

    return root


# ---------------------------------------------------------------------------
# Case 4: aggregate_verdicts_20261224.py completeness & zero-review enforcement
# ---------------------------------------------------------------------------


def _build_pending_history_fixture(tmp_path: Path) -> dict[str, Any]:
    """Build synthetic 4-pair pending_history fixture (2 note, 1 cross, 1 non-queue)."""
    img_dir = tmp_path / "pending_frames"
    fallback_dir = tmp_path / "todelete" / "visual_review_pending_20261224"
    imgs = {}
    for name in ("f1a.jpg", "f1b.jpg", "f2b.jpg", "f3a.jpg", "f3b.jpg", "f4a.jpg", "f4b.jpg"):
        imgs[name] = _make_rgb_jpeg(img_dir / name, size=(120, 180))

    # Move f2b.jpg to fallback_dir to exercise fallback path resolution too
    fallback_dir.mkdir(parents=True, exist_ok=True)
    moved_f2b = fallback_dir / "f2b.jpg"
    moved_f2b.write_bytes(imgs["f2b.jpg"].read_bytes())
    imgs["f2b.jpg"].unlink()

    pairs_bak_rows = [
        {
            "pair_id": "pair_n1",
            "source_tag": "picv4_rl",
            "note_id": "note1",
            "target_note_id": "note1",
            "source_frame_id": "f1a",
            "target_frame_id": "f1b",
            "source_rgb_path": str(imgs["f1a.jpg"]),
            "target_rgb_path": str(imgs["f1b.jpg"]),
        },
        {
            "pair_id": "pair_n2",
            "source_tag": "picv4_rl",
            "note_id": "note1",
            "target_note_id": "note1",
            "source_frame_id": "f1a",
            "target_frame_id": "f2b",
            "source_rgb_path": str(imgs["f1a.jpg"]),
            "target_rgb_path": str(imgs["f2b.jpg"]),  # missing at primary, present in fallback
        },
        {
            "pair_id": "pair_cross",
            "source_tag": "picv4_rl",
            "note_id": "note2",
            "target_note_id": "note3",
            "source_frame_id": "f3a",
            "target_frame_id": "f3b",
            "source_rgb_path": str(imgs["f3a.jpg"]),
            "target_rgb_path": str(imgs["f3b.jpg"]),
        },
        {
            "pair_id": "pair_nonq",
            "source_tag": "picv5_rl",
            "note_id": "note4",
            "target_note_id": "note4",
            "source_frame_id": "f4a",
            "target_frame_id": "f4b",
            "source_rgb_path": str(imgs["f4a.jpg"]),
            "target_rgb_path": str(imgs["f4b.jpg"]),
        },
    ]
    queue = [
        {
            "sid": "ph_pair_n1",
            "pair_id": "pair_n1",
            "pa": str(imgs["f1a.jpg"]),
            "pb": str(imgs["f1b.jpg"]),
            "note": "note1",
        },
        {
            "sid": "ph_pair_n2",
            "pair_id": "pair_n2",
            "pa": str(imgs["f1a.jpg"]),
            "pb": str(imgs["f2b.jpg"]),
            "note": "note1",
        },
        {
            "sid": "ph_pair_cross",
            "pair_id": "pair_cross",
            "pa": str(imgs["f3a.jpg"]),
            "pb": str(imgs["f3b.jpg"]),
            "note": "note2",
            "target_note": "note3",
        },
    ]
    note_manifest = {
        "notes": [
            {
                "note_index": 0,
                "note_id": "note1",
                "pairs": [
                    {"pair_id": "pair_n1", "a_idx": 0, "b_idx": 1},
                    {"pair_id": "pair_n2", "a_idx": 0, "b_idx": 2},
                ],
            }
        ]
    }
    prior_bad_rows = [
        {"sid": "ph_pair_n2", "pair_id": "pair_n2", "reason": "false_positive_outfit_change"}
    ]
    r1_rows = [
        {"note_index": 0, "bad_frames": [], "review_frames": [], "reason": {}},
        {"type": "cross", "pair_id": "pair_cross", "verdict": "review", "reason": "check_pose"},
    ]
    r2_rows = [
        {"scope": "pending_history", "pair_id": "pair_n2", "verdict": "good", "reason": "same person outfit change"},
        {"scope": "pending_history", "pair_id": "pair_cross", "verdict": "bad", "reason": "person swap"},
        {"scope": "pending_history", "pair_id": "pair_nonq", "verdict": "good", "reason": "clean"},
    ]
    return {
        "fallback_dir": fallback_dir,
        "pairs_bak_rows": pairs_bak_rows,
        "queue": queue,
        "note_manifest": note_manifest,
        "prior_bad_rows": prior_bad_rows,
        "r1_rows": r1_rows,
        "r2_rows": r2_rows,
    }


def test_aggregate_pending_history_overturns_prior_bad_and_enforces_completeness(tmp_path: Path) -> None:
    agg = _load_module("aggregate_verdicts_20261224", REVIEW_SCRIPTS_DIR / "aggregate_verdicts_20261224.py")
    fx = _build_pending_history_fixture(tmp_path)

    final_rows, summary = agg.aggregate_pending_history_verdicts(
        pairs_bak_rows=fx["pairs_bak_rows"],
        queue=fx["queue"],
        note_manifest=fx["note_manifest"],
        r1_rows=fx["r1_rows"],
        r2_rows=fx["r2_rows"],
        prior_bad_rows=fx["prior_bad_rows"],
        expected_count=4,
    )
    assert len(final_rows) == 4
    assert summary["review"] == 0
    assert summary["good"] == 3
    assert summary["bad"] == 1
    assert summary["overturned_from_prior_bad_to_good"] == 1

    by_pid = {r["pair_id"]: r for r in final_rows}
    assert by_pid["pair_n1"]["verdict"] == "good"
    assert by_pid["pair_n2"]["verdict"] == "good"
    assert by_pid["pair_cross"]["verdict"] == "bad"
    assert by_pid["pair_nonq"]["verdict"] == "good"


@pytest.mark.parametrize(
    "mutation",
    ["missing_r1_note", "duplicate_r1_note", "missing_r2", "duplicate_r2", "review_in_r2", "count_mismatch"],
)
def test_aggregate_pending_history_rejects_incomplete_duplicate_or_review(
    tmp_path: Path, mutation: str
) -> None:
    agg = _load_module("aggregate_verdicts_20261224", REVIEW_SCRIPTS_DIR / "aggregate_verdicts_20261224.py")
    fx = _build_pending_history_fixture(tmp_path)

    r1_rows = list(fx["r1_rows"])
    r2_rows = list(fx["r2_rows"])
    expected_count = 4

    if mutation == "missing_r1_note":
        r1_rows = [r for r in r1_rows if "note_index" not in r]
    elif mutation == "duplicate_r1_note":
        r1_rows.append(dict(r1_rows[0]))
    elif mutation == "missing_r2":
        r2_rows = [r for r in r2_rows if r["pair_id"] != "pair_nonq"]
    elif mutation == "duplicate_r2":
        r2_rows.append(dict(r2_rows[0]))
    elif mutation == "review_in_r2":
        r2_rows[0] = {**r2_rows[0], "verdict": "review"}
    elif mutation == "count_mismatch":
        expected_count = 5

    with pytest.raises(ValueError):
        agg.aggregate_pending_history_verdicts(
            pairs_bak_rows=fx["pairs_bak_rows"],
            queue=fx["queue"],
            note_manifest=fx["note_manifest"],
            r1_rows=r1_rows,
            r2_rows=r2_rows,
            prior_bad_rows=fx["prior_bad_rows"],
            expected_count=expected_count,
        )


def test_aggregate_backlog_review_completeness_and_zero_review() -> None:
    agg = _load_module("aggregate_verdicts_20261224", REVIEW_SCRIPTS_DIR / "aggregate_verdicts_20261224.py")
    v11v12 = [
        {"sid": "v12_rl_p1", "pair_id": "p1", "batch": 12, "tier": "rl", "verdict": "review"},
        {"sid": "v11_sft_p2", "pair_id": "p2", "batch": 11, "tier": "sft", "verdict": "review"},
        {"sid": "v12_rl_p0", "pair_id": "p0", "batch": 12, "tier": "rl", "verdict": "good"},
    ]
    v5q = [
        {"sid": "v5_one_rl_p3", "pair_id": "p3", "batch": "v5", "tier": "v5_one", "set": "rl", "verdict": "review"},
    ]
    r2_good = [
        {"scope": "backlog_review", "sid": "v12_rl_p1", "pair_id": "p1", "verdict": "good", "reason": "ok"},
        {"scope": "backlog_review", "sid": "v11_sft_p2", "pair_id": "p2", "verdict": "bad", "reason": "cut"},
        {"scope": "backlog_review", "sid": "v5_one_rl_p3", "pair_id": "p3", "verdict": "good", "reason": "ok"},
    ]
    rows, summary = agg.aggregate_backlog_review_verdicts(
        v11v12, v5q, r2_good, expected_counts={"pic-v12": 1, "pic-v11": 1, "pic-v5": 1}
    )
    assert len(rows) == 3
    assert summary["review"] == 0
    assert summary["good"] == 2
    assert summary["bad"] == 1

    # Missing, duplicate, or "review" must raise ValueError
    with pytest.raises(ValueError):
        agg.aggregate_backlog_review_verdicts(
            v11v12, v5q, r2_good[:2], expected_counts={"pic-v12": 1, "pic-v11": 1, "pic-v5": 1}
        )
    with pytest.raises(ValueError):
        agg.aggregate_backlog_review_verdicts(
            v11v12, v5q, r2_good + [r2_good[0]], expected_counts={"pic-v12": 1, "pic-v11": 1, "pic-v5": 1}
        )
    r2_rev = list(r2_good)
    r2_rev[0] = {**r2_rev[0], "verdict": "review"}
    with pytest.raises(ValueError):
        agg.aggregate_backlog_review_verdicts(
            v11v12, v5q, r2_rev, expected_counts={"pic-v12": 1, "pic-v11": 1, "pic-v5": 1}
        )


# ---------------------------------------------------------------------------
# Case 5: prepare_review_20261224.py fallback path resolution & >=560px sheets
# ---------------------------------------------------------------------------


def test_prepare_review_fallback_resolution_and_min_560_ab_sheets(tmp_path: Path) -> None:
    prep = _load_module("prepare_review_20261224", REVIEW_SCRIPTS_DIR / "prepare_review_20261224.py")
    fx = _build_pending_history_fixture(tmp_path)

    # Direct fallback check
    missing_primary = tmp_path / "pending_frames" / "f2b.jpg"
    assert not missing_primary.exists()
    resolved = prep.resolve_frame_image_path(missing_primary, fallback_dir=fx["fallback_dir"])
    assert resolved == fx["fallback_dir"] / "f2b.jpg"

    with pytest.raises(FileNotFoundError):
        prep.resolve_frame_image_path(tmp_path / "nonexistent.jpg", fallback_dir=fx["fallback_dir"])

    cands = prep.collect_pending_history_r2_candidates(
        queue=fx["queue"],
        note_manifest=fx["note_manifest"],
        pairs_bak_rows=fx["pairs_bak_rows"],
        r1_rows=fx["r1_rows"],
        prior_bad_rows=fx["prior_bad_rows"],
        fallback_dir=fx["fallback_dir"],
    )
    assert [c["pair_id"] for c in cands] == ["pair_n2", "pair_cross", "pair_nonq"]
    assert Path(cands[0]["pb"]) == fx["fallback_dir"] / "f2b.jpg"

    with pytest.raises(ValueError):
        prep.render_ab_sheet(cands[0], tmp_path / "too_small.jpg", side_height=559)

    out_dir = tmp_path / "r2_assets"
    summary = prep.build_round2_assets(cands, out_dir=out_dir, side_height=560, chunk_size=2)
    assert summary["total_items"] == 3
    assert summary["chunks"] == 2

    idx_data = json.loads((out_dir / "round2_index.json").read_text(encoding="utf-8"))
    assert len(idx_data) == 3
    for entry in idx_data:
        assert entry["side_height"] >= 560
        sheet_p = Path(entry["sheet"])
        assert sheet_p.exists()
        with Image.open(sheet_p) as im:
            assert im.mode == "RGB"
            assert im.height >= 560


# ---------------------------------------------------------------------------
# Cases 1, 2, 3, 6, 7, 8: sync_xhs_review_20261224.py contracts
# ---------------------------------------------------------------------------


def test_md5_backup_before_delete_and_abort_on_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync = _load_module("sync_xhs_review_20261224", SYNC_SCRIPT_PATH)

    src = tmp_path / "raw-picures" / "pic-v12" / "pairs" / "rl" / "pair_bad_1"
    dst = tmp_path / "raw-picures" / "pic-v12" / "todelete" / "visual_review_20261224" / "rl" / "pair_bad_1"
    _make_rgb_jpeg(src / "a_01.jpg", color=(10, 20, 30))
    _make_rgb_jpeg(src / "b_01.jpg", color=(40, 50, 60))

    # Dry-run must leave src untouched
    res_dry = sync.safe_backup_and_delete_dir(src, dst, apply=False)
    assert res_dry == "would_delete"
    assert src.exists()

    # Corrupted copy -> MD5 mismatch -> must abort rmtree(src) and return "backup_mismatch"
    src_bad = tmp_path / "raw-picures" / "pic-v12" / "pairs" / "rl" / "pair_bad_mismatch"
    dst_bad = tmp_path / "raw-picures" / "pic-v12" / "todelete" / "visual_review_20261224" / "rl" / "pair_bad_mismatch"
    _make_rgb_jpeg(src_bad / "a_01.jpg", color=(11, 22, 33))
    _make_rgb_jpeg(src_bad / "b_01.jpg", color=(44, 55, 66))

    orig_copy2 = sync.shutil.copy2

    def corrupting_copy2(s: Any, d: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig_copy2(s, d, *args, **kwargs)
        if Path(d).name == "b_01.jpg":
            Path(d).write_bytes(b"corrupted-bytes-mismatch")
        return out

    monkeypatch.setattr(sync.shutil, "copy2", corrupting_copy2)
    res_mismatch = sync.safe_backup_and_delete_dir(src_bad, dst_bad, apply=True)
    monkeypatch.undo()

    assert res_mismatch == "backup_mismatch"
    assert src_bad.exists()
    assert (src_bad / "a_01.jpg").exists()
    assert (src_bad / "b_01.jpg").exists()

    # Valid copy -> MD5 matches -> deletes src and re-run is idempotent
    res_ok = sync.safe_backup_and_delete_dir(src, dst, apply=True)
    assert res_ok == "copied_deleted"
    assert not src.exists()
    assert (dst / "a_01.jpg").exists() and (dst / "b_01.jpg").exists()
    assert sync.safe_backup_and_delete_dir(src, dst, apply=True) == "already_deleted_backup_ok"
    assert sync.safe_backup_and_delete_dir(tmp_path / "missing_src", tmp_path / "missing_dst", apply=True) == "src_missing"


def test_frames_images_preserved_when_pruning_unreferenced_frames(tmp_path: Path) -> None:
    sync = _load_module("sync_xhs_review_20261224", SYNC_SCRIPT_PATH)

    ds = tmp_path / "ds"
    img1 = _make_rgb_jpeg(ds / "frames" / "images" / "n1" / "f1.jpg")
    img2 = _make_rgb_jpeg(ds / "frames" / "images" / "n1" / "f2.jpg")
    img3 = _make_rgb_jpeg(ds / "frames" / "images" / "n1" / "f3.jpg")

    frames = [
        {"frame_id": "f1", "rgb_path": str(img1), "source_pair_ids": ["p_bad"]},
        {"frame_id": "f2", "rgb_path": str(img2), "source_pair_ids": ["p_bad", "p_good"]},
        {"frame_id": "f3", "rgb_path": str(img3), "source_pair_ids": ["p_good"]},
    ]
    kept, dropped, touched = sync.filter_frames(frames, {"p_bad"})
    assert dropped == ["f1"]
    assert touched == 2
    assert [f["frame_id"] for f in kept] == ["f2", "f3"]
    assert kept[0]["source_pair_ids"] == ["p_good"]
    # Frame image files on disk are NEVER deleted
    assert img1.exists() and img2.exists() and img3.exists()


def test_atomic_write_and_bak_20261224_sync_non_clobbering_idempotency(tmp_path: Path) -> None:
    sync = _load_module("sync_xhs_review_20261224", SYNC_SCRIPT_PATH)

    target_json = tmp_path / "summary.json"
    sync.atomic_write_text(target_json, '{"v": 1}\n')
    assert target_json.read_text(encoding="utf-8") == '{"v": 1}\n'
    assert not any(p.name.endswith(".tmp_sync") for p in tmp_path.iterdir())

    bak1 = sync.backup_once(target_json, "20261224_sync")
    assert bak1.name == "summary.json.bak_20261224_sync"
    assert bak1.read_text(encoding="utf-8") == '{"v": 1}\n'

    # Mutate target and re-run backup_once -> existing .bak_20261224_sync must NOT be overwritten
    sync.atomic_write_jsonl(target_json, [{"v": 2}, {"v": 3}])
    bak2 = sync.backup_once(target_json, "20261224_sync")
    assert bak2 == bak1
    assert bak1.read_text(encoding="utf-8") == '{"v": 1}\n'
    assert len(_read_jsonl(target_json)) == 2


def test_normalize_sv1_pair_id_and_pending_single_v1_promotion(tmp_path: Path) -> None:
    sync = _load_module("sync_xhs_review_20261224", SYNC_SCRIPT_PATH)

    assert sync.normalize_sv1_pair_id("sv1_pair_512_69f09ab5") == "pair_512_69f09ab5"
    assert sync.normalize_sv1_pair_id("pair_512_69f09ab5") == "pair_512_69f09ab5"

    datasets_root = tmp_path / "datasets"
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    (lock_dir / "single.lock").write_bytes(b"")
    (lock_dir / "geometry_write.lock").write_bytes(b"")

    # Build pending/single-v1 with 1 good pair (sv1_pair_good) and 1 bad pair (sv1_pair_bad)
    pend = datasets_root / "xiaohongshu(single-rl)" / "pending" / "single-v1"
    p_g1 = _make_rgb_jpeg(pend / "frames" / "images" / "note_sv1" / "f_sv1_a.jpg", color=(20, 40, 60))
    p_g2 = _make_rgb_jpeg(pend / "frames" / "images" / "note_sv1" / "f_sv1_b.jpg", color=(80, 100, 120))
    p_b1 = _make_rgb_jpeg(pend / "frames" / "images" / "note_sv1" / "f_sv1_bad.jpg", color=(200, 10, 10))
    pend_pairs = [
        {
            "pair_id": "sv1_pair_good",
            "source_tag": "single_v1",
            "note_id": "note_sv1",
            "source_frame_id": "f_sv1_a",
            "target_frame_id": "f_sv1_b",
            "source_rgb_path": str(p_g1),
            "target_rgb_path": str(p_g2),
            "source_sha256": _sha256_file(p_g1),
            "target_sha256": _sha256_file(p_g2),
            "is_sft": False,
        },
        {
            "pair_id": "sv1_pair_bad",
            "source_tag": "single_v1",
            "note_id": "note_sv1",
            "source_frame_id": "f_sv1_a",
            "target_frame_id": "f_sv1_bad",
            "source_rgb_path": str(p_g1),
            "target_rgb_path": str(p_b1),
            "source_sha256": _sha256_file(p_g1),
            "target_sha256": _sha256_file(p_b1),
            "is_sft": False,
        },
    ]
    pend_frames = [
        {
            "frame_id": "f_sv1_a",
            "clip_id": "note_sv1",
            "rgb_path": str(p_g1),
            "rgb_sha256": _sha256_file(p_g1),
            "source_pair_ids": ["sv1_pair_good", "sv1_pair_bad"],
        },
        {
            "frame_id": "f_sv1_b",
            "clip_id": "note_sv1",
            "rgb_path": str(p_g2),
            "rgb_sha256": _sha256_file(p_g2),
            "source_pair_ids": ["sv1_pair_good"],
        },
        {
            "frame_id": "f_sv1_bad",
            "clip_id": "note_sv1",
            "rgb_path": str(p_b1),
            "rgb_sha256": _sha256_file(p_b1),
            "source_pair_ids": ["sv1_pair_bad"],
        },
    ]
    _make_valid_dataset(pend, pend_pairs, pend_frames)

    sv1_verdicts_p = tmp_path / "sv1_verdicts.jsonl"
    _write_jsonl(
        sv1_verdicts_p,
        [
            {"sid": "sv1_pair_good", "pair_id": "pair_good", "verdict": "good", "reason": "clean"},
            {"sid": "sv1_pair_bad", "pair_id": "pair_bad", "verdict": "bad", "reason": "occluded"},
        ],
    )

    # Build formal single-rl (S) with 1 valid pair + 1 leaked bad sv1_pair_512_69f09ab5
    s_root = datasets_root / "xiaohongshu(single-rl)"
    s_fa = _make_rgb_jpeg(s_root / "frames" / "images" / "n_s1" / "s_fa.jpg")
    s_fb = _make_rgb_jpeg(s_root / "frames" / "images" / "n_s1" / "s_fb.jpg")
    s_leak_b = _make_rgb_jpeg(s_root / "frames" / "images" / "n_s1" / "s_leak_b.jpg")
    s_pairs = [
        {
            "pair_id": "s_keep_1",
            "source_tag": "picv4_rl",
            "note_id": "n_s1",
            "source_frame_id": "s_fa",
            "target_frame_id": "s_fb",
            "source_rgb_path": str(s_fa),
            "target_rgb_path": str(s_fb),
            "is_sft": False,
        },
        {
            "pair_id": "sv1_pair_512_69f09ab5",
            "source_tag": "single_v1",
            "note_id": "n_s1",
            "source_frame_id": "s_fa",
            "target_frame_id": "s_leak_b",
            "source_rgb_path": str(s_fa),
            "target_rgb_path": str(s_leak_b),
            "is_sft": True,
        },
    ]
    s_frames = [
        {"frame_id": "s_fa", "clip_id": "n_s1", "rgb_path": str(s_fa), "source_pair_ids": ["s_keep_1", "sv1_pair_512_69f09ab5"]},
        {"frame_id": "s_fb", "clip_id": "n_s1", "rgb_path": str(s_fb), "source_pair_ids": ["s_keep_1"]},
        {"frame_id": "s_leak_b", "clip_id": "n_s1", "rgb_path": str(s_leak_b), "source_pair_ids": ["sv1_pair_512_69f09ab5"]},
    ]
    _make_valid_dataset(s_root, s_pairs, s_frames, with_rl_splits=True)
    _write_jsonl(s_root / "pairs" / "single_v1_approved.jsonl", [s_pairs[1]])

    sv1_rep, good_pairs, kept_frames = sync.sync_pending_single_v1(
        pend, sv1_verdicts_p, apply=True, ts="2026-12-24T12:00:00"
    )
    assert sv1_rep["bad_removed"] == 1
    assert sv1_rep["pairs_after"] == 1
    assert p_b1.exists()  # pending frames/images/ never deleted

    s_rep = sync.sync_single_rl(
        datasets_root=datasets_root,
        v5_bad_ids=set(),
        promoted_good_pairs=good_pairs,
        promoted_frames=kept_frames,
        lock_dir=lock_dir,
        lock_timeout=0.1,
        lock_poll=0.01,
        apply=True,
        ts="2026-12-24T12:00:00",
    )
    assert s_rep["status"] == "applied"
    assert s_rep["removed"] == 1
    assert s_rep["promoted_pairs"] == 1

    post_pairs = {r["pair_id"]: r for r in _read_jsonl(s_root / "pairs" / "pairs.jsonl")}
    assert "sv1_pair_512_69f09ab5" not in post_pairs
    assert "sv1_pair_good" in post_pairs
    prom = post_pairs["sv1_pair_good"]
    # Paths must be rewritten to S/frames/images/... (never pending/)
    assert "pending" not in prom["source_rgb_path"]
    assert "pending" not in prom["target_rgb_path"]
    assert Path(prom["source_rgb_path"]).is_relative_to(s_root / "frames" / "images")
    assert Path(prom["target_rgb_path"]).is_relative_to(s_root / "frames" / "images")
    assert _sha256_file(Path(prom["source_rgb_path"])) == _sha256_file(p_g1)
    assert _sha256_file(Path(prom["target_rgb_path"])) == _sha256_file(p_g2)

    # rl_only.jsonl, single_v1_approved.jsonl, geometry_missing_frames.jsonl updated
    rl_only_ids = {r["pair_id"] for r in _read_jsonl(s_root / "pairs" / "rl_only.jsonl")}
    approved_ids = {r["pair_id"] for r in _read_jsonl(s_root / "pairs" / "single_v1_approved.jsonl")}
    gmiss_ids = {r["frame_id"] for r in _read_jsonl(s_root / "pairs" / "geometry_missing_frames.jsonl")}
    assert "sv1_pair_good" in rl_only_ids
    assert "sv1_pair_good" in approved_ids and "sv1_pair_512_69f09ab5" not in approved_ids
    assert {"f_sv1_a", "f_sv1_b"} <= gmiss_ids

    assert sync.check_dataset_integrity(s_root, removed_pair_ids={"sv1_pair_512_69f09ab5"})["ok"] is True


def test_check_dataset_integrity_contracts(tmp_path: Path) -> None:
    sync = _load_module("sync_xhs_review_20261224", SYNC_SCRIPT_PATH)

    ds = tmp_path / "ds_ok"
    img_a = ds / "frames" / "images" / "n1" / "fa.jpg"
    img_b = ds / "frames" / "images" / "n1" / "fb.jpg"
    pairs = [
        {
            "pair_id": "p1",
            "source_tag": "src",
            "note_id": "n1",
            "source_frame_id": "fa",
            "target_frame_id": "fb",
            "source_rgb_path": str(img_a),
            "target_rgb_path": str(img_b),
            "is_sft": False,
        }
    ]
    frames = [
        {"frame_id": "fa", "rgb_path": str(img_a), "source_pair_ids": ["p1"]},
        {"frame_id": "fb", "rgb_path": str(img_b), "source_pair_ids": ["p1"]},
    ]
    _make_valid_dataset(ds, pairs, frames, with_rl_splits=True, legacy_pair_dirs=("legacy_unrelated_dir",))

    # Valid dataset with unrelated legacy dir must pass
    res_ok = sync.check_dataset_integrity(ds, removed_pair_ids={"p_removed"}, check_disk_rgb=True)
    assert res_ok["ok"] is True, res_ok

    # Scoped removed_pair_ids present in pairs/pairs/ must fail
    (ds / "pairs" / "pairs" / "p_removed").mkdir(parents=True, exist_ok=True)
    res_scoped = sync.check_dataset_integrity(ds, removed_pair_ids={"p_removed"}, check_disk_rgb=True)
    assert res_scoped["ok"] is False
    (ds / "pairs" / "pairs" / "p_removed").rmdir()

    # Dangling source_pair_ids in frames.jsonl must fail
    _write_jsonl(
        ds / "frames" / "frames.jsonl",
        [
            {"frame_id": "fa", "rgb_path": str(img_a), "source_pair_ids": ["p1", "p_dangling"]},
            {"frame_id": "fb", "rgb_path": str(img_b), "source_pair_ids": ["p1"]},
        ],
    )
    assert sync.check_dataset_integrity(ds)["ok"] is False
    _write_jsonl(ds / "frames" / "frames.jsonl", frames)

    # Missing frame_id referenced by pairs.jsonl must fail
    _write_jsonl(ds / "frames" / "frames.jsonl", [frames[0]])
    assert sync.check_dataset_integrity(ds)["ok"] is False
    _write_jsonl(ds / "frames" / "frames.jsonl", frames)

    # geometry_missing_frames referencing missing frame_id must fail
    _write_jsonl(ds / "pairs" / "geometry_missing_frames.jsonl", [{"frame_id": "f_unknown"}])
    assert sync.check_dataset_integrity(ds)["ok"] is False
    _write_jsonl(ds / "pairs" / "geometry_missing_frames.jsonl", [])

    # Manifest count mismatch must fail
    man_orig = json.loads((ds / "pairs" / "pairs_manifest.json").read_text(encoding="utf-8"))
    _write_json(ds / "pairs" / "pairs_manifest.json", {**man_orig, "total_pairs": 999})
    assert sync.check_dataset_integrity(ds)["ok"] is False
    _write_json(ds / "pairs" / "pairs_manifest.json", man_orig)

    # Summary count mismatch must fail
    summ_orig = json.loads((ds / "pairs" / "summary.json").read_text(encoding="utf-8"))
    _write_json(ds / "pairs" / "summary.json", {**summ_orig, "selected_pairs": 999})
    assert sync.check_dataset_integrity(ds)["ok"] is False


def test_lock_status_uses_flock_semantics_and_run_sync_pauses_on_locked_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync = _load_module("sync_xhs_review_20261224", SYNC_SCRIPT_PATH)

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    # Persistent 0-byte lockfiles exist on disk even when FREE
    (lock_dir / "single.lock").write_bytes(b"")
    (lock_dir / "dual.lock").write_bytes(b"")
    (lock_dir / "geometry_write.lock").write_bytes(b"")

    held_locks = {"single.lock"}
    flock_calls: list[tuple[str, int]] = []
    fd_to_name: dict[int, str] = {}
    orig_open = open

    class FakeFcntl:
        LOCK_EX = 2
        LOCK_NB = 4
        LOCK_UN = 8

        @staticmethod
        def flock(fd: Any, op: int) -> None:
            name = fd_to_name.get(fd, str(fd))
            flock_calls.append((name, op))
            if (op & FakeFcntl.LOCK_EX) and name in held_locks:
                raise BlockingIOError(11, "Resource temporarily unavailable")

    def tracked_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        fh = orig_open(file, *args, **kwargs)
        p = Path(file)
        if p.parent == lock_dir:
            fd_to_name[fh.fileno()] = p.name
        return fh

    monkeypatch.setattr(sync, "fcntl", FakeFcntl)
    monkeypatch.setattr("builtins.open", tracked_open)

    # Persistent 0-byte dual.lock & geometry_write.lock must report FREE (not locked!)
    status_dual = sync.check_lock_status(lock_dir, ["dual.lock", "geometry_write.lock"])
    assert status_dual["any_locked"] is False, status_dual
    assert status_dual["locks"]["dual.lock"]["exists"] is True
    assert status_dual["locks"]["dual.lock"]["locked"] is False

    # single.lock is actively held -> wait_for_locks times out gracefully
    ok, status_single = sync.wait_for_locks(
        lock_dir, ["single.lock", "geometry_write.lock"], timeout_sec=0.03, poll_sec=0.01
    )
    assert ok is False
    assert status_single["locks"]["single.lock"]["locked"] is True
    assert status_single["locks"]["geometry_write.lock"]["locked"] is False
    assert any(name == "single.lock" for name, _ in flock_calls)

    # Build full synthetic datasets_root + xhs_root to verify run_sync pauses on locked
    # single-rl / single-sft without mutating them while unlocked two / two-rl succeed.
    datasets_root = tmp_path / "datasets"
    xhs_root = tmp_path / "xiaohongshu"
    xhs_root.mkdir()

    # Unlocked two-rl (U) and two (T)
    u_root = datasets_root / "xiaohognshu(two-rl)"
    u_fa = _make_rgb_jpeg(u_root / "frames" / "images" / "n_u" / "u_fa.jpg")
    u_fb = _make_rgb_jpeg(u_root / "frames" / "images" / "n_u" / "u_fb.jpg")
    u_fb_bad = _make_rgb_jpeg(u_root / "frames" / "images" / "n_u" / "u_fb_bad.jpg")
    u_pairs = [
        {
            "pair_id": "u_good_1",
            "source_tag": "picv12",
            "note_id": "n_u",
            "source_frame_id": "u_fa",
            "target_frame_id": "u_fb",
            "source_rgb_path": str(u_fa),
            "target_rgb_path": str(u_fb),
            "is_sft": True,
        },
        {
            "pair_id": "picv12_pair_bad_v12",
            "source_tag": "picv12",
            "note_id": "n_u",
            "source_frame_id": "u_fa",
            "target_frame_id": "u_fb_bad",
            "source_rgb_path": str(u_fa),
            "target_rgb_path": str(u_fb_bad),
            "is_sft": False,
        },
    ]
    u_frames = [
        {"frame_id": "u_fa", "clip_id": "n_u", "rgb_path": str(u_fa), "source_pair_ids": ["u_good_1", "picv12_pair_bad_v12"]},
        {"frame_id": "u_fb", "clip_id": "n_u", "rgb_path": str(u_fb), "source_pair_ids": ["u_good_1"]},
        {"frame_id": "u_fb_bad", "clip_id": "n_u", "rgb_path": str(u_fb_bad), "source_pair_ids": ["picv12_pair_bad_v12"]},
    ]
    _make_valid_dataset(u_root, u_pairs, u_frames, with_rl_splits=True)

    # Locked single-rl (S) and single-sft (F) containing a removable sv1_pair_512_69f09ab5
    s_root = datasets_root / "xiaohongshu(single-rl)"
    s_fa = _make_rgb_jpeg(s_root / "frames" / "images" / "n_s" / "s_fa.jpg")
    s_fb = _make_rgb_jpeg(s_root / "frames" / "images" / "n_s" / "s_fb.jpg")
    s_pairs = [
        {
            "pair_id": "sv1_pair_512_69f09ab5",
            "source_tag": "single_v1",
            "note_id": "n_s",
            "source_frame_id": "s_fa",
            "target_frame_id": "s_fb",
            "source_rgb_path": str(s_fa),
            "target_rgb_path": str(s_fb),
            "is_sft": True,
        }
    ]
    s_frames = [
        {"frame_id": "s_fa", "clip_id": "n_s", "rgb_path": str(s_fa), "source_pair_ids": ["sv1_pair_512_69f09ab5"]},
        {"frame_id": "s_fb", "clip_id": "n_s", "rgb_path": str(s_fb), "source_pair_ids": ["sv1_pair_512_69f09ab5"]},
    ]
    _make_valid_dataset(s_root, s_pairs, s_frames, with_rl_splits=True)

    f_root = datasets_root / "xiaohongshu(single-sft)"
    f_fa = _make_rgb_jpeg(f_root / "frames" / "images" / "n_f" / "f_fa.jpg")
    f_fb = _make_rgb_jpeg(f_root / "frames" / "images" / "n_f" / "f_fb.jpg")
    f_pairs = [
        {
            "pair_id": "sv1_pair_512_69f09ab5",
            "source_tag": "single_v1",
            "note_id": "n_f",
            "source_frame_id": "f_fa",
            "target_frame_id": "f_fb",
            "source_rgb_path": str(f_fa),
            "target_rgb_path": str(f_fb),
        }
    ]
    f_frames = [
        {"frame_id": "f_fa", "clip_id": "n_f", "rgb_path": str(f_fa), "source_pair_ids": ["sv1_pair_512_69f09ab5"]},
        {"frame_id": "f_fb", "clip_id": "n_f", "rgb_path": str(f_fb), "source_pair_ids": ["sv1_pair_512_69f09ab5"]},
    ]
    _make_valid_dataset(f_root, f_pairs, f_frames, with_rl_splits=False)

    # Snapshot locked files before run_sync
    locked_snapshots = {}
    for root in (s_root, f_root):
        for p in root.rglob("*"):
            if p.is_file():
                locked_snapshots[p] = p.read_bytes()

    pending_v_p = _write_jsonl(
        tmp_path / "pending_verdicts.jsonl",
        [{"sid": "ph_p1", "pair_id": "p1", "verdict": "good"}],
    )
    backlog_v_p = _write_jsonl(
        tmp_path / "backlog_verdicts.jsonl",
        [{"sid": "v12_rl_pair_bad_v12", "pair_id": "pair_bad_v12", "batch": 12, "verdict": "bad", "reason": "bad"}],
    )
    sv1_v_p = _write_jsonl(tmp_path / "sv1_verdicts.jsonl", [])
    v11v12_v_p = _write_jsonl(tmp_path / "v11v12_verdicts.jsonl", [])
    report_p = tmp_path / "sync_report.json"

    rep = sync.run_sync(
        mode="apply",
        datasets_root=datasets_root,
        xhs_root=xhs_root,
        lock_dir=lock_dir,
        lock_timeout=0.03,
        lock_poll=0.01,
        pending_verdicts_path=pending_v_p,
        backlog_verdicts_path=backlog_v_p,
        sv1_verdicts_path=sv1_v_p,
        v11v12_verdicts_path=v11v12_v_p,
        remote_hist_queue=tmp_path / "missing_hist_queue",
        report_out=report_p,
    )

    # Unlocked two_rl must succeed and remove picv12_pair_bad_v12
    assert rep["two_rl"]["status"] == "applied"
    assert rep["two_rl"]["removed"] == 1
    assert rep["integrity_checks"]["two-rl"]["ok"] is True
    assert (u_root / "pairs" / "pairs.jsonl.bak_20261224_sync").exists()

    # Locked single_rl and single_sft must pause gracefully with ZERO mutations
    assert rep["single_rl"]["status"] == "paused_on_lock"
    assert rep["single_sft"]["status"] == "paused_on_lock"
    assert set(rep["paused_targets"]) == {"single_rl", "single_sft"}
    for root in (s_root, f_root):
        current_files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        expected_files = {p: b for p, b in locked_snapshots.items() if p.is_relative_to(root)}
        assert current_files == expected_files, f"Locked dataset {root} was mutated!"

    # Re-running apply on unlocked two_rl must be idempotent & keep original .bak_20261224_sync
    bak_bytes = (u_root / "pairs" / "pairs.jsonl.bak_20261224_sync").read_bytes()
    rep2 = sync.run_sync(
        mode="apply",
        datasets_root=datasets_root,
        xhs_root=xhs_root,
        lock_dir=lock_dir,
        lock_timeout=0.02,
        lock_poll=0.01,
        pending_verdicts_path=pending_v_p,
        backlog_verdicts_path=backlog_v_p,
        sv1_verdicts_path=sv1_v_p,
        v11v12_verdicts_path=v11v12_v_p,
        remote_hist_queue=tmp_path / "missing_hist_queue",
        report_out=report_p,
    )
    assert rep2["two_rl"]["status"] == "noop"
    assert (u_root / "pairs" / "pairs.jsonl.bak_20261224_sync").read_bytes() == bak_bytes
