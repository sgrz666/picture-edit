"""Offline checks of the recovery profile. Do not invoke agy."""
import json

import pytest
from test_ac4_protocol import _make_events, _valid_mc_json
from ac4_common import MODEL_ID, sha256_text
from ac4_runner import stage_persistent_workspace
from ac4_validator import validate_ac4_events

# The 20-pair runner and its high-resolution validator belong to the local run.
pytest.importorskip("human_pairs20_runner", reason="Requires the local 20-pair runtime")
from human_pairs20_resume import read_parent


@pytest.mark.parametrize("arm", "AC")
def test_compact_paths_and_unchanged_denial(tmp_path, arm):
    src = tmp_path / "input/S0242/orig"
    src.mkdir(parents=True)
    for tail in ["full", *(f"w{n}" for n in range(1, 10))]:
        (src / f"S0242_orig_{tail}.png").write_bytes(b"fixture")
    kwargs = dict(ws_parent_dir=tmp_path / "runs", canonical_root=tmp_path / "input",
                  run_signature="resume", anon_id="S0242", question_id="q2", arm=arm,
                  asset_meta={"path_profile": "compact-v1", "image": {
                      "raw_sha256": sha256_text("fixture"), "full_png_sha256": sha256_text("fixture"),
                      "window_sha256": {str(i): sha256_text("fixture") for i in range(1, 10)}}},
                  prompts_entry={"system_prompt": "Official", "q2_prompt": "Unchanged question"},
                  require_high_resolution=True)
    stage = stage_persistent_workspace(**kwargs)
    ws = stage["ws_dir"]
    prompt = stage["prompt_text"]
    assert "copy the listed absolute Path" in prompt and prompt.endswith("[Question]\nUnchanged question")
    assert 'ImageOptions.MediaResolution to "high"' in prompt and "S0242" not in prompt
    assert stage["settings_path"].parent == ws.parent
    assert len(stage["file_hashes"]) == (1 if arm == "A" else 10)
    assert set(stage["settings"]["permissions"]["allow"]) == {f"read_file({p.as_posix()})" for p in ws.iterdir()}
    for path in ws.iterdir():
        assert prompt.count(path.as_posix()) == 1 and ws.name not in path.name
    assert stage_persistent_workspace(**kwargs)["prompt_sha256"] == stage["prompt_sha256"]
    if arm == "C":
        for outside in (False, True):
            paths = [ws / "img_full.png", ws / "img_w4.png", (ws.parent if outside else ws) / "img_w5.png"]
            events = _make_events(ws, [("seq", p.as_posix()) for p in paths], response=_valid_mc_json())
            for ev in events:
                step = ev.get("step_update", {})
                if step.get("step_type") == "tool":
                    step["tool_info"]["parameters"]["ImageOptions"] = {"MediaResolution": "high"}
            result = validate_ac4_events(events, arm=arm, question_id="q2", workspace_root=ws,
                                         expected_model=MODEL_ID, full_filename=stage["full_rel"],
                                         allowed_window_files=stage["allowed_window_files"],
                                         require_high_resolution=True)
            assert result.pause_batch == result.security_violation == outside
            assert result.is_valid != outside
    stage["settings_path"].write_text(json.dumps({"unexpected": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="permissions changed"):
        stage_persistent_workspace(**kwargs)


def test_reject_unreviewed_parent(tmp_path):
    (tmp_path / "output").mkdir()
    (tmp_path / "output/ledger.sqlite").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="parent ledger"):
        read_parent(tmp_path)
