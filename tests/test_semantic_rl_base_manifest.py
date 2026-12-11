from hashlib import sha256


def test_pinned_manifest_detects_changed_files_even_after_first_verification(tmp_path):
    from src.pose_control.qwen21_semantic_rl.runtime import verify_base_manifest

    model = tmp_path / "model"
    model.mkdir()
    tensor = model / "model.safetensors"
    tensor.write_bytes(b"validated fixture weights")
    manifest = tmp_path / "base.sha256"
    manifest.write_text(f"{sha256(tensor.read_bytes()).hexdigest()}  model.safetensors\n", encoding="utf-8")
    locked = sha256(manifest.read_bytes()).hexdigest()
    first = verify_base_manifest(model, manifest, locked)
    assert first["verified"] and first["files_checked"] == 1
    tensor.write_bytes(b"substitute fixture bytes")
    changed = verify_base_manifest(model, manifest, locked)
    assert not changed["verified"] and changed["mismatches"] == ["model.safetensors"]


def test_wrong_manifest_hash_and_unsafe_paths_fail_preflight(tmp_path):
    from src.pose_control.qwen21_semantic_rl.runtime import verify_base_manifest

    manifest = tmp_path / "base.sha256"
    manifest.write_text(f"{'a' * 64}  ../weights.pt\n", encoding="utf-8")
    assert not verify_base_manifest(tmp_path, manifest, "b" * 64)["verified"]
    locked = sha256(manifest.read_bytes()).hexdigest()
    assert not verify_base_manifest(tmp_path, manifest, locked)["verified"]
