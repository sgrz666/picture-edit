import json
from types import SimpleNamespace

from PIL import Image

from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec, SemanticRLConfig, sha256_bytes
from src.pose_control.qwen21_semantic_rl.judge.backends import MockJudge
from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
from src.pose_control.qwen21_semantic_rl.judge_study import _fixture_response


def test_spatial_rollout_scores_generated_files_under_one_rubric(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import spatial_rl

    cfg = SemanticRLConfig(judge=JudgeConfigSpec(cache_root=str(tmp_path / "cache"), rpm=1000))
    cfg.rl.group_size = 4
    assets = {}
    for role, upload_class in (("source", "synthetic_qwen_t2i"), ("pose", "pose_skeleton_render")):
        path = tmp_path / f"{role}.png"
        Image.new("RGB", (64, 64), "gray").save(path)
        assets[role] = {"path": path.name, "upload_class": upload_class, "sha256": sha256_bytes(path.read_bytes())}
    group = {"hw": [64, 64], "group_id": "single-001", "prompt": "Raise a hand", "target_people": [], **assets}
    anchor = RegionSpec("p1:face", "p1", "face", True, (250, 250, 500, 500))
    monkeypatch.setattr(spatial_rl, "build_anchors", lambda *_a, **_k: (anchor,))
    monkeypatch.setattr(spatial_rl, "build_reward_target", lambda *_a, **_k: SimpleNamespace(background=None))
    monkeypatch.setattr(spatial_rl, "match_candidate", lambda *_a, **_k: {
        anchor.region_id: {"bbox_1000": anchor.bbox, "detectable": True},
    })
    monkeypatch.setattr(spatial_rl, "score_global_rewards", lambda *_a, **_k: ({"pose": 1.0}, {}))
    monkeypatch.setattr(spatial_rl, "encode_condition", lambda *_a, **_k: SimpleNamespace(
        references=[(role, tmp_path / asset["path"], asset["sha256"]) for role, asset in assets.items()],
        condition_sha256="a" * 64,
    ))
    monkeypatch.setattr(spatial_rl, "sample_candidate", lambda *_a, seed, **_k: SimpleNamespace(final_latent=seed))
    monkeypatch.setattr(spatial_rl, "decode_latent", lambda _pipe, seed, _hw: Image.new("RGBA", (64, 64), (seed, 80, 100, 255)))

    def save_candidate(directory, image, _rollout, _condition, *, target_canvas):
        directory.mkdir()
        file = directory / "image.png"
        image.save(file)
        return {"image": {"path": file.name, "sha256": sha256_bytes(file.read_bytes())}}

    monkeypatch.setattr(spatial_rl, "save_rollout", save_candidate)
    client = JudgeClient(cfg.judge, MockJudge(_fixture_response))
    bank = SimpleNamespace(pose=SimpleNamespace(detect=lambda _: {"people": []}))
    output = tmp_path / "rollout"
    batch, rewards = spatial_rl._make_group(
        None, cfg, group, tmp_path, output, client=client, bank=bank,
        base_sha=cfg.base_manifest_sha256, policy="test-policy", number=0, seed=42,
    )
    report = json.loads((output / "credit.json").read_text(encoding="utf-8"))
    assert len(batch.rollouts) == len(rewards) == 4 and batch.masks.shape == (4, 1, 16)
    assert {row["critique"]["status"] for row in report["candidates"]} == {"ok"}
    assert len({row["critique"]["rubric_sha"] for row in report["candidates"]}) == 1
    assert (output / "advantage.png").is_file()
