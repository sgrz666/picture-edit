"""CPU-only contracts with synthetic bytes, a toy DiT, and a mock judge."""

from contextlib import nullcontext
import json
from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace
from collections import Counter
import pytest
import torch
from PIL import Image
from src.pose_control.qwen21_semantic_rl import spatial_rl as rl, sampler
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.prompt_exploration import bank, captioner, templates
from src.pose_control.qwen21_semantic_rl.prompt_exploration.cli import plan
from tests.test_semantic_rl_rollout import TinyPipeline

MODE = "deployment-compatible"


def example():
    def person(offset):
        points=[[0.,0.] for _ in range(134)]
        scores=[0.]*134
        for i in range(92,134):
            points[i],scores[i]=[30+offset/8,15+i%4],.9
        points[3],scores[3]=[offset+8,45],.9
        points[7],scores[7]=[30,16],.9
        return dict(points=points,scores=scores,box_xyxy=[offset,0,offset+32,64])
    group = dict(
        scene="dual",
        group_id="test",
        prompt="Match the target pose.",
        hw=[64, 64],
        source=dict(sha256="a" * 64),
        pose=dict(sha256="b" * 64),
        target=dict(sha256="c" * 64),
        target_people=[person(0), person(32)],
    )
    return group


def compile_example(group, mode=MODE):
    record = captioner.Mock().describe(captioner.request(group, mode))
    record["captioner"]["backend"] = "precomputed"
    row = dict(
        person="p1",
        part="left_hand",
        relation="touches",
        other="p2",
        other_part="right_hand",
        evidence="pose",
        confidence=0.95,
    )
    record["description"]["hand_interactions"] = [row]
    record["description"]["spatial_relations"] = [dict(row, relation="above", other_part="right_elbow")]
    record["description"]["occlusion_relations"] = [dict(row, relation="unknown", evidence="unknown")]
    return bank.compile_bank(group, mode, record)


def settings():
    cfg = load_config(Path(__file__).parents[1] / "configs/semantic_feedback_rl.yaml")
    assert "prompt_exploration" not in cfg.to_dict()
    cfg.prompt_exploration.enabled = True
    cfg.prompt_exploration.prompt_bank_path = "fixture"
    cfg.validate()
    assert not any([cfg.enable_velocity_distillation, cfg.enable_correction_sft, cfg.enable_semantic_correction])
    return cfg


def test_template_provenance_and_oracle_separation():
    g = example()
    x = compile_example(g)
    bank.validate(x, g, MODE)
    assert "target" not in x["request"]["images"]
    texts = [p["text"] for p in x["prompts"].values()]
    assert texts[0] == g["prompt"]
    assert "touches" not in texts[1] and "above" not in texts[1]
    assert x["rejected_relations"][0]["relation"] == "touches"
    assert "touches" not in texts[2] and "above" in texts[2]
    assert "touches" not in texts[3] and "above" in texts[3]
    assert all("<image3>" not in t and "unknown" not in t and "{" not in t for t in texts)
    with pytest.raises(ValueError):
        bank.validate(compile_example(g, "oracle-reference"), g, MODE)
    x["record"]["description"]["hand_interactions"][0]["evidence"] = "target_rgb"
    with pytest.raises(ValueError, match="leakage"):
        bank.compile_bank(g, MODE, x["record"])
    with pytest.raises(ValueError):
        bank.validate(compile_example(g), dict(g, prompt="Other"), MODE)
    with pytest.raises(ValueError):
        bank.validate(compile_example(g), dict(g, pose=dict(sha256="d" * 64)), MODE)


@pytest.mark.parametrize(
    "mode,expected",
    [("original_only", [8]), ("single_rewrite", [8]), ("mixed_2_2_2_2", [2] * 4), ("mixed_2_6", [1] * 6 + [2])],
)
def test_schedule(mode, expected):
    pairs = bank.schedule(mode, 0, 42)
    assert sorted(Counter(p for p, s in pairs).values()) == expected
    assert [s for p, s in pairs] == list(range(42, 50))
    if len(expected) > 1:
        assert pairs != bank.schedule(mode, 1, 42)


def test_plan_and_frozen_adapter():
    g = example()
    banks = {g["group_id"]: compile_example(g)}
    rows = plan([(g, None, "a")] * 4, banks, [10, 11, 12, 13])
    assert len(rows) == 64 and Counter(r["seed"] for r in rows) == {k: 16 for k in range(10, 14)}
    model = torch.nn.Linear(1, 1)

    def infer(m, request):
        assert (
            torch.is_inference_mode_enabled()
            and not m.training
            and not any(p.requires_grad for p in m.parameters())
        )
        return {k: [] for k in templates.FIELDS}

    frozen = captioner.FrozenLocal(model, infer, {})
    req = captioner.request(g, MODE)
    frozen.describe(req)
    with pytest.raises(ValueError, match="leakage"):
        frozen.describe(dict(req, images=dict(req["images"], target="c" * 64)))


def test_disabled_routes(tmp_path):
    from src.pose_control.qwen21_semantic_rl.single_sample import write_bridge

    with pytest.raises(ValueError, match="spatial-rl only"):
        write_bridge(settings(), round_dir=tmp_path, rollout_dir=tmp_path, round_index=1)


@pytest.mark.parametrize("window", [None, "late"])
def test_cpu_prompt_rollout_replay_and_kl(tmp_path, monkeypatch, window):
    from src.pose_control.qwen21_semantic_rl.judge.backends import MockJudge
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
    from src.pose_control.qwen21_semantic_rl.judge_study import _fixture_response

    cfg = settings()
    cfg.rl.steps = 3
    cfg.rl.sde_steps = [1]
    cfg.rl.post_update_samples = 4
    if window:
        cfg.rl.steps = 40
        cfg.rl.sde_window = window
        cfg.rl.region_objective = "spatialflow_paper"
        cfg.rl.category_weights = {"hand":.40, "face":.20, "interaction":.25, "anatomy":.15}
        cfg.rl.pose_oks_target = .93
        cfg.judge.hand_attributes = True
        cfg.validate()
    detection = iter([not window] + [True] * 7)
    cfg.judge.cache_root = str(tmp_path / "cache")
    cfg.judge.rpm = 1000
    group = example()
    for role, kind in [("source", "synthetic_qwen_t2i"), ("pose", "pose_skeleton_render")]:
        path = tmp_path / (role + ".png")
        Image.new("RGB", (64, 64), "black" if role == "pose" else "white").save(path)
        group[role] = dict(path=path.name, sha256=sha256_bytes(path.read_bytes()), upload_class=kind)
    anchor = RegionSpec("p1:face", "p1", "face", True, (200, 200, 600, 600))
    monkeypatch.setattr(rl, "build_anchors", lambda *a, **k: (anchor,))
    monkeypatch.setattr(rl, "build_reward_target", lambda *a, **k: SimpleNamespace(background=None))
    monkeypatch.setattr(
        rl,
        "match_candidate",
        lambda *a, **k: {anchor.region_id: dict(matched=True, detectable=next(detection), bbox_1000=anchor.bbox)},
    )
    monkeypatch.setattr(rl, "score_global_rewards", lambda *a, **k: ({"pose": 1.0}, {}))
    monkeypatch.setattr(
        rl,
        "decode_latent",
        lambda pipe, latent, hw: Image.new("RGB", (64, 64), (int(abs(latent.flatten()[0]) * 100) % 255, 20, 100)),
    )

    class Euler:
        config = {"stochastic_sampling": False}
        timesteps = torch.tensor([1000.0, 600.0, 300.0])
        sigmas = torch.tensor([1.0, 0.6, 0.3, 0.0])

        def step(self, v, t, x, *, return_dict):
            return (x - 0.3 * v,)

    if window:
        Euler.sigmas = torch.linspace(1.0, 0.0, cfg.rl.steps + 1)
        Euler.timesteps = Euler.sigmas[:-1] * 1000
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *a, **k: (Euler(), 0.5))
    pipe = TinyPipeline()
    calls = []
    original = pipe.encode_prompt

    def encode(text, **kw):
        calls.append(text)
        emb, mask, ref = original(text, **kw)
        return emb + len(calls), mask, ref

    pipe.encode_prompt = encode
    forward = pipe.transformer.forward
    pipe.transformer.forward = lambda **kw: (forward(**kw)[0] + kw["encoder_hidden_states"].mean() * 0.01,)

    def judge(**kw):
        assert "Follow the target limb layout" not in kw["prompt"]
        return _fixture_response(**kw)

    folder = tmp_path / "group"
    batch, rewards = rl._make_group(
        pipe,
        cfg,
        group,
        tmp_path,
        folder,
        client=JudgeClient(cfg.judge, MockJudge(judge)),
        bank=SimpleNamespace(pose=SimpleNamespace(detect=lambda _: {"people": []})),
        base_sha=cfg.base_manifest_sha256,
        policy="test",
        number=0,
        seed=42,
        prompt_bank=compile_example(group),
    )
    assert len(calls) == 4 and batch.condition_for(0) is batch.condition_for(1)
    assert len({batch.condition_for(i).prompt_embeds.data_ptr() for i in range(8)}) == 4
    meta = json.loads((folder / "credit.json").read_bytes())
    assert len({r["critique"]["rubric_sha"] for r in meta["candidates"]}) == 1
    assert meta["region_statistics"]["valid_counts"] == ([7] if window else [8])
    if window:
        from src.pose_control.qwen21_semantic_rl.regions import review_visibility
        assert all(r["pose"]==.93 for r in rewards)
        assert all(c["global_details"]["raw_pose_oks"]==1. for c in meta["candidates"])
        assert meta["region_statistics"]["categories"]["face"]["scored_candidates"]==7
        assert meta["region_statistics"]["categories"]["anatomy"]["active_candidates"]==0

        assert meta["sde_steps"] == [31] and all(len(r.replay) == 1 for r in batch.rollouts)
        (pending,) = json.loads((folder / "visibility_review.json").read_bytes())["pending"]
        assert pending["candidate"] == "0000"
        labels = tmp_path / "labels.json"
        decision = dict(pending, decision="visible", evidence="fixture")
        labels.write_text(json.dumps([dict(decision, image_sha256="0" * 64)]))
        with pytest.raises(ValueError, match="Unbound"):
            review_visibility(folder, labels)
        good = tmp_path / "reviewed.json"
        good.write_text(json.dumps([decision]))
        assert review_visibility(folder, good)["counts"] == {"visible": 1}
        assert not batch.masks[0].any()
    rl.render_saved_advantage(folder, tmp_path / "adv.png", cfg)
    assert (
        rl.prepare_replay(pipe.transformer, [batch], "test", cfg=cfg, reference=SimpleNamespace(use=nullcontext))
        < 1e-5
    )
    batch.global_advantage = torch.arange(8).float()
    losses = list(
        rl.iter_spatial_transition_losses(
            pipe.transformer, [batch], cfg=cfg, rollout_policy="test", update_index=0, first_epoch=True
        )
    )
    assert len(losses) == 8 and all(x.kl == 0 for x in losses)
    assert len({x.condition_sha256 for x in batch.rollouts}) == 4
    assert rl.post_update_audit(pipe.transformer, [batch], "test", cfg)["mean_kl"] == 0
    active = [pipe.transformer.scale]
    before = active[0].detach().clone()
    result = rl.update_spatial_policy(
        pipe.transformer,
        torch.optim.AdamW(active, lr=0.01),
        [batch],
        cfg=cfg,
        active=active,
        rollout_policy="test",
        update_index=0,
        first_epoch=True,
    )
    audit = result["post_update"]
    assert not torch.equal(before, active[0])
    assert audit["mean_kl"] > 0 and audit["transitions"] == 4
    assert len({r["condition_sha256"] for r in audit["records"]}) == 4
    assert all(r["token_ratio_max"] >= r["token_ratio_min"] > 0 for r in audit["records"])
    # Restore the toy rollout policy before exercising the independent metadata guards.
    with torch.no_grad():
        active[0].copy_(before)
    with pytest.raises(ValueError, match="policy"):
        rl.prepare_replay(pipe.transformer, [batch], "wrong-policy", cfg=cfg, reference=None)
    batch.candidate_conditions[2] = replace(batch.condition_for(2), prompt="changed")
    with pytest.raises(ValueError, match="metadata"):
        sampler.replay_transition(
            pipe.transformer,
            batch.candidate_conditions[2],
            batch.rollouts[2].replay[0],
            "test",
            noise_level=cfg.rl.noise_level,
        )
    with pytest.raises(ValueError, match="Candidate condition"):
        rl.prepare_replay(pipe.transformer, [batch], "test", cfg=cfg, reference=None)


def test_offline_cli_roundtrip(tmp_path):
    from scripts.train.train_semantic_feedback_rl import main
    from src.pose_control.qwen21_semantic_rl.config import sha256_json

    g = example()
    g["candidates"] = []
    for role, kind in [("source", "synthetic_qwen_t2i"), ("pose", "pose_skeleton_render")]:
        path = tmp_path / (role + ".png")
        Image.new("RGB", (64, 64), "black" if role == "pose" else "white").save(path)
        g[role] = dict(path=path.name, sha256=sha256_bytes(path.read_bytes()), upload_class=kind)
    doc = dict(
        schema="semantic_judge_stage1_v1",
        pose_backend="sdpose",
        base_manifest_sha256=settings().base_manifest_sha256,
        groups=[g],
        hw=[64, 64],
    )
    doc["manifest_sha256"] = sha256_json(doc)

    def write(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return str(path)

    args = ["--manifest", write("manifest.json", doc), "--group-id", "test"]
    desc = write("descriptions.json", {"test": compile_example(g)["record"]})
    dest = str(tmp_path / "bank.json")
    assert main(["prepare-prompt-bank", *args, "--descriptions", desc, "--output", dest]) == 0
    assert main(["validate-prompt-bank", *args, "--prompt-bank", dest]) == 0
    assert (
        main(
            [
                "prompt-exploration-eval",
                *args,
                "--prompt-bank",
                dest,
                "--seeds",
                "1",
                "2",
                "3",
                "4",
                "--output",
                str(tmp_path / "plan"),
            ]
        )
        == 0
    )
    assert len(json.loads((tmp_path / "plan" / "plan.json").read_bytes())["rows"]) == 16
    with pytest.raises(FileExistsError):
        main(["prepare-prompt-bank", *args, "--descriptions", desc, "--output", dest])


def test_resume_reproduces_assignment(tmp_path):
    from tests.test_semantic_rl_checkpoint import _TinyPolicy, _save, _load

    cfg = settings()
    model = _TinyPolicy()
    optimizer = torch.optim.AdamW(model.adapter_parameters())
    locked = compile_example(example())["sha256"]
    extra = dict(next_batch_index=1, prompt_schedule_v1=[["test", "catalog", locked]])
    _save(tmp_path / "checkpoint", model, optimizer, cfg, extra=extra)
    restored = _load(tmp_path / "checkpoint", model, optimizer, cfg)
    assert restored["extra"] == extra
    index = restored["extra"]["next_batch_index"]
    assert bank.schedule(cfg.prompt_exploration.mode, index, cfg.seed + index * 8) == bank.schedule(
        "mixed_2_2_2_2", 1, 50
    )
