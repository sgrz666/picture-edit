"""CPU contracts for SSCD. No model downloads, Judge requests or training assets."""
from contextlib import nullcontext
from dataclasses import replace
import json
import os
import random
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_full.native_rl.runner import FrozenReference
from src.pose_control.qwen21_semantic_rl import (
    correction_group, distill_v2, distill_v2_runner, sampler, sft, trajectory_feedback,
)
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.correction_buffer import CorrectionBuffer
from src.pose_control.qwen21_semantic_rl.correction_data import load_correction_data, write_correction_data
from src.pose_control.qwen21_semantic_rl.corrector import deform_hand, hand_pair, run_hand_corrector
from src.pose_control.qwen21_semantic_rl.distill_v2 import DistillV2, Teachers, aligned_loss
from src.pose_control.qwen21_semantic_rl.flow_sde import transition_tokens
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
from src.pose_control.qwen21_semantic_rl.residual_distill import (
    SpatialWeights, residual_loss, residual_target, transition_loss,
)
from src.pose_control.qwen21_semantic_rl.spatial_rl import _policy_version
from src.pose_control.qwen21_semantic_rl.teacher_evaluation import correction_gate, paired_summary
from src.pose_control.qwen21_semantic_rl.timestep_policy import TimestepPolicy
from src.pose_control.qwen21_semantic_rl.trajectory_feedback import Review, bind_feedback, collect_trajectory
from tests.test_semantic_rl_checkpoint import _TinyPolicy
from tests.test_semantic_rl_correction_data import _ref, _row
from tests.test_semantic_rl_correction_gates import TARGET, _region
from tests.test_semantic_rl_rollout import TinyPipeline, _condition


class Euler:
    config = {"stochastic_sampling": False}
    timesteps = torch.tensor([1000., 801., 502., 203.])
    sigmas = torch.tensor([1., .8, .5, .2, 0.])

    def step(self, velocity, time, state, **kw):
        i = self.timesteps.tolist().index(time)
        return (state + velocity * (self.sigmas[i+1] - self.sigmas[i]),)


class Model(_TinyPolicy):
    def cache_context(self, _):
        return nullcontext()

    def forward(self, **inputs):
        a, b = self.adapter_parameters()
        latents = inputs["hidden_states"]
        tokens = int((~inputs["img_mask"][0]).sum())
        joint = torch.cat((latents.new_zeros(1, tokens, 64), latents), dim=1)
        return (joint * a.mean() + b.mean() * inputs["encoder_hidden_states"].mean(),)


class Pipeline(TinyPipeline):
    def __init__(self):
        super().__init__()
        self.transformer = Model()
        for p in self.transformer.adapter_parameters():
            p.data.fill_(.125)
        self.text_encoder.requires_grad_(False)
        self.vae.requires_grad_(False)

    def encode_prompt(self, prompt, **kwargs):
        embeds, mask, slots = super().encode_prompt(prompt, **kwargs)
        return embeds.fill_(2 if "Observed evidence" in prompt else 1), mask, slots


@pytest.fixture
def pipe(monkeypatch):
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args, **kw: (Euler(), .5))

    def decode(pipe, latent, hw):
        return Image.new("RGB", hw[::-1], tuple(bytes.fromhex(sampler._tensor_sha256(latent)[:6])))

    for module in (trajectory_feedback, correction_group, sft):
        monkeypatch.setattr(module, "decode_latent", decode)
    return Pipeline()


def _critique(score):
    row = _region(TARGET, "left_hand", score, error_type="fused_fingers" if score < 3 else "none",
                  diagnosis="Fused digits", correction_prompt="Separate the fingers.")
    return {"regions": [row], "overall": 3, "summary": "fixture",
            "preservation": dict(pose=4, identity=4, clothing=4, background=4)}


METRICS = dict(pose_oks=.8, identity_cosine=.9, background=.9, hand_plausibility=.7)


def _gate(review, path):
    image = ImageAsset("generated", path, "test", "e" * 64)
    after = replace(review, image=image, critique=_critique(4))
    return correction_gate(review, after, TARGET, METRICS, METRICS, load_config().correction)


def _sample(pipe, tmp_path, stochastic=False):
    student = _condition(pipe, tmp_path)
    t = collect_trajectory(pipe, student, tmp_path / "rollout", upload_class="test", canvas=None, seed=5, steps=4,
                           policy_version=_policy_version(pipe.transformer, student.base_sha256, 0),
                           sde_steps=(2,) if stochastic else ())
    review = Review(t.image, "d"*64, _critique(1), {}, [], {})
    credit = SimpleNamespace(region_ids=[TARGET], masks=torch.eye(16)[:1], scores=torch.tensor([.25]))
    return t, review, credit


def _bind(t, review, credit):
    return bind_feedback(t, review, credit, teacher_sha="b"*64, min_confidence=.6, coverage=torch.ones(16))


def _entry(pipe, tmp_path, stochastic=False):
    t, review, credit = _sample(pipe, tmp_path, stochastic)
    feedback = _bind(t, review, credit)
    buffer = CorrectionBuffer()
    trace = {"policy_version": "teacher-1", "condition_sha256": feedback.teacher_condition(pipe).condition_sha256}
    buffer.add(feedback, [{"feedback_binding": feedback.binding, "gate": _gate(review, tmp_path),
                           "arm": "corrector", "sampler": trace}])
    params = pipe.transformer.adapter_parameters()
    ref = FrozenReference(params)
    with torch.no_grad():
        params[0].add_(1)
    teacher = FrozenReference(params)
    with torch.no_grad():
        params[0].sub_(1)
    return buffer.entries[0], Teachers(teacher, ref, "b"*64, "teacher-1")


@pytest.mark.parametrize("method,sampler_name", [("feedback_aligned", "ode"), ("transition", "sde"),
                                                ("transition", "ode"), ("residual", "ode")])
def test_kd_queries_one_state_and_only_student_has_gradients(pipe, tmp_path, monkeypatch, method, sampler_name):
    entry, teachers = _entry(pipe, tmp_path, sampler_name == "sde")
    calls = []
    predict = distill_v2.predict_velocity

    def monitor(model, cond, state, time):
        calls.append((cond, id(state), time, torch.is_grad_enabled(), float(model.adapter_parameters()[0].detach().mean())))
        return predict(model, cond, state, time)

    monkeypatch.setattr(distill_v2, "predict_velocity", monitor)
    options = DistillV2(method, timing=TimestepPolicy("middle"), sampler=sampler_name)
    loss, record = aligned_loss(pipe, entry, teachers, options=options, step=0, rng=random.Random(2), error_alpha=2.)
    loss.backward()
    assert record["sigma"] == .5 and record["timestep"] == 502 and record["step_index"] == 2
    assert record["final_image_sha256"] == entry.feedback.trajectory.image.sha256
    assert calls[0][0].references[-1][2] == record["final_image_sha256"]
    assert calls[0][0].prompt == entry.feedback.prompt
    assert len({(state, t) for _, state, t, _, _ in calls}) == 1
    assert calls[-1][0].roles == ("source", "pose") and calls[-1][0].prompt == "Follow the red guide."
    assert [c[3] for c in calls] == [False] * (len(calls)-1) + [True]
    if method == "residual":
        assert [c[4] for c in calls] == [1.125, 1.125, .125, .125]
        assert calls[1][0].references == calls[0][0].references and calls[1][0].prompt == calls[-1][0].prompt
    assert any(p.grad.abs().sum() > 0 for p in pipe.transformer.adapter_parameters())
    teachers.verify(pipe.transformer)
    assert pipe.transformer.base.weight.grad is None
    with pytest.raises(ValueError, match="off-policy"):
        aligned_loss(pipe, entry, teachers, options=options, step=1, rng=random.Random(), error_alpha=2.)


@pytest.mark.parametrize("field", ["prompt", "mask", "image", "schedule", "state", "teacher"])
def test_mismatch_is_not_trainable(pipe, tmp_path, field):
    entry, teachers = _entry(pipe, tmp_path)
    f = entry.feedback
    if field == "prompt":
        f.region["correction_prompt"] = "Stale correction."
    elif field == "mask":
        f.weights.error_mask.zero_()
    elif field == "image":
        f.trajectory.image.path.write_bytes(b"other image")
    elif field == "schedule":
        f.trajectory.rollout.schedule["sigmas"][1] = .81
    elif field == "state":
        f.trajectory.rollout.step_latents[1].zero_()
    else:
        teachers.corrector.weights[0].zero_()
    with pytest.raises(ValueError):
        aligned_loss(pipe, entry, teachers, options=DistillV2(), step=0, rng=random.Random(), error_alpha=2.)


def test_unassessable_not_negative_and_buffer_separates_failed_from_hard_positives(pipe, tmp_path):
    t, review, credit = _sample(pipe, tmp_path)
    with pytest.raises(ValueError, match="different final image"):
        _bind(t, replace(review, image=replace(review.image, sha256="0"*64)), credit)
    missing = _critique(1)
    missing["regions"][0].update(evaluable=False, score=None, visibility="low_resolution")
    assert _bind(t, replace(review, critique=missing), credit) is None
    f = _bind(t, review, credit)
    buffer = CorrectionBuffer()
    gate = _gate(review, tmp_path)
    results = [{"arm": "corrector", "feedback_binding": f.binding, "gate": g} for g in
               ({**gate, "passed": False, "degraded": True}, {**gate, "passed": False}, gate)]
    buffer.add(f, results)
    assert [e.bucket for e in buffer.entries] == ["negative", "unrepaired", "hard_hand"]
    assert not buffer.sample("stale", random.Random(), 4)
    assert buffer.entries[0].record("stale")["mode"] == "off_policy"
    assert not buffer.sample(t.rollout.policy_version, random.Random(), 4, min_confidence=.95)
    chosen = buffer.sample(t.rollout.policy_version, random.Random(), 4, error_types={"fused_fingers"})
    assert len(chosen) == 1 and chosen[0].status == "verified"


@pytest.mark.parametrize("gamma", [.25, .5, 1.])
def test_local_residual_soft_overlap_and_independent_normalization(gamma):
    ref = torch.zeros(1, 101, 2, requires_grad=True)
    w = SpatialWeights(torch.eye(101)[0], torch.ones(101), .75, .5)
    error, keep = w.normalized(ref)
    assert error[0] == keep[0] == .5 and (error + keep).max() == 1
    target = residual_target(ref, ref + 4, ref + 2, error, gamma)
    assert not target.requires_grad and target[0, 0, 0] == gamma and not target[:, 1:].any()
    pred = torch.ones_like(ref, requires_grad=True)
    loss = residual_loss(pred, target, ref, w)
    assert loss.item() == pytest.approx(1 + .75 * .5 * (1 - gamma)**2)
    loss.backward()
    assert ref.grad is None
    assert residual_loss(pred, target, ref, SpatialWeights(torch.zeros(101), torch.ones(101))) == 1


def test_transition_kl_uses_actual_replay_law_and_ode_is_deterministic():
    state = torch.ones(1, 5, 2)
    student = torch.randn_like(state, requires_grad=True)
    teacher = torch.randn_like(state, requires_grad=True)
    kwargs = dict(sigma=.61, next_sigma=.22, noise_level=.7)
    a, _, m, v = transition_tokens(state, student, **kwargs)
    _, _, n, _ = transition_tokens(state, teacher, action=a, **kwargs)
    loss = transition_loss(state, student, teacher, **kwargs)
    torch.testing.assert_close(loss, (m-n).square().mean() / (2*v))
    loss.backward()
    assert student.grad is not None and teacher.grad is None
    ode = transition_loss(state, student, teacher, sigma=.61, next_sigma=.22, noise_level=None)
    torch.testing.assert_close(ode, (.39 * (student-teacher)).square().mean())
    with pytest.raises(ValueError, match="positive"):
        transition_loss(state, student, teacher, sigma=.61, next_sigma=.22, noise_level=0.)


def test_sigma_policy_uses_shifted_sigmas_and_respects_per_error_windows():
    trace = {"sigmas": [1., .96, .91, .52, .1, 0.], "timesteps": [9, 8, 7, 6, 5], "sde_steps": [3]}
    policy = TimestepPolicy("early", {"contact": "late", "extra_finger": "middle"})
    assert policy.indices(trace, "other") == [1, 2]
    assert policy.indices(trace, "extra_finger", stochastic_only=True) == [3]
    assert policy.indices(trace, "contact") == [4]
    with pytest.raises(ValueError, match="eligible"):
        policy.indices(trace, "contact", stochastic_only=True)


def _approved(tmp_path):
    row = _row(tmp_path)
    failed = ImageAsset("generated", tmp_path / "failed.png", "test", row["failed"]["sha256"])
    review = Review(failed, "d"*64, _critique(1), {}, [], {})
    row.update(critique_before=review.critique, critique_after=_critique(4), gate=_gate(review, tmp_path))
    return row


def test_synthetic_correction_must_replay_real_hand_deformation(tmp_path):
    row = _approved(tmp_path)
    real = Image.linear_gradient("L").resize((64, 32)).convert("RGB")
    deformation = {"joint": [12, 14, .95], "offset": [0, 4], "bbox": [0, 0, 24, 28]}
    failed = deform_hand(real, **deformation)
    assert failed.crop((24, 0, 64, 32)).tobytes() == real.crop((24, 0, 64, 32)).tobytes()
    real.save(tmp_path / "real.png")
    failed.save(tmp_path / "local.png")
    row.update(corrected=_ref(tmp_path / "real.png"), failed=_ref(tmp_path / "local.png"),
               pair_source="local_deformation", deformation={**deformation, "pose_backend": "sdpose",
                                                             "image_sha256": _ref(tmp_path / "real.png")["sha256"]})
    assert "Fused digits" in hand_pair(row)["correction_prompt"]
    row["deformation"]["offset"] = [0, 3]
    with pytest.raises(ValueError, match="reproduce"):
        hand_pair(row)
    row["gate"]["passed"] = False
    with pytest.raises(ValueError, match="verified"):
        hand_pair(row)


def test_cli_preserves_v1_and_excludes_mechanism_smoke_from_v2():
    from scripts.train.train_semantic_feedback_rl import build_parser

    parser = build_parser()
    args = ["distill-v2", "--manifest", "catalog", "--group-id", "g1", "--teacher-dir", "teacher",
            "--teacher-sha", "b"*64, "--method", "residual", "--output", "out", "--review", "review",
            "--teacher-evidence", "evidence", "--updates", "2"]
    assert parser.parse_args(args).gamma == .5
    with pytest.raises(SystemExit):
        parser.parse_args(args + ["--mechanism-smoke"])
    v1 = parser.parse_args(["distill", "--dataset", "d", "--teacher-evidence", "e", "--teacher-lora", "l",
                            "--teacher-sha", "b"*64, "--output", "out", "--mechanism-smoke"])
    assert v1.mechanism_smoke


def test_corrector_study_training_and_exact_resume_with_test_doubles(pipe, tmp_path, monkeypatch):
    from pathlib import Path
    from src.pose_control.qwen21_semantic_rl.checkpoint import LORA_FILENAME

    cfg = load_config(Path("configs/semantic_feedback_rl.yaml"))
    cfg.rl.steps, cfg.rl.gradient_checkpointing, cfg.rollout_group_size = 4, False, 2
    cfg.judge.evaluation_mode, cfg.enable_dynamic_rubric = "group_workspace", False
    cfg.distill.mode = "on_policy"
    cfg.enable_velocity_distillation = cfg.enable_on_policy_distillation = True
    parent = tmp_path / "tiny-parent"
    parent.write_bytes(b"pinned parent")
    cfg.lora.init_from, cfg.lora.init_sha256 = str(parent), sha256_bytes(parent.read_bytes())
    cfg.validate()

    device = "cuda:0" if os.getenv("SEMANTIC_RL_TEST_DEVICE") == "cuda" else "cpu"

    def load(*args, **kwargs):
        model_pipe = Pipeline()
        model_pipe.transformer.to(device)
        return model_pipe, cfg.base_manifest_sha256, "tiny", {}

    monkeypatch.setattr(sft, "load_pipeline", load)
    monkeypatch.setattr(distill_v2_runner, "load_pipeline", load)
    row = _approved(tmp_path)
    dataset = tmp_path / "pairs.jsonl"
    write_correction_data(dataset, [row])
    teacher_dir = tmp_path / "teacher"
    receipt = run_hand_corrector(cfg, dataset=dataset, output=teacher_dir, device=device, steps=1, inference_steps=4)
    assert parent.read_bytes() == b"pinned parent"
    teacher_sha = receipt["checkpoint"]["weights_sha256"]
    with pytest.raises(ValueError, match="checkpoint"):
        Teachers.load(pipe.transformer, cfg, teacher_dir, "a"*64)

    monkeypatch.setattr(distill_v2_runner, "SDPoseWorker", lambda *a, **kw: nullcontext(None))
    monkeypatch.setattr(distill_v2_runner, "load_reward_bank", lambda *a: (None, {"pose_backend": "sdpose"}))
    monkeypatch.setattr(distill_v2_runner, "GroupRewardJudge", lambda *a: None)
    monkeypatch.setattr(correction_group, "build_reward_target", lambda *a, **kw: SimpleNamespace(background=None))
    monkeypatch.setattr(correction_group, "build_anchors", lambda *a, **kw: (
        RegionSpec(TARGET, "p1", "left_hand", True, (40, 50, 400, 500)),))
    monkeypatch.setattr(correction_group.CorrectionGroup, "independent", lambda *a: METRICS)

    def review(self, assets, directory):
        refs = {TARGET: {"matched": True, "detectable": True, "bbox_1000": [40, 50, 400, 500]}}
        if directory.parent.name == "E3-late":
            assert assets[0].path.parent.name.isnumeric()
            return [Review(a, "d"*64, _critique(3), refs, [], {"cache_key": "same-group"}) for a in assets]
        return [Review(a, "d"*64, _critique(4 if a.path.parent.name.startswith(("corrector-", "intervention"))
                                           else 1), refs, [], {}) for a in assets]

    monkeypatch.setattr(correction_group.CorrectionGroup, "review", review)

    def selected(manifests, groups, cfg):
        if groups == ["all"]:
            return [selected(manifests, [f"holdout{i}"], cfg)[0] for i in range(64)]
        group_id, = groups
        file = tmp_path / (group_id + ".png")
        if not file.exists():
            Image.new("RGB", (64, 32), (255, int(group_id[7:]), 0) if group_id.startswith("holdout") else "green").save(file)
        group = {"group_id": group_id, "scene": "single", "target_people": [{}], "prompt": "Follow the pose.", "hw": [32, 64],
                 "source": {**_ref(file), "path": file.name, "upload_class": "test"},
                 "pose": {**row["pose"], "path": "pose.png", "upload_class": "pose_skeleton_render"}}
        return [(group, tmp_path, "catalog-sha")]

    monkeypatch.setattr(distill_v2_runner, "_selected_groups", selected)
    args = dict(cfg=cfg, options=DistillV2("residual", candidates=1), manifests=[], teacher_dir=teacher_dir,
                teacher_sha=teacher_sha, device=device, sdpose_python=None)
    study = tmp_path / "study"
    report = distill_v2_runner.run_v2(**args, output=study, group_ids=["all"], evaluate=True)
    assert report["summary"]["stable"] and len(report["cases"]) == 128
    assert report["summary"]["intervention"]["passed"] == 128
    import runpy
    study_code = runpy.run_path("experiments/semantic-feedback-flow-rl/scripts/sscd_study.py")
    stage = correction_group.CorrectionGroup(pipe, cfg, *selected([], ["holdout0"], cfg)[0][:2],
                                            bank=None, judge=None, policy="tiny", directory=tmp_path / "sweep")
    teachers = Teachers.load(pipe.transformer, cfg, teacher_dir, teacher_sha)
    variants = dict(study_code["variants"]())
    cases = study_code["evaluate"](stage, teachers, 10, variants)
    assert len(cases) == 12 and len({r["rollout_id"] for r in cases.values()}) == 1
    for name, item in cases.items():
        trace = item["arms"]["intervention"]["sampler"]
        if variants[name].timing.window == "late":
            assert item["arms"]["intervention"]["gate"]["target"]["delta"] == 0
            assert not item["arms"]["intervention"]["gate"]["passed"]
        assert trace["method"] == variants[name].method
        assert trace["gamma"] == variants[name].gamma
        assert trace["intervention_indices"] == [dict(early=1, middle=2, late=3)[variants[name].timing.window]]
        assert item["arms"]["intervention"]["budget_sha256"] == item["student_budget_sha256"]
    assert not paired_summary(report["cases"][:126])["stable"]
    case = report["cases"][0]
    for item in report["cases"][::2]:
        item["arms"]["intervention"]["gate"]["passed"] = False
    failed = paired_summary(report["cases"])
    assert failed["corrector_stable"] and not failed["stable"]
    case["arms"]["corrector"]["budget_sha256"] = "different"
    with pytest.raises(ValueError, match="budget"):
        paired_summary(report["cases"])

    evidence, review_path = study / "teacher_evidence.json", tmp_path / "human.json"
    from src.pose_control.qwen21_semantic_rl.teacher_evaluation import require_evidence

    no_errors = tmp_path / "with-clean-group.json"
    no_errors.write_text(json.dumps({**report, "heldout_conditions": [*report["heldout_conditions"], "clean-group"]}))
    review_path.write_text("{}")
    with pytest.raises(ValueError, match="overlap"):
        require_evidence(no_errors, review_path, protocol=report["protocol"], training_conditions={"clean-group"})
    with pytest.raises(ValueError, match="human"):
        require_evidence(evidence, review_path, protocol=report["protocol"], training_conditions=set())
    for method in ("feedback_aligned", "transition"):
        switched = json.loads(evidence.read_bytes())
        switched["protocol"]["method"] = method
        fake = tmp_path / f"{method}.json"
        fake.write_text(json.dumps(switched))
        with pytest.raises(ValueError, match="Intervention"):
            require_evidence(fake, review_path, protocol=switched["protocol"], training_conditions=set())
    review_path.write_text(json.dumps({"approved": True, "evidence_sha256": sha256_bytes(evidence.read_bytes()),
                                       "approved_rollout_ids": [case["rollout_id"]]}))
    args.update(evidence=evidence, review=review_path, evaluate=False)
    with pytest.raises(ValueError, match="overlap"):
        distill_v2_runner.run_v2(**args, output=tmp_path / "leak", group_ids=["holdout0"])
    args["group_ids"] = ["student"]
    first = tmp_path / "first"
    full = tmp_path / "full"
    split = distill_v2_runner.run_v2(**args, output=first, updates=1)
    record = json.loads((first / "update-000001.json").read_bytes())
    assert record["repair_loss"] > 0
    assert record["kd_cuda_ms"] is None if device == "cpu" else record["kd_cuda_ms"] > 0
    assert Path(record["examples"][0]["velocity_residual"]["path"]).is_file()
    assert not (study / "group-000000" / "corrections.jsonl").exists()
    online = load_correction_data(first / "group-000000" / "corrections.jsonl")
    assert len(online) == 2 and all(row["gate"]["passed"] and hand_pair(row) for row in online)
    resumed = distill_v2_runner.run_v2(**args, output=tmp_path / "resumed", updates=2, resume=first / split["checkpoint"])
    uninterrupted = distill_v2_runner.run_v2(**args, output=full, updates=2)
    assert resumed["lora_digest"] == uninterrupted["lora_digest"] != split["lora_digest"]
    teacher = teacher_dir / "hand-corrector" / receipt["checkpoint"]["path"] / LORA_FILENAME
    assert sha256_bytes(teacher.read_bytes()) == teacher_sha
    with pytest.raises(ValueError, match="objective"):
        distill_v2_runner.run_v2(**{**args, "options": replace(args["options"], keep_weight=.2)},
                                 output=tmp_path / "bad", updates=2, resume=first / split["checkpoint"])


def test_group_workspace_binds_eight_student_candidates_and_paired_corrections(pipe, tmp_path, monkeypatch):
    from src.data.canvas_contract import native_pad
    from pathlib import Path
    from src.pose_control.qwen21_semantic_rl.judge.group_reward import GroupRewardJudge
    from tests.test_semantic_rl_group_reward import (
        _make_asset, _make_cli_events, _make_valid_group_response, _matched_for_anchors, _single_anchors,
    )

    cfg = load_config(Path("configs/semantic_feedback_rl.yaml"))
    cfg.enable_dynamic_rubric = False
    cfg.judge.evaluation_mode = "group_workspace"
    cfg.judge.cache_root = str(tmp_path / "cache")
    cfg.validate()
    source = _make_asset(tmp_path, "source", (10, 20, 30))
    pose = _make_asset(tmp_path, "pose", (40, 50, 60), cls="pose_skeleton_render")
    group = {"hw": [320, 256], "group_id": "case-1", "prompt": "Follow the pose.", "target_people": [{}],
             "source": {"path": source.path.name, "upload_class": source.upload_class, "sha256": source.sha256},
             "pose": {"path": pose.path.name, "upload_class": pose.upload_class, "sha256": pose.sha256}}
    anchors = _single_anchors()
    monkeypatch.setattr(correction_group, "build_anchors", lambda *a, **kw: anchors)
    monkeypatch.setattr(correction_group, "build_reward_target", lambda *a, **kw: None)
    monkeypatch.setattr(correction_group, "match_candidate", lambda *a, **kw: _matched_for_anchors(anchors))
    bank = SimpleNamespace(pose=SimpleNamespace(detect=lambda _: {"people": []}))
    calls = []

    def fake_exec(ws, prompt, ev_path, err_path):
        calls.append(len(ws.manifest["read_order"]))
        response = _make_valid_group_response(ws.manifest)
        events = _make_cli_events(ws.judge_workspace, ws.manifest, response, model=cfg.judge.model,
                                  effort=cfg.judge.reasoning_effort)
        ev_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        return events, 0, 1.25, ws.judge_workspace

    judge = GroupRewardJudge(cfg.judge, custom_executor=fake_exec)
    stage = correction_group.CorrectionGroup(pipe, cfg, group, tmp_path, bank=bank, judge=judge,
                                             policy="policy", directory=tmp_path / "session")
    canvas = native_pad((320, 235))
    monkeypatch.setattr(correction_group, "load_target_canvas", lambda g: canvas)
    padded = correction_group.CorrectionGroup(pipe, cfg, group, tmp_path, bank=bank, judge=judge,
                                              policy="policy", directory=tmp_path / "padded")
    assert padded.coverage.shape == (320,)
    torch.testing.assert_close(padded.coverage.reshape(20, 16), canvas.token_valid_coverage())
    assert padded.coverage[14] == 11 / 16 and padded.coverage[15] == 0 and padded.coverage[16] == 1
    assets = [_make_asset(tmp_path, f"sample-{i}", (i + 90, 20, 110)) for i in range(10)]
    before = stage.review(assets[:8], tmp_path / "before")
    after = stage.review(assets[8:], tmp_path / "after")
    assert calls == [8, 2] and [r.image for r in before + after] == assets
    assert len({r.rubric_sha256 for r in before + after}) == 1
    worst = min(before, key=lambda r: r.critique["overall"])
    best = max(after, key=lambda r: r.critique["overall"])
    gate = correction_gate(worst, best, TARGET, METRICS, METRICS, cfg.correction)
    assert gate["passed"] and gate["target"]["discrete_delta"] == 3
    assert gate["target"]["delta"] == pytest.approx(3.15)


@pytest.mark.parametrize("method", ["feedback_aligned", "transition"])
@pytest.mark.parametrize("regional", [True, False])
def test_keep_and_full_field_ablation(pipe, tmp_path, method, regional):
    entry, teachers = _entry(pipe, tmp_path)
    with torch.no_grad():
        pipe.transformer.adapter_parameters()[0].add_(.2)
    # Snapshot a different frozen reference without changing the live rollout policy.
    teachers = replace(teachers, reference=FrozenReference(pipe.transformer.adapter_parameters()))
    with torch.no_grad():
        pipe.transformer.adapter_parameters()[0].fill_(.125)
    opts = DistillV2(method, regional=regional, repair_weight=2., keep_weight=.5)
    loss, log = aligned_loss(pipe, entry, teachers, options=opts, step=0, rng=random.Random(2), error_alpha=2.)
    assert (log["keep_loss"] > 0) == regional
    assert loss.item() == pytest.approx(2 * log["repair_loss"] + .5 * log["keep_loss"])


def test_continuous_ranking_and_severity(pipe, tmp_path):
    t, review, credit = _sample(pipe, tmp_path)
    review.critique["regions"][0].update(score_value=1.35)
    f = _bind(t, review, credit)
    assert f.weights.severity_weight == pytest.approx(1 - 1.35 / 4)
    results = []
    for value in (3.1, 3.75):
        after = replace(review, image=replace(review.image, sha256="b"*64), critique=_critique(4))
        after.critique["regions"][0]["score_value"] = value
        gate = correction_gate(review, after, TARGET, METRICS, METRICS, load_config().correction)
        results.append({"feedback_binding": f.binding, "gate": gate, "arm": "corrector"})
    winner = CorrectionBuffer().add(f, results)
    assert winner.result["gate"]["target"]["delta"] == pytest.approx(2.4)
    assert winner.result["gate"]["target"]["discrete_delta"] == 3


def test_bounded_resampling_and_skips(pipe, tmp_path):
    entry, _ = _entry(pipe, tmp_path)
    policy = entry.feedback.trajectory.rollout.policy_version
    cursor = dict(attempts=0, skipped=0, groups=0)

    def collect(i, item, version):
        assert version == policy
        return SimpleNamespace(entries=[entry] if i == 4 else []), []

    args = (collect, ["group"], policy, DistillV2(resamples=2), cursor, 1, random.Random(2))
    entries, log = distill_v2_runner.sample_update(*args)
    assert log["skipped"] and not entries and cursor == dict(attempts=1, skipped=1, groups=3)
    entries, log = distill_v2_runner.sample_update(*args)
    assert entries == [entry] and log["retries"] == 1 and cursor == dict(attempts=2, skipped=1, groups=5)


def test_archived_feedback_is_off_policy_even_for_matching_sha(tmp_path):
    from src.pose_control.qwen21_semantic_rl.correction_buffer import historical_records

    folder = tmp_path / "group-000000"
    folder.mkdir()
    row = {"status": "negative", "mode": "on_policy", "error_type": "fused_fingers",
           "policy_version": "latest", "severity_weight": .85, "confidence_weight": .92}
    (folder / "buffer.json").write_text(json.dumps({"entries": [row]}))
    saved, = historical_records([tmp_path], min_severity=.75)
    assert saved["mode"] == "off_policy" and saved["group_corpus"] is None
    assert not list(historical_records([tmp_path], statuses={"verified"}))


def test_bind_feedback_skips_tiny_hand_when_min_hand_px_set(pipe, tmp_path):
    hw = (960, 720)
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    s1.mkdir()
    s2.mkdir()
    t_small, _, credit = _sample(pipe, s1)
    small_row = _region(TARGET, "left_hand", 1, error_type="hand_blob", diagnosis="Tiny blur",
                        correction_prompt="Redraw.", bbox=[555, 526, 588, 547])  # ~24x20 px on 720x960
    small_critique = {"regions": [small_row], "overall": 3, "summary": "fixture",
                      "preservation": dict(pose=4, identity=4, clothing=4, background=4)}
    small_review = Review(t_small.image, "r" * 64, small_critique, {}, [{}], {})
    # Opt-in guard skips 24x20 px hand.
    assert bind_feedback(t_small, small_review, credit, teacher_sha="b" * 64, min_confidence=0.6,
                         coverage=torch.ones(16), min_hand_px=40.0, hw=hw) is None
    # Legacy call without min_hand_px remains unchanged.
    assert bind_feedback(t_small, small_review, credit, teacher_sha="b" * 64, min_confidence=0.6,
                         coverage=torch.ones(16)) is not None

    t_norm, _, credit_n = _sample(pipe, s2)
    normal_row = _region(TARGET, "left_hand", 1, error_type="fused_fingers", diagnosis="Fused digits",
                         correction_prompt="Separate fingers.", bbox=[540, 578, 618, 679])  # ~56x97 px on 720x960
    normal_critique = {"regions": [normal_row], "overall": 3, "summary": "fixture",
                       "preservation": dict(pose=4, identity=4, clothing=4, background=4)}
    normal_review = Review(t_norm.image, "r" * 64, normal_critique, {}, [{}], {})
    assert bind_feedback(t_norm, normal_review, credit_n, teacher_sha="b" * 64, min_confidence=0.6,
                         coverage=torch.ones(16), min_hand_px=40.0, hw=hw) is not None
