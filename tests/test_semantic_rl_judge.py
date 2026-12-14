import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest


def _critique():
    return {
        "regions": [{
            "region_id": "p1.left_hand", "person_id": "p1", "body_part": "left_hand",
            "score": 2, "visibility": "visible", "evaluable": True, "confidence": .85,
            "bbox": [125, 250, 625, 750], "error_type": "extra_finger",
            "visual_evidence": "Six visible digits", "diagnosis": "Extra finger",
            "correction_prompt": "Show five digits on the left hand.",
            "preserve_constraints": ["Keep the sleeve"],
        }],
        "overall": 3,
        "preservation": {"pose": 4, "identity": 3, "clothing": 3, "background": 4},
        "summary": "An otherwise coherent edit",
    }


def _asset(tmp_path, name="synthetic"):
    from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (80, 64), "blue").save(path)
    return ImageAsset.from_file(name, path, "synthetic_qwen_t2i")


class FixtureBackend:
    model = "fixture"
    revision = "fixture-1"
    paid = False

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, **request):
        self.calls.append(request)
        return SimpleNamespace(text=self.replies.pop(0), logprobs=[], usage={}, model=self.model)


def test_schema_separates_missing_abnormal_from_occluded_normal():
    from src.pose_control.qwen21_semantic_rl.judge.schema import validate_critique

    result = _critique()
    row = result["regions"][0]
    row.update(error_type="missing_abnormal", visibility="missing_abnormal", score=1, bbox=None)
    validate_critique(result)
    row.update(visibility="occluded_normal")
    with pytest.raises(ValueError):
        validate_critique(result)
    row.update(error_type="normal_occlusion", evaluable=False, score=None)
    validate_critique(result)
    row.update(score=0)
    with pytest.raises(ValueError):
        validate_critique(result)


def test_exported_schema_matches_the_transport_contract():
    from src.pose_control.qwen21_semantic_rl.judge.schema import CRITIQUE_SCHEMA, RUBRIC_SCHEMA

    path = Path(__file__).resolve().parents[1] / "configs" / "semantic_feedback_rl_judge_schema.json"
    exported = json.loads(path.read_text(encoding="utf-8"))
    assert exported == {"rubric": RUBRIC_SCHEMA, "critique": CRITIQUE_SCHEMA}


def test_explicit_allowlist_refuses_unlisted_upload_before_transport(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec
    from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.schema import CRITIQUE_SCHEMA, validate_critique

    backend = FixtureBackend([])
    backend.paid = True
    cfg = JudgeConfigSpec(cache_root=str(tmp_path / "cache"), allowed_upload_classes=["synthetic_qwen_t2i"])
    client = JudgeClient(cfg, backend, ledger=object())
    denied = ImageAsset("generated", tmp_path / "absent.png", "hi4d", "f" * 64)
    result = client.evaluate("fixture", [denied], schema_name="critique", schema=CRITIQUE_SCHEMA,
                             validator=validate_critique)
    assert result.status == "invalid" and result.error == "upload_not_authorized"
    assert result.data is None and not backend.calls


def test_external_judge_has_no_builtin_real_person_upload_ban(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec
    from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.schema import CRITIQUE_SCHEMA, validate_critique

    class Ledger:
        def reserve(self, **kwargs):
            return kwargs

        def finish(self, reservation, **kwargs):
            return {"cost_cny_upper_bound": 0.0, "usage": kwargs.get("usage") or {}}

    backend = FixtureBackend([json.dumps(_critique())])
    backend.paid = True
    path = tmp_path / "xhs.png"
    Image.new("RGB", (80, 64), "blue").save(path)
    real_person = ImageAsset.from_file("generated", path, "xhs_person_pair")
    client = JudgeClient(JudgeConfigSpec(cache_root=str(tmp_path / "cache")), backend, ledger=Ledger())
    result = client.evaluate("fixture", [real_person], schema_name="critique", schema=CRITIQUE_SCHEMA,
                             validator=validate_critique)
    assert result.status == "ok", result.error
    assert len(backend.calls) == 1


def test_crop_uses_full_image_coordinates_and_strips_embedded_metadata(tmp_path):
    from io import BytesIO
    from src.pose_control.qwen21_semantic_rl.judge.auth import Crop, prepare_images

    image = _asset(tmp_path)
    crop = Crop(image, "p1.left_hand", (125, 250, 625, 750))
    prepared = prepare_images([crop], allowed_classes=("synthetic_qwen_t2i",), external=True)
    assert "p1.left_hand" in prepared[0].label and "125" in prepared[0].label
    with Image.open(BytesIO(prepared[0].png)) as decoded:
        assert decoded.size == (40, 32)
        assert not decoded.info


def test_retries_schema_then_partitions_cache_by_repeat_and_rubric(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.schema import CRITIQUE_SCHEMA, validate_critique

    payload = json.dumps(_critique())
    backend = FixtureBackend(["{}", payload, payload, payload])
    cfg = JudgeConfigSpec(cache_root=str(tmp_path / "cache"), rpm=1000)
    client = JudgeClient(cfg, backend)
    image = _asset(tmp_path)

    def score(index, rubric):
        return client.evaluate("test", [image], schema_name="critique", schema=CRITIQUE_SCHEMA,
                               validator=validate_critique, rubric_sha=rubric, mode=3, repeat_index=index,
                               score_logprobs=True)

    first = score(0, "a" * 64)
    assert first.status == "ok" and first.data["regions"][0]["score_source"] == "discrete"
    assert score(0, "a" * 64).cache_hit
    assert not score(1, "a" * 64).cache_hit
    assert not score(0, "b" * 64).cache_hit
    assert len(backend.calls) == 4


def test_rubric_lock_and_crop_mode_reuse_same_anchors(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.critique import critique_image
    from src.pose_control.qwen21_semantic_rl.judge.rubric import generate_rubric
    from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec

    payload = json.dumps(_critique())
    backend = FixtureBackend([payload, payload])
    client = JudgeClient(JudgeConfigSpec(cache_root=str(tmp_path / "cache"), rpm=1000), backend)
    source, pose, generated = [_asset(tmp_path, role) for role in ("source", "pose", "generated")]
    specs = (RegionSpec("p1.left_hand", "p1", "left_hand", True, (125, 250, 625, 750)),)
    rubric = generate_rubric(client, source, pose, "Follow the pose", specs, dynamic=False)
    left = critique_image(client, rubric, generated, source=source, pose=pose, mode=3)
    right = critique_image(client, rubric, generated, source=source, pose=pose, mode=3, repeat_index=1)
    assert left.rubric_sha == right.rubric_sha == rubric.sha256
    assert [label.split()[0] for label, _ in backend.calls[0]["images"]] == ["source", "pose", "generated", "crop"]


def test_invalid_secret_like_model_output_leaves_no_cache(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec, assert_no_secrets
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.schema import CRITIQUE_SCHEMA, validate_critique

    assert_no_secrets("mask-guided correction")
    response = _critique()
    response["summary"] = "sk-fakevaluenotacredential"
    backend = FixtureBackend([json.dumps(response)])
    client = JudgeClient(JudgeConfigSpec(cache_root=str(tmp_path / "cache")), backend)
    result = client.evaluate("fixture", [_asset(tmp_path)], schema_name="critique", schema=CRITIQUE_SCHEMA,
                             validator=validate_critique)
    assert result.status == "invalid" and result.data is None
    assert "sk-" not in json.dumps(result.record())
    assert all(b"sk-" not in path.read_bytes() for path in Path(client.cache_root).iterdir() if path.is_file())


def test_invalid_schema_attempts_are_all_metered_without_reward(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec
    from src.pose_control.qwen21_semantic_rl.judge.backends import JudgeReply
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.schema import CRITIQUE_SCHEMA, validate_critique

    class PaidFixture:
        paid = True
        model = "deepseek-flash"
        revision = "fixture-1"

        def complete(self, **request):
            return JudgeReply(text="{}", usage={"prompt_tokens": 35, "completion_tokens": 10, "total_tokens": 45})

    client = JudgeClient(JudgeConfigSpec(backend="deepseek", cache_root=str(tmp_path / "cache"), rpm=1000), PaidFixture())
    result = client.evaluate(
        "fixture", [_asset(tmp_path)], schema_name="critique", schema=CRITIQUE_SCHEMA, validator=validate_critique,
    )
    assert (result.status, result.data, result.error, result.attempts) == ("invalid", None, "schema_validation", 3)
    assert client.ledger.summary()["request_count"] == 3
    assert client.ledger.summary()["total_tokens"] == result.usage["total_tokens"] == 135


def test_provider_balance_failure_stops_new_paid_attempts(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec
    from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.schema import CRITIQUE_SCHEMA, validate_critique

    class PaidFixture:
        paid = True
        model = "deepseek-flash"
        revision = "fixture-1"
        calls = 0

        def complete(self, **request):
            self.calls += 1
            raise BackendError("http_402", may_have_billed=False)

    backend = PaidFixture()
    client = JudgeClient(JudgeConfigSpec(backend="deepseek", cache_root=str(tmp_path / "cache"), rpm=1000), backend)
    image = _asset(tmp_path)
    kwargs = dict(schema_name="critique", schema=CRITIQUE_SCHEMA, validator=validate_critique)
    first = client.evaluate("first", [image], **kwargs)
    second = client.evaluate("another case", [image], **kwargs)
    assert first.error == second.error == "http_402"
    assert first.attempts == 1 and second.attempts == 0
    assert first.data is None and second.data is None
    assert backend.calls == 1 and client.ledger.summary()["request_count"] == 1
