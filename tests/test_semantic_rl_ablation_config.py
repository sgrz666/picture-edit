from pathlib import Path

import yaml

from src.pose_control.qwen21_semantic_rl.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_ablation_profiles_cover_every_registered_arm():
    path = ROOT / "configs" / "semantic_feedback_rl_ablations.yaml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert doc["schema"] == "semantic_feedback_rl_ablations_v1"
    for key, prefix, count in (
        ("experiments", "E", 12), ("teacher_arms", "A", 7),
        ("credit_assignment", "B", 5), ("internalization", "C", 6),
    ):
        assert set(doc[key]) == {f"{prefix}{i}" for i in range(count)}
    base = path.with_name(doc["base_config"])
    for entry in doc["experiments"].values():
        cfg = load_config(base, overrides=entry.get("config_overrides"))
        assert not cfg.enable_velocity_distillation
    assert doc["teacher_arms"]["A5"]["references"] == ["source", "pose", "failed"]
    assert doc["internalization"]["C4"]["config_overrides"]["distill"]["mode"] == "on_policy"
