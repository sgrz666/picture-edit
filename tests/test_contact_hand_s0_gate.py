import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image


GATE = Path(__file__).resolve().parents[1] / "scripts/eval/check_contact_hand_s0_gate.py"


def _payload(root, *, adapted_pck=.3):
    scores = {
        "pose_backend": "sdpose",
        "evaluator": {"estimator": "SDPose-Wholebody", "detector": "YOLO11x"},
        "summary": {
            "baseline": {"images": 12, "person_detected": 12, "eligible_hands": 18,
                         "hand_detected": .5, "hand_pck_010": .2, "wrist_relative": .2},
            "lora": {"images": 12, "person_detected": 12, "eligible_hands": 18,
                     "hand_detected": .7, "hand_pck_010": adapted_pck, "wrist_relative": .21},
        },
    }
    score_path = root / "report/s0-wrist3-fixed-sdpose-smoke-v1/scores.json"
    score_path.parent.mkdir(parents=True)
    score_path.write_text(json.dumps(scores), encoding="utf-8")
    summary = [{"id": f"pair-{index // 3}", "seed": (42, 43, 44)[index % 3], "metrics": {
        "baseline": {"target_mae_0_255": 5., "background_mae_0_255": .1},
        "lora": {"target_mae_0_255": 4., "background_mae_0_255": .15},
    }} for index in range(12)]
    eval_path = root / "output/s0-wrist3-fixed-eval-smoke-v1/summary.json"
    eval_path.parent.mkdir(parents=True)
    eval_path.write_text(json.dumps(summary), encoding="utf-8")
    adapter = root / "output/s0-wrist3-fixed-step100.pt"
    adapter.write_bytes(b"fixed adapter checkpoint")
    manifest = root / "input/val-global-v1/manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}\n", encoding="utf-8")
    adapter_sha = hashlib.sha256(adapter.read_bytes()).hexdigest()
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for row in summary:
        case = eval_path.parent / f"{row['id']}-seed{row['seed']}"
        case.mkdir()
        hashes = {}
        for name in ("source", "target", "baseline", "lora", "edit_mask", "background"):
            image = case / f"{name}.png"
            Image.new("RGB", (4, 4), (10, 20, 30)).save(image)
            hashes[name] = hashlib.sha256(image.read_bytes()).hexdigest()
        receipt = {"id": row["id"], "seed": row["seed"], "comparison_adapter_sha256": adapter_sha,
                   "base_sha256": "ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5",
                   "base_manifest_sha256": manifest_sha, "steps": 40, "mode": "global-local",
                   "adapter_strength": 1., "png_sha256": hashes}
        (case / "verification.json").write_text(json.dumps(receipt), encoding="utf-8")


def test_s0_gate_accepts_complete_improving_receipt(tmp_path):
    _payload(tmp_path)
    out = tmp_path / "gate.json"
    result = subprocess.run([sys.executable, str(GATE), "--root", str(tmp_path), "--out", str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(out.read_text())
    assert receipt["passed"] and all(receipt["checks"].values())
    assert receipt["adapter_sha256"] == hashlib.sha256(b"fixed adapter checkpoint").hexdigest()
    assert receipt["target_mae_delta"] == pytest.approx(-1)
    assert receipt["background_mae_delta"] == pytest.approx(.05)


def test_s0_gate_rejects_reversed_pck(tmp_path):
    _payload(tmp_path, adapted_pck=.1)
    out = tmp_path / "gate.json"
    result = subprocess.run([sys.executable, str(GATE), "--root", str(tmp_path), "--out", str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    receipt = json.loads(out.read_text())
    assert not receipt["passed"] and not receipt["checks"]["pck_improved"]


def test_s0_gate_rejects_wrong_adapter_strength(tmp_path):
    _payload(tmp_path)
    receipt_path = next((tmp_path / "output/s0-wrist3-fixed-eval-smoke-v1").glob("*/verification.json"))
    receipt = json.loads(receipt_path.read_text())
    receipt["adapter_strength"] = .5
    receipt_path.write_text(json.dumps(receipt))
    out = tmp_path / "gate.json"
    result = subprocess.run([sys.executable, str(GATE), "--root", str(tmp_path), "--out", str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    receipt = json.loads(out.read_text())
    assert not receipt["checks"]["receipts_bind_fixed_checkpoint_base_manifest_and_budget"]


def test_s0_gate_rejects_tampered_comparison_image(tmp_path):
    _payload(tmp_path)
    image = tmp_path / "output/s0-wrist3-fixed-eval-smoke-v1/pair-0-seed42/lora.png"
    Image.new("RGB", (4, 4), (250, 250, 250)).save(image)
    out = tmp_path / "gate.json"
    result = subprocess.run([sys.executable, str(GATE), "--root", str(tmp_path), "--out", str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    receipt = json.loads(out.read_text())
    assert not receipt["passed"] and not receipt["checks"]["all_png_hashes_match"]
