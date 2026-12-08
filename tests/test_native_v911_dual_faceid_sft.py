import torch

from scripts.train.train_qwen21_native_full_v911_dual_faceid import face_fm, same_state, validation_failures


def test_face_fm_weights_people_equally_and_excludes_unmatched_source():
    squared = torch.tensor([[[4.0], [9.0], [9.0], [100.0]]])
    mask = torch.tensor([[[1.0, 0, 0, 0], [0, 1.0, 1.0, 0]]])
    assert face_fm(squared, mask, torch.tensor([[True, True]])).item() == 6.5
    assert face_fm(squared, mask, torch.tensor([[True, False]])).item() == 4.0
    assert face_fm(squared, mask, torch.tensor([[False, False]])).item() == 0.0


def test_validation_requires_worst_person_improvement_and_no_swap_regression():
    baseline = dict(
        identity=0.6, worst_person_identity=0.55, binding=0.7, pose=0.9,
        hands=0.6, hands_gesture=0.6, two_person_detection_rate=1.0, background=0.6,
        id_swap_rate=0.0, identity_collapse_rate=0.0, person_count_error=0.0,
    )
    candidate = {**baseline, "identity": 0.62, "worst_person_identity": 0.57}
    assert not validation_failures(candidate, baseline, baseline)
    assert "worst_person_identity" in validation_failures(
        {**candidate, "worst_person_identity": 0.55}, baseline, baseline
    )
    assert "id_swap_rate" in validation_failures(
        {**candidate, "id_swap_rate": 0.04}, baseline, baseline
    )
    assert "identity" in validation_failures(
        {k: v for k, v in candidate.items() if k != "identity"}, baseline, baseline
    )


def test_checkpoint_audit_compares_tensors_and_non_tensor_runtime_state():
    assert same_state(torch.ones(2), torch.ones(2))
    assert not same_state(torch.ones(2), torch.ones(2, dtype=torch.float64))
    assert same_state({"schedules": {"body": 1.0}}, {"schedules": {"body": 1.0}})
    assert not same_state({"schedules": {"body": 1.0}}, {"schedules": {"body": 0.5}})
