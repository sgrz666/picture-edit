"""No CLI, model loading or training. Check restart boundaries and prior accounting."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
from src.pose_control.qwen21_semantic_rl.config import sha256_bytes


def test_resume_cursor_checks_policy_and_health(tmp_path):
    from src.pose_control.qwen21_semantic_rl.spatial_rl import _resume_skips
    from pilot_pool import config
    from src.pose_control.qwen21_semantic_rl.config import load_config
    cfg = load_config(config)
    cfg.rl.max_skipped_batches = 12
    cfg.rl.shuffle_pool = cfg.rl.require_hand_signal = True
    checkpoint = tmp_path/'checkpoint-000003'
    selected = [({'group_id':'g'},tmp_path,'digest')]
    batch = tmp_path/'batch-0003'
    (batch/'g').mkdir(parents=True)
    marker = dict(step=3, policy_version='p', run_signature='signature',
                  extra=dict(next_batch_index=3,skipped_batches=0))
    skip = batch/'skipped.json'
    skip.write_text(json.dumps(dict(policy='p',step=3,skipped_before=0,reason='no_hand_or_interaction_signal')))
    credit = batch/'g/credit.json'
    credit.write_text(json.dumps(dict(policy_version='p',group_id='g',config_signature='signature',
        region_ids=['p1:left_hand'], region_statistics={'active_regions':[False]})))
    def pins():
        return [(sha256_bytes(skip.read_bytes()),sha256_bytes(credit.read_bytes()))]
    saved=pins()
    assert _resume_skips(checkpoint, marker, selected, cfg, saved) == (4,1)
    skip.write_text(skip.read_text().replace('"p"','"wrong"'))
    for proof in (saved,pins()):
        with pytest.raises(ValueError):
            _resume_skips(checkpoint, marker, selected, cfg, proof)


def test_gate_requires_finite_paired_coverage():
    from pilot_50 import verify_holdout
    keys=('identity_cosine','pose_oks','background')
    metrics={k:dict(measured_groups=4,mean=0.) for k in keys}
    summary=dict(parent=metrics, u5=metrics, u5_minus_parent={k:dict(v) for k,v in metrics.items()})
    verify_holdout(summary,'u5')
    for change in (dict(mean=float('nan')),dict(mean=-.031),dict(measured_groups=3)):
        summary['u5_minus_parent']['background']={**metrics['background'],**change}
        with pytest.raises(RuntimeError,match='holdout'):
            verify_holdout(summary,'u5')


def test_check_only_default(monkeypatch):
    import recovery
    calls=[]
    monkeypatch.setattr(recovery,'preflight',lambda: calls.append('checked'))
    monkeypatch.setattr(recovery,'launch',lambda *a: pytest.fail('must not train'))
    recovery.main([])
    assert calls==['checked']
