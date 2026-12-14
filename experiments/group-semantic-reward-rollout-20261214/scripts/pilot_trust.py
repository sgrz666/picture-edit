"""Replay the same historical one-step change on a second frozen group."""
import json
from pathlib import Path
import torch
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.catalog import prepare_rollout_inputs
from src.pose_control.qwen21_semantic_rl.conditioning import encode_condition
from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline
from src.pose_control.qwen21_semantic_rl.lora import load_lora_weights
from src.pose_control.qwen21_semantic_rl.sampler import TokenReplay, replay_transition
from src.pose_control.qwen21_semantic_rl.flow_sde import token_replay_parity_error
from src.pose_control.qwen21_semantic_rl.spatial_loss import gaussian_reference_kl
from src.pose_control.qwen21_semantic_rl.score_rollout import verify_rollout
from src.pose_control.qwen21_semantic_rl.spatial_rl import _selected_groups

root = Path.cwd().parent
pair = root / 'pair-review-20261214T114607Z'
trial = root / 'exp-20261214T141500/runs/spatial-rl-u1'
parent_sha = 'fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0'
child_sha = '536f3c68dbfa0c6b24b826a963488c98fac00f528ac44a27aa088a53d1eccb02'

def read(p):
    return json.loads(p.read_bytes())

def check(p, digest):
    marker = read(p.parent / '.commit.json')
    assert marker.pop('commit_sha256') == sha256_json(marker)
    assert marker['files'][p.name] == digest == sha256_bytes(p.read_bytes())

@torch.no_grad()
def main():
    cfg = load_config(pair/'input/rollout.json')
    assert cfg.lora.init_sha256 == parent_sha
    check(Path(cfg.lora.init_from), parent_sha)
    child = trial/'checkpoint-000001/pytorch_lora_weights.safetensors'
    check(child, child_sha)
    assert read(trial/'config.json')['lora']['init_sha256'] == parent_sha
    catalog = pair/'catalog'
    (group, _, _), = _selected_groups([catalog/'manifest.json'], ['author3_video_rl_vpair_1344_6a7c69ac'], cfg)
    frozen = verify_rollout(pair/'rollout', group, cfg)
    refs, canvas = prepare_rollout_inputs(catalog/'source.png', catalog/'pose.png', Path.cwd())
    print('Loading parent for frozen replay')
    pipe, base, policy, _ = load_pipeline(cfg, 'cuda:0')
    assert policy == frozen.policy
    cond = encode_condition(pipe, group['prompt'], refs, target_hw=canvas.canvas_hw, base_sha256=base)
    states = []
    for i in range(8):
        path = pair/f'rollout/{i:04d}/trajectory.pt'
        data, = torch.load(path, map_location='cpu', weights_only=True)['replay']
        row = TokenReplay(**data)
        logp, mean, var = replay_transition(pipe.transformer, cond, row, policy, noise_level=row.noise_level)
        err = token_replay_parity_error(logp, row.old_log_prob_tokens.to(logp.device))
        assert err <= cfg.rl.replay_tolerance
        states.append((row, mean, var, err))
    load_lora_weights(pipe.transformer, child, sha256=child_sha)
    kl = []
    for row, old, var, err in states:
        _, new, v = replay_transition(pipe.transformer, cond, row, policy, noise_level=row.noise_level)
        assert float(v) == float(var)
        kl.append(float(gaussian_reference_kl(new, old, v)))
    other = [r['kl'] for r in read(trial/'update-000001.json')['post_update']['records']]
    assert len(other) == 8 and all(0 < x < float('inf') for x in kl + other)
    report = dict(parent=parent_sha, child=child_sha, kl1344=kl, kl1351=other,
                  parity=max(s[-1] for s in states), optimizer_steps=0,
                  limits=dict(max_kl=max(kl+other), lr_factor=0.5))
    print(report)
    with open('trust.json', 'x') as f:
        json.dump(report, f, indent=2)

if __name__ == '__main__':
    main()
