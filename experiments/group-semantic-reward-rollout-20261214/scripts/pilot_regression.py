"""Recompile frozen 1344 scores and check actual loss gradients without invoking the judge."""
import json
import torch
from pilot_trust import pair, read
from pilot_pool import config
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.catalog import load_background
from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors
from src.pose_control.qwen21_semantic_rl.judge.group_reward import (
    compile_expected_scores, adapt_group_to_critiques, fuse_score_and_rank_advantages,
    rank_reward_tensor_for_regions)
from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit, severe_protection_tokens
from src.pose_control.qwen21_semantic_rl.rewards import severe_regions, judge_reward_dimensions
from src.pose_control.qwen21_semantic_rl.advantage import global_advantages
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

cfg = load_config(config)
folder = pair/'review02/group'
results = folder/'judge_results'
doc = read(folder/'credit.json')
catalog = read(pair/'catalog/manifest.json')
hw = tuple(doc['hw'])
support = load_background(pair/'catalog', catalog).support
anchors = build_anchors(catalog['groups'][0]['target_people'], hw=hw, cfg=cfg.region)
raw = results/'response_validated.json'
scores = compile_expected_scores(read(raw), score_mode='expected', strict_anatomy_gate=True,
                                 protocol_version=cfg.judge.group_reward.protocol)
rank = read(results/'rankings.json')
crit, ids = adapt_group_to_critiques(scores, rank,
    candidate_mapping=read(folder/'private/candidate_mapping.json')['mapping'], anchors=anchors,
    rubric_sha256=doc['candidates'][0]['critique']['rubric_sha'], cache_key=doc['group_reward']['cache_key'],
    cache_hit=True, latency_s=0, attempts=1, usage=None,
    expected_asset_shas=[sha256_bytes((pair/f'rollout/{i:04d}/image.canvas.png').read_bytes()) for i in range(8)])
credits, protected, rewards, body = [], [], [], []
for cid, result, old in zip(ids, crit, doc['candidates'], strict=True):
    d = result.data
    assert cid == old['critique']['data']['group_candidate_id']
    ref = old['reference_regions']
    credits.append(build_spatial_credit(anchors, ref, d, hw=hw, cfg=cfg.region, background_support=support))
    protected.append(severe_protection_tokens(anchors, ref, d, hw=hw, cfg=cfg.region))
    body.append(severe_protection_tokens([a for a in anchors if a.region_id=='p2:body'], ref, d, hw=hw, cfg=cfg.region))
    rewards.append({**old['global_rewards'], **judge_reward_dimensions(d)})
names = credits[0].region_ids
masks = torch.stack([c.masks for c in credits])
values = torch.stack([c.scores for c in credits])
severe = torch.tensor([severe_regions(c.data, names) for c in crit], dtype=torch.bool)
adv, stats = fuse_score_and_rank_advantages(values, rank_reward_tensor_for_regions(rank, names, ids),
    score_mode='expected', lambda_rank=0., min_valid=cfg.region.min_valid, std_floor=cfg.region.std_floor,
    severe_mask=severe)
blocked = severe & values.isfinite() & (masks.sum(-1)>0)
protected = torch.stack(protected) | (blocked[:,:,None] & (masks>0)).any(1)
masks = masks * torch.tensor(stats['active_regions']).view(1,-1,1)
adv = adv.masked_fill(severe & (adv>0), 0.)
g, _ = global_advantages([rewards], cfg.rl.global_weights)
x = torch.zeros_like(masks[:, 0], requires_grad=True)
r, a = spatial_policy_loss(x, x.detach(), masks, adv, g[0], cfg=cfg.rl,
    severe_regions=blocked, severe_tokens=protected,
    region_ids=names)
(cfg.rl.lambda_region*r + cfg.rl.lambda_global*a).backward()
report = dict(response_sha=sha256_bytes(raw.read_bytes()), active=[n for n,v in zip(names, adv.T) if v.any()],
              candidates={})
for i, cid in enumerate(ids):
    item = dict(global_adv=float(g[0,i]), body=int(body[i].sum()), protected=int(protected[i].sum()),
                reinforced=int((x.grad[i][protected[i]]<0).sum()), hand=credits[i].reasons['p2:left_hand'],
                clean=list(credits[i].reasons.values()).count('candidate_prior_clean'))
    print(cid, item)
    report['candidates'][cid] = item
    assert not item['reinforced'] and torch.isfinite(x.grad[i]).all()
    if cid in ('C01','C04','C05'):
        assert item['body'] > 0
    if cid in ('C01','C05'):
        assert item['hand'] == 'extra_hand_within_person'
assert 'p2:left_hand' in report['active'] and report['candidates']['C07']['hand']=='candidate_prior_clean'
with open('regression_full.json','x') as f:
    json.dump(report, f, indent=2)
