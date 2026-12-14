"""Build note-disjoint native dual catalogs in one SDPose session."""
import json
import random
from pathlib import Path
from PIL import Image
from scripts.audit import sdpose_prompt_geom_audit as geom
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_semantic_rl.catalog import build_catalog, load_frame
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.source_foreground import PersonForegroundSegmenter

sd = Path('/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python')
data = Path('/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2')
fallback = Path('/data/shangguanrz/datasets/xiaohongshu(two)/frames/geometry/skeleton/sdpose_2d_kp')
config = 'configs/semantic_feedback_rl_group_reward.yaml'

def main():
    cfg = load_config(config)
    rows = [json.loads(s) for s in (data.parent/'pairs/pairs.jsonl').read_text().splitlines()]
    random.Random(42).shuffle(rows)
    used, ids, holdout = set(), [], []
    seg = PersonForegroundSegmenter(Path('/data/shangguanrz/models/home-models/ultralytics/yolo11x-seg.pt'),
        '4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c', device='cuda:0')
    with SDPoseWorker(sd, device='cuda:0') as worker:
        for r in rows:
            s = r['screen']
            if not (s.get('meets_rl_gates') or s.get('source') == 'rl_std'):
                continue
            if (s.get('face_sim') or 0) < .38 or (s.get('bg_sim') or 0) < .55 or s.get('l1_bg', 999) > 45:
                continue
            key, note = r['pair_id'], r['note_id']
            if key in used or note.startswith(('6a7c69ac', '692ecf82')):
                continue
            with Image.open(r['source_rgb_path']) as im:
                if im.width * im.height > 950000:
                    continue
            folder = data/'results'/key/'prompt'
            if not (folder/'prompt_meta.json').is_file():
                continue
            m = json.loads((folder/'prompt_meta.json').read_bytes())
            p = (folder/'generation_prompt.txt').read_bytes()
            desc = (folder/'hand_description.txt').read_text().strip()
            if ('Q4_K_M' not in m['model'] or m['target_rgb_path'] != r['target_rgb_path']
                    or sha256_bytes(p) != m['prompt_sha256'] or desc not in p.decode()
                    or not 50 <= len(desc.split()) <= 240):
                continue
            kp = geom.resolve_kp_path(r['target_rgb_path'], {}, fallback)
            if not kp:
                continue
            raw = kp.read_bytes()
            facts = geom.extract_pose_facts(json.loads(raw))
            if not facts or facts['ambiguous_lr'] or geom.check_prompt_geometry(desc, facts)['status'] != 'PASS':
                continue
            src = Path(r['source_rgb_path'])
            m.update(geom_status='PASS', geom_check_version='sdpose_geom_v22',
                     keypoints_json=str(kp), keypoints_sha256=sha256_bytes(raw))
            try:
                doc = build_catalog(Path('conditions')/key, cfg=cfg, base_sha=cfg.base_manifest_sha256,
                    group_id=key, prompt=p.decode().strip(), upload_class='xiaohongshu_real_person_rgb',
                    source=load_frame(src, sha256_bytes(src.read_bytes()), r['source_frame_id']),
                    target=load_frame(r['target_rgb_path'], m['target_sha256'], r['target_frame_id']),
                    worker=worker, segmenter=seg, provenance=dict(pair=r, prompt_meta=m))
            except ValueError as exc:
                if not str(exc).startswith(('A dual interaction', 'Source and target frames',
                                            'The condition must identify at most two target SDPose people')):
                    raise
                print('excluded', key, exc)
                continue
            if doc['background']['status'] != 'aligned':
                continue
            used.add(key)
            ids.append((note, key))
            print(len(ids), key, doc['hw'])
    notes = list(dict.fromkeys(note for note, key in ids))
    assert len(notes) >= 4, len(notes)
    locked = set(notes[:min(32, len(notes)//2)])
    train = [key for note, key in ids if note not in locked]
    for note, key in ids:
        if note in locked:
            holdout.append(key)
            locked.remove(note)
    print('train', len(train), 'holdout', len(holdout))
    with open('pool.json', 'x') as f:
        json.dump(dict(train=train, holdout=holdout), f, indent=2)

if __name__ == '__main__':
    main()
