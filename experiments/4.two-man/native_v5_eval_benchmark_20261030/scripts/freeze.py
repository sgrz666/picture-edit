"""Freeze completed and independently verified quality-baseline outputs, CPU only."""
import argparse
from collections import Counter
import json
from pathlib import Path

from benchmark import sha256, verify_stage


def verify_lineage(run, stages):
    return (run.get('status') == 'complete' and all(stages[k]['ok'] and
            stages[k]['fingerprint'] == run['stages'].get(k)
            for k in ('geometry', 'prompt', 'generation', 'evaluation')))


def compact_eval(path):
    data = json.loads(path.read_text(encoding='utf8'))
    count, pose, identity = data.get('person_count', {}), data.get('pose', {}), data.get('identity', {})
    return {'person_count': count, 'pose': {'basis': pose.get('basis'), 'assignment': pose.get('assignment'),
            'persons': pose.get('persons'), 'coverage': pose.get('coverage')},
            'identity': identity, 'contact_proxy': data.get('contact_2d_proxy'),
            'new_models': {'sapiens2_pose_5b': {'status': 'unavailable', 'reason': 'not run'},
                           'adaface_r100': {'status': 'unavailable', 'reason': 'not run'}}}


def sample_from_job(campaign, job_path):
    record = json.loads(job_path.read_text(encoding='utf8'))
    job = record['job']
    if record.get('status') != 'complete' or record.get('verified') is not True:
        raise ValueError('job not completed and verified')
    if job['phase'] not in ('smoke', 'formal'):
        raise ValueError('job is outside frozen phase scope')
    run = campaign / 'runs' / f"{job['case']}_{job['resolution']}"
    key = f"{job['mode']}__{job['tag']}"
    runfile = run / f'run_{key}.json'
    run_data = json.loads(runfile.read_text(encoding='utf8'))
    stages = {name: verify_stage(path) for name, path in {
        'geometry': run/'geometry', 'prompt': run/'prompt',
        'generation': run/'generation'/key, 'evaluation': run/'evaluation'/key}.items()}
    if not verify_lineage(run_data, stages):
        failures = {name: value.get('reason', 'fingerprint mismatch') for name,value in stages.items() if not value['ok']}
        raise ValueError(f'stage verification or lineage failed: {failures}')
    request = run_data['request']
    geometry_stage = json.loads((run/'geometry/stage.json').read_text(encoding='utf8'))
    source_refs = {}
    for name in ('source_a', 'source_b', 'interaction'):
        path = Path(request['inputs'][name])
        actual = sha256(path)
        if actual != geometry_stage['identity']['inputs'][name]:
            raise ValueError(f'input hash mismatch: {name}')
        source_refs[name] = {'path': str(path), 'sha256': actual}
    gen_dir, ev_dir = run/'generation'/key, run/'evaluation'/key
    named = {'image': gen_dir/'final_canvas.png', 'scene': run/'geometry/scene.json',
             'geometry': run/'geometry/render/geometry_arrays.npz', 'evaluation': ev_dir/'evaluation.json'}
    named_refs = {k: {'path': str(path), 'sha256': sha256(path)} for k,path in named.items()}
    return {'id': job_path.stem, 'job': job, 'job_sha256': sha256(job_path), 'runfile_sha256': sha256(runfile),
            'inputs': source_refs, 'assets': named_refs,
            'stages': {k: {'fingerprint':v['fingerprint'], 'stage_sha256':v['stage_sha256'],
                           'outputs_verified':len(v['outputs'])} for k,v in stages.items()},
            'existing_metrics': compact_eval(named['evaluation'])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    campaign, root = args.campaign.resolve(), args.project_root.resolve()
    results, rejected = [], []
    for path in sorted((campaign/'jobs').glob('*.json')):
        try:
            results.append(sample_from_job(campaign, path))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            rejected.append({'job': path.name, 'reason': str(error)})
    if not results:
        raise RuntimeError('no completed jobs passed integrity and lineage checks')
    config = json.loads((root/'workflow-v2/config.json').read_text(encoding='utf8'))
    model_refs = {}
    for key in ('dwpose_det_model', 'dwpose_pose_model', 'arcface_model'):
        path = Path(config[key])
        model_refs[key] = {'path': str(path), 'sha256': sha256(path) if path.is_file() else None}
    status = Counter((s['job']['phase'], s['job']['case']) for s in results)
    missing_people = sum(s['existing_metrics']['person_count'].get('whole_image') != 2 for s in results)
    duplicates = sum(bool(s['existing_metrics']['person_count'].get('possible_duplicate_region_assignment')) for s in results)
    regions = sum(s['existing_metrics']['pose'].get('basis') == 'regions' for s in results)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'schema': 'dual_eval_frozen_v1', 'campaign': str(campaign),
                'campaign_freeze_sha256': sha256(campaign/'freeze.json'),
                'campaign_input_index_sha256': sha256(campaign/'input_index.json'),
                'workflow_config_sha256': sha256(root/'workflow-v2/config.json'),
                'existing_models': model_refs, 'samples': results, 'rejected': rejected,
                'warnings': ['old detector output contains aggregate scores but not individual landmark observations',
                             'generated target is not driver RGB ground truth',
                             'existing strict coverage uses 18 requested body slots, not audited valid target denominator',
                             'only two source identities and three driver cases; not population generalization']}
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    summary = {'verified_samples':len(results), 'groups':[{'phase':k[0], 'case':k[1], 'count':v} for k,v in sorted(status.items())],
               'rejected_count':len(rejected), 'whole_image_count_not_two':missing_people,
               'region_fallback':regions, 'possible_duplicate_region_assignment':duplicates,
               'new_models': 'not run', 'manual_review': 'not yet performed'}
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
