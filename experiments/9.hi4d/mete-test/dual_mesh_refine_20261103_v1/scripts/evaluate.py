from __future__ import annotations
from pathlib import Path
import numpy as np

METRICS = ['mean_positive_depth_m', 'root_mpjpe_mm', 'absolute_mpjpe_mm',
           'pelvis_vector_error_mm', 'e2e_pck10']


def coverage(rows):
    gt = sum(row['gt_joint_count'] for row in rows)
    hits05 = sum(row.get('pck05_hits', 0) for row in rows)
    hits10 = sum(row['pck10_hits'] for row in rows)
    result = {'frames': len(rows), 'gt_joint_count': gt, 'pck05_hits': hits05, 'pck10_hits': hits10,
              'e2e_pck05': hits05 / gt if gt else None, 'e2e_pck10': hits10 / gt if gt else None}
    for key in ('root_mpjpe_mm', 'absolute_mpjpe_mm', 'pelvis_vector_error_mm',
                'mean_positive_depth_m', 'penetrating_vertex_rate_2mm', 'penetrating_p95_m'):
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = {'n': len(values), 'mean': float(np.mean(values)) if values else None,
                       'p95': float(np.percentile(values, 95)) if values else None}
    exceeding = [bool(row['max_penetration_over_5mm']) for row in rows
                 if row.get('max_penetration_over_5mm') is not None]
    result['max_penetration_over_5mm_frame_rate'] = float(np.mean(exceeding)) if exceeding else None
    depths = np.asarray([value for row in rows for value in row.get('_penetrating_depths', [])], float)
    result['penetrating_p95_m_pooled_vertices'] = float(np.percentile(depths, 95)) if len(depths) else None
    return result


def paired_bootstrap(full_rows, initial_rows, metric, group_key, seed=20261103, repetitions=10000):
    full = {row['id']: row for row in full_rows}
    initial = {row['id']: row for row in initial_rows}
    ids = sorted(set(full) & set(initial))
    pairs = [(full[i], initial[i]) for i in ids
             if full[i].get(metric) is not None and initial[i].get(metric) is not None]
    if not pairs:
        return {'n': 0, 'actor_clusters': 0, 'mean_delta': None, 'ci95': None,
                'direction': 'joint-full minus selected-init'}
    deltas = np.asarray([a[metric] - b[metric] for a, b in pairs], float)
    groups = {}
    for (a, _), delta in zip(pairs, deltas):
        groups.setdefault(a[group_key], []).append(float(delta))
    names = sorted(groups)
    if len(names) < 2:
        return {'n': len(deltas), 'actor_clusters': len(names), 'mean_delta': float(deltas.mean()),
                'ci95': None, 'direction': 'joint-full minus selected-init',
                'estimator': 'insufficient actor clusters for a non-degenerate bootstrap interval'}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(repetitions):
        sampled = rng.choice(names, len(names), replace=True)
        values = np.concatenate([groups[name] for name in sampled])
        boot.append(float(values.mean()))
    return {'n': len(deltas), 'actor_clusters': len(names), 'mean_delta': float(deltas.mean()),
            'ci95': np.percentile(boot, [2.5, 97.5]).tolist(),
            'direction': 'joint-full minus selected-init',
            'estimator': 'per-frame paired delta; bootstrap resamples actor clusters and retains all frames in each sampled cluster'}


def metric_gates(intervals):
    return {'mean_positive_depth_m': intervals['mean_positive_depth_m'][1] < 0.,
            'root_mpjpe_mm': intervals['root_mpjpe_mm'][1] <= 5.,
            'absolute_mpjpe_mm': intervals['absolute_mpjpe_mm'][1] <= 5.,
            'pelvis_vector_error_mm': intervals['pelvis_vector_error_mm'][1] <= 5.,
            'e2e_pck10': intervals['e2e_pck10'][0] >= -.005}


def coverage_gate(valid_by_arm, state_rows_by_arm, total):
    required = {'selected-init', 'reproj-only', 'collision-only', 'joint-full'}
    return (total == 127 and required <= set(valid_by_arm) and required <= set(state_rows_by_arm) and
            all(state_rows_by_arm[arm] == total for arm in required) and
            valid_by_arm['selected-init'] >= 125 and
            valid_by_arm['joint-full'] >= valid_by_arm['selected-init'])


def frame_path(arm, split, frame_id, run_root, baseline_root):
    root = Path(baseline_root) if arm == 'selected-init' else Path(run_root)
    return root / arm / split / frame_id


def score_gt_frame(record, geometry, status):
    from itertools import combinations, permutations
    from common import SMPL_IDS, project
    gt_xy = np.asarray(record['gt_xy'], float)
    gt_valid = np.asarray(record['gt_valid'], bool)
    gt_boxes = np.asarray(record['gt_boxes'], float)
    if gt_xy.shape != (2, 12, 2) or gt_valid.shape != (2, 12) or gt_boxes.shape != (2, 4):
        raise ValueError('Expected two people and twelve named joints with GT boxes')
    scales = np.linalg.norm(gt_boxes[:, 2:] - gt_boxes[:, :2], axis=1)
    if (scales <= 0).any():
        raise ValueError('Degenerate ground truth boxes')
    result = {'id': record['id'], 'split': record['split'], 'pair': record['pair'],
              'category': record['category'], 'status': status,
              'gt_joint_count': int(gt_valid.sum()), 'pck05_hits': 0, 'pck10_hits': 0,
              'e2e_pck05': 0., 'e2e_pck10': 0., 'root_mpjpe_mm': None, 'absolute_mpjpe_mm': None,
              'pelvis_vector_error_mm': None, 'mean_positive_depth_m': None,
              'penetrating_vertex_rate_2mm': None, 'penetrating_p95_m': None,
              'max_penetration_over_5mm': None}
    if status != 'ok':
        return result
    joints = np.stack([np.asarray(geometry[f'person{i}_joints'], float) for i in range(2)])
    vertices = np.stack([np.asarray(geometry[f'person{i}_vertices'], float) for i in range(2)])
    predicted = np.stack([project(person[SMPL_IDS], np.asarray(record['K'], float)) for person in joints])
    costs = np.zeros((2, len(predicted)))
    for g in range(2):
        for p in range(len(predicted)):
            errors = np.linalg.norm(predicted[p] - gt_xy[g], axis=1) / scales[g]
            errors = np.where(np.isfinite(errors), errors, 2.)
            costs[g, p] = float(errors[gt_valid[g]].mean()) if gt_valid[g].any() else 2.
    candidates = []
    for gt_order in combinations(range(2), 2):
        for pred_order in permutations(range(len(predicted)), 2):
            matches = list(zip(gt_order, pred_order))
            candidates.append((sum(costs[g, p] for g, p in matches), matches))
    matches = min(candidates)[1]
    assignment = [None, None]
    normalized = []
    root_errors, absolute_errors = [], []
    for g, p in matches:
        assignment[g] = p
        errors = np.linalg.norm(predicted[p] - gt_xy[g], axis=1) / scales[g]
        normalized.extend(errors[gt_valid[g]].tolist())
        pred_xyz = joints[p][SMPL_IDS]
        reference_xyz = np.asarray(record['gt_xyz'][g], float)
        reference_pelvis = np.asarray(record['gt_pelvis'][g], float)
        root_errors.extend((1000 * np.linalg.norm(pred_xyz - joints[p, 0] -
                                                  reference_xyz + reference_pelvis, axis=1)).tolist())
        absolute_errors.extend((1000 * np.linalg.norm(pred_xyz - reference_xyz, axis=1)).tolist())
    normalized = np.asarray(normalized, float)
    result['pck05_hits'] = int((normalized < .05).sum())
    result['pck10_hits'] = int((normalized < .1).sum())
    result['e2e_pck05'] = result['pck05_hits'] / result['gt_joint_count'] if result['gt_joint_count'] else None
    result['e2e_pck10'] = result['pck10_hits'] / result['gt_joint_count'] if result['gt_joint_count'] else None
    result['root_mpjpe_mm'] = float(np.mean(root_errors)) if root_errors else None
    result['absolute_mpjpe_mm'] = float(np.mean(absolute_errors)) if absolute_errors else None
    pa, pb = joints[assignment[0], 0], joints[assignment[1], 0]
    reference = np.asarray(record['gt_pelvis'], float)
    result['pelvis_vector_error_mm'] = float(1000 * np.linalg.norm((pb - pa) - (reference[1] - reference[0])))
    from collision import bidirectional_collision
    queries, penetration = bidirectional_collision(vertices, np.asarray(geometry['faces']), 2.)
    result.update(penetration)
    depths = np.concatenate([np.asarray(query['penetration_depth']) for query in queries])
    result['_penetrating_depths'] = depths[depths > 0].tolist()
    return result


def build_summary(frame_rows, total=127):
    arms = ['selected-init', 'reproj-only', 'collision-only', 'joint-full']
    summaries = {}
    for arm in arms:
        rows = [row for row in frame_rows if row['arm'] == arm]
        summaries[arm] = {'overall': coverage(rows), 'valid_two_person_frames': sum(row['status'] == 'ok' for row in rows),
                          'state_rows': len(rows)}
        for field in ('split', 'category'):
            summaries[arm][field] = {value: coverage([row for row in rows if row[field] == value])
                                     for value in sorted({row[field] for row in rows})}
    full = [row for row in frame_rows if row['arm'] == 'joint-full']
    initial = [row for row in frame_rows if row['arm'] == 'selected-init']
    paired = {metric: paired_bootstrap(full, initial, metric, 'pair') for metric in METRICS}
    intervals = {metric: paired[metric]['ci95'] for metric in METRICS}
    gates = metric_gates(intervals) if all(value is not None for value in intervals.values()) else {}
    valid = {arm: summaries[arm]['valid_two_person_frames'] for arm in summaries}
    state_rows = {arm: summaries[arm]['state_rows'] for arm in summaries}
    gates['coverage'] = coverage_gate(valid, state_rows, total)
    complete = all(gates.values()) and len(gates) == 6
    return {'schema': 'dual_mesh_evaluation_v1', 'total_denominator': total,
            'summaries': summaries, 'paired': paired, 'gates': gates,
            'promotion_pass': complete, 'rows': frame_rows}


REQUIRED_PROBES = ('sphere_signed_scale', 'reversed_winding', 'artificial_deeper_overlap',
                   'swapped_observations', 'missing_candidate', 'duplicate_candidate')


def selection_gap(selection_records):
    return [row['id'] for row in selection_records if row['status'] != 'ok']


def probe_status(saved):
    return {name: saved.get(name) is True for name in REQUIRED_PROBES}


def render_conclusion(intervals, deltas):
    interval = intervals.get('mean_positive_depth_m')
    if interval is None:
        return '指标功效不足：平均正穿透深度缺少可用的演员组 bootstrap 区间，点估计不能解释为确定胜出。'
    delta = deltas['mean_positive_depth_m']
    if interval[1] < 0:
        return f'完整臂取得统计上可分辨的穿透下降：配对差 {delta:.9g} m，95% CI {interval}。'
    return f'尚未证明穿透下降：配对差 {delta:.9g} m，95% CI {interval}。'


def render_report(summary, selection_records, probes):
    deltas = {key: value['mean_delta'] for key, value in summary['paired'].items()}
    intervals = {key: value['ci95'] for key, value in summary['paired'].items()}
    lines = ['# MultiHMR 双人联合精修最终报告', '', render_conclusion(intervals, deltas), '',
             f'- 状态分母：{summary["total_denominator"]}',
             f'- 自动选人不足两可靠候选的帧：{selection_gap(selection_records)}',
             f'- 量尺、交换、缺失候选和重复实例反向探针：{probes}',
             f'- 四臂与覆盖率门：{summary.get("gates", {})}',
             f'- 接生产结论：{summary["promotion_pass"]}', '',
             '所有差值均为 joint-full − selected-init；各臂、分场景结果和逐帧残差见 results.json 与 metrics.csv。',
             '穿透是双向顶点—网格近似，不是三角面相交体积；样本区间功效不足时只保留实验结论。']
    return '\n'.join(lines) + '\n'


def analysis_summary(frame_rows, total):
    arms = ['selected-init', 'reproj-only', 'collision-only', 'joint-full']
    present = [arm for arm in arms if any(row['arm'] == arm for row in frame_rows)]
    summaries = {arm: {'overall': coverage([row for row in frame_rows if row['arm'] == arm]),
                       'valid_two_person_frames': sum(row['status'] == 'ok' for row in frame_rows if row['arm'] == arm),
                       'state_rows': sum(row['arm'] == arm for row in frame_rows)} for arm in present}
    full = [row for row in frame_rows if row['arm'] == 'joint-full']
    initial = [row for row in frame_rows if row['arm'] == 'selected-init']
    paired = {metric: paired_bootstrap(full, initial, metric, 'pair') for metric in METRICS}
    return {'schema': 'dual_mesh_subset_analysis_v1', 'total_denominator': total,
            'summaries': summaries, 'paired': paired, 'gates': {}, 'promotion_pass': False}


def public_row(row):
    return {key: value for key, value in row.items() if not key.startswith('_')}


def main():
    import argparse
    import csv
    import json
    from pathlib import Path
    from common import ARMS, read_json, write_json_xb
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--source-request', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--baseline-root', type=Path)
    parser.add_argument('--probes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--analysis-only', action='store_true')
    args = parser.parse_args()
    if args.split and not args.analysis_only:
        raise ValueError('Subset evaluation must use --analysis-only')
    source, source_sha = read_json(args.source_request)
    records = [row for row in source['records'] if args.split is None or row['split'] == args.split]
    selection, selection_sha = read_json(args.request.parent / 'selected.json')
    selected_by_id = {row['id']: row for row in selection['records']}
    baseline_root = args.baseline_root or args.run_root
    rows = []
    for arm in args.arms:
        for record in records:
            saved = None
            status = selected_by_id[record['id']]['status']
            frame = frame_path(arm, record['split'], record['id'], args.run_root, baseline_root)
            try:
                if (frame / 'metrics.json').is_file():
                    saved, _ = read_json(frame / 'metrics.json')
                    status = saved.get('status', 'error')
                elif status == 'ok':
                    status = 'missing'
                if status == 'ok':
                    with np.load(frame / 'geometry.npz', allow_pickle=False) as geometry:
                        row = score_gt_frame(record, geometry, status)
                else:
                    row = score_gt_frame(record, None, status)
            except Exception as exc:
                row = score_gt_frame(record, None, 'error')
                row['error'] = f'{type(exc).__name__}: {exc}'
            row['arm'] = arm
            if saved is not None:
                row['config_sha256'] = saved.get('config_sha256')
            rows.append(row)
    summary = (analysis_summary(rows, len(records)) if args.analysis_only
               else build_summary(rows, total=127))
    probes = probe_status(read_json(args.probes)[0] if args.probes.is_file() else {})
    incomplete = any(row['status'] in ('missing', 'error') for row in rows)
    summary['probe_status'] = probes
    summary['source_request_sha256'] = source_sha
    summary['selection_sha256'] = selection_sha
    if args.analysis_only:
        summary['status'] = 'incomplete' if incomplete else 'analysis_complete'
        success = not incomplete
    else:
        summary['promotion_pass'] = bool(summary['promotion_pass'] and all(probes.values()) and not incomplete)
        summary['status'] = 'incomplete' if incomplete else ('ok' if summary['promotion_pass'] else 'gate_failure')
        success = summary['promotion_pass']
    public = [public_row(row) for row in rows]
    result = dict(summary, rows=public)
    write_json_xb(args.output / 'results.json', result)
    write_json_xb(args.output / 'summary.json', {key: value for key, value in result.items() if key != 'rows'})
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'metrics.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in public for key in row}))
        writer.writeheader(); writer.writerows(public)
    report_path = args.output / 'report/FINAL.md'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('x', encoding='utf-8') as stream:
        stream.write(render_report(summary, selection['records'], probes))
    print(json.dumps({'status': summary['status'], 'promotion_pass': summary['promotion_pass'],
                      'gates': summary.get('gates', {}), 'probes': probes}))
    return 0 if success else 2


if __name__ == '__main__':
    raise SystemExit(main())
