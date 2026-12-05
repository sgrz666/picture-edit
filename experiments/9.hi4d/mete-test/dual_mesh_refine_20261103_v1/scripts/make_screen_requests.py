from __future__ import annotations
import argparse
import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_json, write_json_xb

LEARNING_RATES = (0.001, 0.003)
COLLISION_WEIGHTS = (1.0, 5.0, 20.0)


def screen_requests(base):
    configs = []
    for learning_rate in LEARNING_RATES:
        for collision_weight in COLLISION_WEIGHTS:
            request = copy.deepcopy(base)
            request['optimization']['learning_rate'] = float(learning_rate)
            request['optimization']['collision_weight'] = float(collision_weight)
            configs.append({'config_id': f'lr{learning_rate:g}_cw{collision_weight:g}',
                            'request': request})
    return configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    base, _ = read_json(args.request)
    configs = screen_requests(base)
    manifest = []
    for config in configs:
        path = args.output_dir / f'request_{config["config_id"]}.json'
        write_json_xb(path, config['request'])
        manifest.append({'config_id': config['config_id'], 'request': str(path.resolve())})
    write_json_xb(args.manifest, {'schema': 'dual_mesh_screen_manifest_v1',
                                'configurations': manifest, 'candidate_ids': []})


if __name__ == '__main__':
    main()
