from __future__ import annotations
import argparse
from pathlib import Path
from common import fit_record, read_json, write_json_xb


def freeze_records(records, expected_count=127):
    rows = [fit_record(record) for record in records]
    if len(rows) != expected_count or len({record['id'] for record in rows}) != expected_count:
        raise ValueError(f'Expected {expected_count} unique fit records')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    request, _ = read_json(args.request)
    source, source_sha = read_json(request['source_request'])
    records = freeze_records(source['records'])
    write_json_xb(args.request.parent / 'fit_records.json',
                  {'schema': 'dual_mesh_fit_records_v1', 'source_request_sha256': source_sha,
                   'records': records})


if __name__ == '__main__':
    main()
