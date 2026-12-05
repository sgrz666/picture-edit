#!/usr/bin/env python3
"""Build Word-report visual assets for the HIA dataset status review.

Read-only on the frozen geometry root and the release. Writes PNG/JSON evidence
under <geometry_root>/repair_review_20261031/report_assets/.

Outputs:
  merged_coverage_20261031.json   frozen + repair + exclusion accounting
  repaired_frames_sheet_{1,2}.png  6 repaired frames per sheet: RGB|DWPose|depth|normal
  six_panel_{1,2}.png             showcase-pair frames: RGB|DWPose|depth|normal|mask|part
  scale_evolution.png             V1 -> V2 subset -> V2 full release scale chart
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FROZEN_ROOT = Path('/data/shangguanrz/pic-edit-datasets/HIA_geometry_v1_20261029')
REPAIR_ROOT = Path('/data/shangguanrz/pic-edit-datasets/HIA_geometry_repair_v1_20261031')
REVIEW_ROOT = Path('/data/shangguanrz/pic-edit-datasets/HIA_geometry_v1_20261029/repair_review_20261031')
RELEASE = Path('/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/release')
SHOWCASE = Path('/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/showcase')
OUT = REVIEW_ROOT / 'report_assets'

REPAIRED = ['002830_000080', '005692_000108', '005692_000122', '006303_000013',
            '009295_000055', '009295_000254', '010239_000005', '011434_000187',
            '017323_000042', '023549_000187', '023549_000204', '023549_000220']
EXCLUDED = ['017323_000023']

PANEL_H = 340
LABEL_H = 26


def load_record(root, frame_id):
    clip = frame_id.split('_')[0]
    return json.loads((root / 'frames' / clip / frame_id / 'record.json').read_text(encoding='utf-8'))


def artifact(record, name):
    return Path(record['artifacts'][name]['path'])


PART_PALETTE = np.array([
    [0, 0, 0],        # background
    [230, 60, 60],    # torso group 1
    [60, 120, 230],   # torso group 2
    [255, 200, 40],   # head
    [90, 220, 110],   # neck
    [180, 80, 220],   # left arm chain
    [250, 130, 60],   # right arm chain
    [70, 210, 210],   # left forearm/hand chain
    [220, 90, 160],   # right forearm/hand chain
    [150, 150, 60],   # left leg upper
    [60, 170, 90],    # right leg upper
    [110, 110, 230],  # left leg lower
    [230, 110, 110],  # right leg lower
    [200, 200, 200],  # remainder chain
    [120, 200, 230],  # remainder chain 2
], dtype=np.uint8)


def colorize_parts(path):
    array = np.asarray(Image.open(path).convert('L'))
    return Image.fromarray(PART_PALETTE[np.clip(array, 0, len(PART_PALETTE) - 1)])


def fit(image, height):
    width = int(image.width * height / image.height)
    return image.resize((width, height), Image.LANCZOS)


def label_panel(image, text):
    canvas = Image.new('RGB', (image.width, image.height + LABEL_H), (18, 18, 18))
    canvas.paste(image, (0, LABEL_H))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 5), text, fill=(255, 255, 255))
    return canvas


def row(record, panels):
    images = []
    for name, path in panels:
        image = colorize_parts(path) if name == 'part_map' else Image.open(path).convert('RGB')
        images.append(fit(image, PANEL_H))
    total = sum(image.width for image in images) + 8 * (len(images) - 1)
    canvas = Image.new('RGB', (total, PANEL_H), (18, 18, 18))
    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width + 8
    return canvas


def repaired_sheets():
    sheets = []
    for part in range(2):
        rows = []
        for frame_id in REPAIRED[part * 6:(part + 1) * 6]:
            record = load_record(REPAIR_ROOT, frame_id)
            panels = [('rgb', record['input']['image_path']), ('dwpose', artifact(record, 'dwpose')),
                      ('depth_vis', artifact(record, 'depth_vis')), ('normal', artifact(record, 'normal'))]
            strip = row(record, panels)
            tags = {'official_yolov8_largest': 'YOLO box (BGR-corrected)',
                    'hia_primary_after_official_no_detection': 'primary fallback (no detection)',
                    'hia_primary_repair_adjudicated_after_official_disagreement': 'adjudicated primary (fragmented detection)'}
            head = f'{frame_id} [{record["split"]}]  {tags[record["estimator"]["box_selection"]]}'
            rows.append(label_panel(strip, head))
        width = max(item.width for item in rows)
        sheet = Image.new('RGB', (width, sum(item.height for item in rows) + 6 * len(rows)), (18, 18, 18))
        y = 0
        for item in rows:
            sheet.paste(item, (0, y))
            y += item.height + 6
        path = OUT / f'repaired_frames_sheet_{part + 1}.png'
        sheet.save(path)
        sheets.append(path)
        print('[ok]', path, sheet.size)
    return sheets


def six_panel_sheets():
    metadata = json.loads((SHOWCASE / 'hia_training_showcase_metadata.json').read_text(encoding='utf-8'))
    frame_ids = []
    for item in metadata:
        for role in ('source', 'target'):
            frame_ids.append(item['pair_info'][role + '_frame_id'])
    for part in range(2):
        rows = []
        for frame_id in frame_ids[part * 3:(part + 1) * 3]:
            record = load_record(FROZEN_ROOT, frame_id)
            panels = [('rgb', record['input']['image_path']), ('dwpose', artifact(record, 'dwpose')),
                      ('depth_vis', artifact(record, 'depth_vis')), ('normal', artifact(record, 'normal')),
                      ('smplx_mask', artifact(record, 'smplx_mask')), ('part_map', artifact(record, 'part_map'))]
            strip = row(record, panels)
            rows.append(label_panel(strip, f'{frame_id} [{record["split"]}]  frozen-pipeline frame, 9 artifacts'))
        width = max(item.width for item in rows)
        sheet = Image.new('RGB', (width, sum(item.height for item in rows) + 6 * len(rows)), (18, 18, 18))
        y = 0
        for item in rows:
            sheet.paste(item, (0, y))
            y += item.height + 6
        path = OUT / f'six_panel_{part + 1}.png'
        sheet.save(path)
        print('[ok]', path, sheet.size)


def merged_coverage():
    frozen = json.loads((FROZEN_ROOT / 'jobs' / '20261029T151254Z_df4ba96b' / 'geometry_coverage.json').read_text(encoding='utf-8'))
    repair_records = [json.loads(line) for line in
                      sorted(REPAIR_ROOT.glob('frame_index_*.jsonl'))[-1].open(encoding='utf-8')]
    complete = frozen['complete_frames'] + len(repair_records)
    document = {
        'schema': 'hia_geometry_merged_coverage_v1',
        'generated_at_unix': __import__('time').time(),
        'release': str(RELEASE),
        'expected_frames': frozen['expected_frames'],
        'expected_by_split': frozen['expected_by_split'],
        'frozen_pipeline': {
            'root': str(FROZEN_ROOT),
            'pipeline_sha256': frozen['pipeline_sha256'],
            'complete_frames': frozen['complete_frames'],
            'complete_by_split': frozen['complete_by_split'],
            'artifact_counts': frozen['artifact_counts'],
            'file_hashes_checked': frozen['file_hashes_checked'],
        },
        'repair_pipeline': {
            'root': str(REPAIR_ROOT),
            'pipeline_sha256': json.loads((REPAIR_ROOT / 'pipeline_signature.json').read_text(encoding='utf-8'))['sha256'],
            'repair_of_pipeline_sha256': json.loads((REPAIR_ROOT / 'pipeline_signature.json').read_text(encoding='utf-8'))['repair']['repair_of_pipeline_sha256'],
            'complete_frames': len(repair_records),
            'frame_ids': sorted(record['frame_id'] for record in repair_records),
            'box_selection': {tag: sum(1 for record in repair_records
                                       if record['estimator']['box_selection'] == tag)
                              for tag in {record['estimator']['box_selection'] for record in repair_records}},
        },
        'excluded_frames': [{'frame_id': '017323_000023', 'split': 'train',
                             'reason': 'release_primary_box_contaminated_by_led_screen_recaptured_face',
                             'evidence': str(REVIEW_ROOT / 'diag' / '017323_000023_diag.png')}],
        'merged_complete_frames': complete,
        'merged_pending_frames': frozen['expected_frames'] - complete - 1,
        'merged_complete_plus_excluded': complete + 1,
        'note': 'frozen root untouched; repair root adds 12 frames under a separate signature; '
                '1 frame excluded with visual evidence; expected = complete + excluded + pending',
    }
    path = OUT / 'merged_coverage_20261031.json'
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False), encoding='utf-8')
    print('[ok]', path, 'complete', complete, 'excluded 1 pending', document['merged_pending_frames'])


def scale_chart():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        labels = ['V1 (20261026)', 'V2 subset (1,500 videos)', 'V2 full release (7,167 clips)', 'V2 full strict subset']
        frames = [96, 1320, 22276, 8322]
        pairs = [81, 2795, 52743, 17995]
        videos = [31, 465, 7167, 3162]
        x = np.arange(len(labels))
        width = 0.28
        fig, axis = plt.subplots(figsize=(11, 5.2))
        bar1 = axis.bar(x - width, videos, width, label='videos', color='#4C72B0')
        bar2 = axis.bar(x, frames, width, label='frames', color='#DD8452')
        ax2 = axis.twinx()
        bar3 = ax2.bar(x + width, pairs, width, label='training pairs (right axis)', color='#55A868')
        axis.set_yscale('log')
        ax2.set_yscale('log')
        axis.set_xticks(x)
        axis.set_xticklabels(labels, fontsize=9)
        axis.set_ylabel('videos / frames (log)')
        ax2.set_ylabel('training pairs (log)')
        for bars in (bar1, bar2, bar3):
            for bar in bars:
                height = bar.get_height()
                owner = axis if bar in bar1 or bar in bar2 else ax2
                owner.annotate(f'{int(height):,}', (bar.get_x() + bar.get_width() / 2, height),
                               textcoords='offset points', xytext=(0, 3), ha='center', fontsize=8)
        axis.set_title('HIA face-hand dataset scale evolution (V1 -> V2 full)', fontsize=12)
        lines = [bar1, bar2, bar3]
        axis.legend([item[0] for item in lines], ['videos', 'frames', 'training pairs (right axis)'], loc='upper left', fontsize=9)
        fig.tight_layout()
        path = OUT / 'scale_evolution.png'
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print('[ok]', path)
    except ImportError as error:
        print('[skip] matplotlib unavailable:', error)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    merged_coverage()
    repaired_sheets()
    six_panel_sheets()
    scale_chart()


if __name__ == '__main__':
    main()
