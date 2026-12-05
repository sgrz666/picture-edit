#!/usr/bin/env python3
"""Create a small RGB/pose/depth/normal panel from committed geometry records."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--limit', type=int, default=6)
    args = parser.parse_args()
    records = sorted((args.geometry / 'frames').glob('*/*/record.json'))[:args.limit]
    panel = Image.new('RGB', (5 * 250, max(1, len(records)) * 455), '#202020')
    draw = ImageDraw.Draw(panel)
    for row_index, path in enumerate(records):
        record = json.loads(path.read_text())
        images = [('RGB', record['input']['image_path'])] + [
            (name, record['artifacts'][name]['path']) for name in ('dwpose', 'depth_vis', 'normal', 'part_map')]
        for column, (label, image_path) in enumerate(images):
            with Image.open(image_path) as original:
                image = original.convert('RGB')
            if label == 'part_map':
                import numpy as np
                labels = np.asarray(image)[:, :, 0]
                palette = np.array([[0,0,0],[255,120,100],[200,140,60],[160,255,80],
                    [60,180,220],[120,140,255],[220,60,180],[80,220,120],[240,80,80],
                    [200,200,100],[100,220,220],[220,100,220],[100,100,220],
                    [150,220,100],[220,150,100]], dtype=np.uint8)
                image = Image.fromarray(palette[labels])
            image.thumbnail((240, 420))
            left, top = column * 250 + 5, row_index * 455 + 28
            panel.paste(image, (left + (240 - image.width) // 2, top))
            draw.text((left, row_index * 455 + 5), record['frame_id'] + ' ' + label, fill='white')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        panel.save(stream, format='PNG')
    print(args.output)


if __name__ == '__main__':
    main()
