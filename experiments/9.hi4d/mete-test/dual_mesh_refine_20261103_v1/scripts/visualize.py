from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from common import read_json


def add_mesh(axis, vertices, faces, color):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    axis.add_collection3d(Poly3DCollection(vertices[faces], facecolor=color, edgecolor='none', alpha=.42))


def render_pair(before_path, after_path, destination, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    before, after = np.load(before_path, allow_pickle=False), np.load(after_path, allow_pickle=False)
    try:
        figure = plt.figure(figsize=(12, 6))
        all_vertices = np.concatenate([geometry[f'person{person}_vertices']
                                       for geometry in (before, after) for person in range(2)])
        lower, upper = all_vertices.min(0), all_vertices.max(0)
        centre = (lower + upper) / 2
        radius = max(float((upper - lower).max()) / 2, .1)
        for column, geometry in enumerate((before, after)):
            axis = figure.add_subplot(1, 2, column + 1, projection='3d')
            for person, color in ((0, '#0072B2'), (1, '#D55E00')):
                add_mesh(axis, geometry[f'person{person}_vertices'], geometry['faces'], color)
            axis.set_xlim(centre[0] - radius, centre[0] + radius)
            axis.set_ylim(centre[1] - radius, centre[1] + radius)
            axis.set_zlim(centre[2] - radius, centre[2] + radius)
            axis.set_box_aspect((1, 1, 1)); axis.view_init(elev=12, azim=-65)
            axis.set_title('selected-init' if column == 0 else 'joint-full')
            axis.set_xlabel('camera X (m)'); axis.set_ylabel('camera Y (m)'); axis.set_zlabel('depth Z (m)')
        figure.suptitle(title); figure.tight_layout()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            figure.savefig(stream, format='png', dpi=180)
        plt.close(figure)
    finally:
        before.close(); after.close()


def choose_panels(rows):
    full_ok = {row['id'] for row in rows if row['arm'] == 'joint-full' and row['status'] == 'ok'}
    chosen = []
    for category in ('separated', 'hug', 'severe'):
        candidates = [row for row in rows if row['arm'] == 'selected-init' and row['status'] == 'ok'
                      and row['category'] == category and row['id'] in full_ok
                      and row.get('mean_positive_depth_m') is not None]
        if not candidates:
            raise ValueError(f'No jointly valid visualization frame for {category}')
        chosen.append(max(candidates, key=lambda row: row['mean_positive_depth_m']))
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    results, _ = read_json(args.results)
    chosen = choose_panels(results['rows'])
    destinations = [args.output_dir / f"{row['category']}_{row['id']}.png" for row in chosen]
    if any(path.exists() for path in destinations):
        raise FileExistsError('Refusing to overwrite an existing visualization panel')
    for row, destination in zip(chosen, destinations):
        before = args.run_root / 'selected-init' / row['split'] / row['id'] / 'geometry.npz'
        after = args.run_root / 'joint-full' / row['split'] / row['id'] / 'geometry.npz'
        render_pair(before, after, destination, f"{row['category']} {row['id']}")
        print(destination)


if __name__ == '__main__':
    main()
