#!/usr/bin/env python3
"""Preview InterHand2.6M A->B pair feasibility for Contact Hand Adapter.

Two modes:
  --scan            stream the split annotations, tally pair capacity (no images touched)
  --capture N       render strips: A(t) | B(t+gap, GT) | B+official projected pose

Standalone on purpose: the projection math mirrors
src/pose_control/contact_hand_adapter/interhand.py (Camera, JOINT_ORDER) without
importing the package, so server checkout drift cannot affect the preview.
Block convention under test: official 42 joints = right hand 0-20, left hand 21-41
(repo comment says Adapter slots 0/1 = A-L/A-R with slot0 = +21 block);
the scan tallies (hand_type, valid block) so the convention is checked against data.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw

SPLITS = ("train", "val", "test")
RIGHT_ORDER = (20, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16)
JOINT_ORDER = np.array((np.array(RIGHT_ORDER) + 21, RIGHT_ORDER))  # slot0, slot1
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
               (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
HAND_COLORS = {"left": (50, 220, 120), "right": (255, 130, 45)}
HAND_SLOTS = {"left": 0, "right": 1}  # slot0 = left per Adapter A-L/A-R


# --- streaming COCO parser (mirrors interhand.py::_JSONStream / iter_coco) ---

class _JSONStream:
    def __init__(self, handle, chunk_size):
        self.handle = handle
        self.chunk_size = chunk_size
        self.decoder = json.JSONDecoder()
        self.buffer = ""
        self.position = 0

    def fill(self):
        chunk = self.handle.read(self.chunk_size)
        self.buffer = self.buffer[self.position:] + chunk
        self.position = 0
        return bool(chunk)

    def next_char(self):
        while True:
            while self.position < len(self.buffer):
                char = self.buffer[self.position]
                if char not in " \t\r\n":
                    return char
                self.position += 1
            if not self.fill():
                raise ValueError("Unexpected end of annotation JSON")

    def consume(self, expected):
        if self.next_char() != expected:
            raise ValueError(f"Expected {expected!r} in annotation JSON")
        self.position += 1

    def value(self):
        self.next_char()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.position)
            except json.JSONDecodeError:
                if not self.fill():
                    raise
            else:
                if end == len(self.buffer) and self.fill():
                    continue
                self.position = end
                return value


def iter_coco(path, *, chunk_size=1 << 20, section=None):
    with path.open(encoding="utf-8") as handle:
        reader = _JSONStream(handle, chunk_size)
        reader.consume("{")
        while reader.next_char() != "}":
            key = reader.value()
            reader.consume(":")
            if key in ("images", "annotations"):
                reader.consume("[")
                while reader.next_char() != "]":
                    record = reader.value()
                    if section is None or key == section:
                        yield key, record
                    if reader.next_char() == "]":
                        break
                    reader.consume(",")
                reader.consume("]")
                if key == section:
                    return
            else:
                reader.value()
            if reader.next_char() == "}":
                break
            reader.consume(",")
        reader.consume("}")


# --- camera model (mirrors interhand.py::Camera) ---

class Camera:
    def __init__(self, camrot, campos_mm, focal, princpt):
        self.rotation = np.asarray(camrot, dtype=np.float64).reshape(3, 3)
        self.center_mm = np.asarray(campos_mm, dtype=np.float64).reshape(3)
        self.focal = np.asarray(focal, dtype=np.float64).reshape(2)
        self.princpt = np.asarray(princpt, dtype=np.float64).reshape(2)

    @classmethod
    def from_annotation(cls, calibration, camera):
        return cls(calibration["camrot"][camera], calibration["campos"][camera],
                   calibration["focal"][camera], calibration["princpt"][camera])

    def project_world_mm(self, world_mm):
        world_m = np.asarray(world_mm, dtype=np.float64).reshape(-1, 3) / 1000.0
        camera_m = (world_m - self.center_mm / 1000.0) @ self.rotation.T
        depth = camera_m[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = camera_m[:, :2] / depth[:, None] * self.focal + self.princpt
        finite = np.isfinite(xy).all(axis=1) & np.isfinite(depth) & (depth > 0)
        xy = np.where(finite[:, None], xy, 0.0)
        return xy, finite


def data_path(annotation_root, split):
    return annotation_root / split / f"InterHand2.6M_{split}_data.json"


def stream_frames(annotation_root, split, capture_filter=None):
    """Yield (image_record, annotation_record) for records of the split (optionally one capture)."""
    images = {}
    for _, image in iter_coco(data_path(annotation_root, split), section="images"):
        if capture_filter is not None and str(image["capture"]) != capture_filter:
            continue
        images[image["id"]] = image
    for key, annotation in iter_coco(data_path(annotation_root, split)):
        if key != "annotations":
            continue
        image = images.pop(annotation["image_id"], None)
        if image is None:
            continue
        yield image, annotation
        if not images:
            return


def scan_split(annotation_root, split, capture_filter=None):
    hand_type_blocks = Counter()
    groups = defaultdict(list)
    for image, annotation in stream_frames(annotation_root, split, capture_filter):
        valid = np.asarray(annotation["joint_valid"], dtype=np.int64).reshape(42) == 1
        blocks = tuple(int(block) for block in (0, 1) if valid[block * 21:(block + 1) * 21].any())
        hand_type_blocks[(annotation["hand_type"], blocks)] += 1
        if not annotation.get("hand_type_valid", 1):
            continue
        groups[(str(image["capture"]), image["seq_name"], str(image["camera"]))].append(
            int(image["frame_idx"]))
    return hand_type_blocks, groups


def window_pair_count(indexes, min_gap, max_gap):
    import bisect
    ordered = sorted(indexes)
    count = 0
    for offset, index in enumerate(ordered):
        low = bisect.bisect_left(ordered, index + min_gap, lo=offset + 1)
        high = bisect.bisect_right(ordered, index + max_gap, lo=low)
        count += high - low
    return count


def load_world(annotation_root, split, capture):
    joints = json.loads((annotation_root / split / f"InterHand2.6M_{split}_joint_3d.json")
                        .read_text(encoding="utf-8"))
    return joints[str(capture)]


def draw_hand(draw, xy, valid, color, offset=(0, 0)):
    ox, oy = offset
    points = [(float(x) + ox, float(y) + oy) for x, y, ok in zip(xy[:, 0], xy[:, 1], valid) if ok]
    for a, b in CONNECTIONS:
        if valid[a] and valid[b]:
            draw.line([(xy[a][0] + ox, xy[a][1] + oy), (xy[b][0] + ox, xy[b][1] + oy)], fill=color, width=4)
    for x, y in points:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color)


def render(args):
    dataset = args.dataset_root
    annotation_root = dataset / "annotations"
    if not (annotation_root / "subject.txt").is_file():
        annotation_root /= "annotations"
    images_root = args.images
    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)

    cameras = json.loads((annotation_root / args.split / f"InterHand2.6M_{args.split}_camera.json")
                         .read_text(encoding="utf-8"))
    world = load_world(annotation_root, args.split, args.capture)

    frames = []
    block_tally = Counter()
    for image, annotation in stream_frames(annotation_root, args.split, args.capture):
        valid2d = np.asarray(annotation["joint_valid"], dtype=np.int64).reshape(42) == 1
        blocks = tuple(int(b) for b in (0, 1) if valid2d[b * 21:(b + 1) * 21].any())
        block_tally[(annotation["hand_type"], blocks)] += 1
        if not annotation.get("hand_type_valid", 1):
            continue
        relative = PurePosixPath(image["file_name"])
        path = images_root / args.split / relative
        if not path.is_file():
            continue
        frames.append(dict(index=int(image["frame_idx"]), path=path,
                           hw=(int(image["height"]), int(image["width"])),
                           seq=image["seq_name"], cam=str(image["camera"]),
                           hand_type=annotation["hand_type"]))

    groups = defaultdict(list)
    for frame in frames:
        groups[(frame["seq"], frame["cam"], frame["hand_type"], frame["hw"])].append(frame)

    camera_cache = {}
    samples, attempts = [], Counter()
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        if len(samples) >= args.samples:
            break
        members = sorted(groups[key], key=lambda f: f["index"])
        indexes = [f["index"] for f in members]
        seq, cam, hand_type, hw = key
        camera_cache.setdefault(cam, Camera.from_annotation(cameras[args.capture], cam))
        camera = camera_cache[cam]
        emitted = False
        for offset, source in enumerate(members):
            if emitted:
                break
            import bisect
            low = bisect.bisect_left(indexes, source["index"] + args.min_gap, lo=offset + 1)
            high = bisect.bisect_right(indexes, source["index"] + args.max_gap, lo=low)
            for target in members[low:high]:
                attempts["candidate"] += 1
                src_rec = world.get(str(source["index"]))
                tgt_rec = world.get(str(target["index"]))
                if src_rec is None or tgt_rec is None:
                    attempts["missing_3d"] += 1
                    continue
                src_w = np.asarray(src_rec["world_coord"]).reshape(42, 3)
                tgt_w = np.asarray(tgt_rec["world_coord"]).reshape(42, 3)
                src_valid = np.asarray(src_rec["joint_valid"]).reshape(42) == 1
                tgt_valid = np.asarray(tgt_rec["joint_valid"]).reshape(42) == 1
                src_xy, src_ok = camera.project_world_mm(src_w)
                tgt_xy, tgt_ok = camera.project_world_mm(tgt_w)
                w, h = hw[1], hw[0]
                in_view = (src_ok & (src_xy[:, 0] >= 0) & (src_xy[:, 0] < w)
                           & (src_xy[:, 1] >= 0) & (src_xy[:, 1] < h)
                           & tgt_ok & (tgt_xy[:, 0] >= 0) & (tgt_xy[:, 0] < w)
                           & (tgt_xy[:, 1] >= 0) & (tgt_xy[:, 1] < h))
                common = src_valid & tgt_valid & in_view
                if common.sum() < 8:
                    attempts["insufficient_joints"] += 1
                    continue
                motion = float(np.sqrt(((tgt_xy[common] - src_xy[common]) ** 2).sum(1).mean()))
                if motion < args.min_motion:
                    attempts["insufficient_motion"] += 1
                    continue
                gap = target["index"] - source["index"]
                panel_w, panel_h, margin = w, h, 34
                strip = Image.new("RGB", (panel_w * 3, panel_h + margin), "white")
                draw = ImageDraw.Draw(strip)
                labels = [f"A source {source['seq']}/{cam} frame={source['index']}",
                          f"B target(GT) frame={target['index']} gap={gap} ({gap / 30:.2f}s)",
                          f"B + official projected pose  motion={motion:.1f}px  hand={hand_type}"]
                for slot, (frame, label) in enumerate(zip((source, target, target), labels)):
                    with Image.open(frame["path"]) as panel:
                        panel = panel.convert("RGB")
                    strip.paste(panel, (slot * panel_w, margin))
                    draw.text((slot * panel_w + 8, 8), label, fill=(20, 20, 20))
                    if slot == 2:
                        panel_origin = (slot * panel_w, margin)
                        draw_hand(draw, tgt_xy[0:21], tgt_valid[0:21] & tgt_ok[0:21],
                                  HAND_COLORS["right"], offset=panel_origin)
                        draw_hand(draw, tgt_xy[21:42], tgt_valid[21:42] & tgt_ok[21:42],
                                  HAND_COLORS["left"], offset=panel_origin)
                name = f"pair_{args.split}_cap{args.capture}_{source['seq']}_{cam}_{source['index']}_{target['index']}.png"
                strip.save(out / "images" / name)
                samples.append(dict(image=name, sequence=seq, camera=cam, hand_type=hand_type,
                                    source_frame=source["index"], target_frame=target["index"],
                                    gap_native=gap, gap_seconds=round(gap / 30, 3),
                                    motion_px=round(motion, 2)))
                emitted = True
                break
        attempts["groups_used"] += int(emitted)
        attempts["groups_skipped"] += int(not emitted)

    stats = dict(split=args.split, capture=args.capture,
                 annotated_frames=len(frames),
                 groups=len(groups),
                 samples=samples, attempts=dict(attempts),
                 block_convention=Counter({f"{k[0]}:{k[1]}": v for k, v in block_tally.items()}))
    (out / f"stats_render_cap{args.capture}_{args.split}.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("split", "capture", "annotated_frames", "groups", "attempts")},
                     ensure_ascii=False))


def scan(args):
    dataset = args.dataset_root
    annotation_root = dataset / "annotations"
    if not (annotation_root / "subject.txt").is_file():
        annotation_root /= "annotations"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in args.splits:
        blocks, groups = scan_split(annotation_root, split)
        per_group = sorted((len(v) for v in groups.values()), reverse=True)
        raw_pairs = sum(window_pair_count(v, args.min_gap, args.max_gap) for v in groups.values())
        captures = Counter(key[0] for key, v in groups.items() for _ in v)
        report[split] = dict(
            annotated_frames=sum(per_group),
            groups=len(groups),
            captures=len(captures),
            largest_group_frames=per_group[:10],
            raw_in_window_pairs=raw_pairs,
            hand_type=dict(Counter(key[0] for key, count in blocks.items() for _ in range(count))),
        )
        report[split]["block_convention"] = {f"{k[0]}:{k[1]}": v for k, v in blocks.items()}
    (out / "stats_scan.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/shangguanrz/datasets/hand/InterHand2.6M"))
    parser.add_argument("--images", type=Path,
                        default=Path("/data/shangguanrz/datasets/hand/InterHand2.6M/images_5fps/InterHand2.6M_5fps_batch1/images"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="train", choices=SPLITS)
    parser.add_argument("--splits", nargs="*", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--capture", default="0")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--min-gap", type=int, default=12)
    parser.add_argument("--max-gap", type=int, default=180)
    parser.add_argument("--min-motion", type=float, default=8.0)
    parser.add_argument("--scan", action="store_true", help="dataset-wide pair-capacity scan, no rendering")
    args = parser.parse_args()
    if args.scan:
        scan(args)
    else:
        render(args)


if __name__ == "__main__":
    main()
