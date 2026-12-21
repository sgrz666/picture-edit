"""Anonymous, nearest-neighbour comparisons of measured source and candidate ROIs."""
from __future__ import annotations

from io import BytesIO
from math import ceil
from typing import Mapping, Sequence

from PIL import Image, ImageDraw

from ...config import sha256_bytes
from ...correspondence import mapping_pairs
from ..auth import bbox_to_pixels
from ..schema import RegionSpec


BOARD_FILES = ("face_roi_board.png", "hand_roi_board.png")
_MIN_TILE, _GAP, _HEADER = 224, 6, 22


def _context(box, size, *, hand, wrist):
    """Expand in native pixels, keeping the measured wrist even near a canvas edge."""
    width, height = size
    x0, y0, x1, y1 = bbox_to_pixels(box, width, height)
    if wrist is not None:
        if len(wrist) != 2 or any(type(v) is not int or not 0 <= v <= 1000 for v in wrist):
            raise ValueError("wrist_1000 must contain two normalized integers")
        x = min(width - 1, wrist[0] * width // 1000)
        y = min(height - 1, wrist[1] * height // 1000)
        x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x + 1), max(y1, y + 1)
    side = ceil((2 if hand else 1.5) * max(x1 - x0, y1 - y0))
    left = max(0, min(width - side, (x0 + x1 - side) // 2))
    top = max(0, min(height - side, (y0 + y1 - side) // 2))
    return [left, top, min(width, left + side), min(height, top + side)]


def _render_board(rows, columns, cells, side):
    """Fit all cells to a common scale without ever downsampling native crops."""
    pitch_x, pitch_y = side + _GAP, side + _HEADER + _GAP
    size = pitch_x * len(columns), pitch_y * len(rows)
    if Image.MAX_IMAGE_PIXELS and size[0] * size[1] > Image.MAX_IMAGE_PIXELS:
        raise ValueError("ROI board exceeds Pillow's image pixel limit")
    board = Image.new("RGB", size, "#e8ebee")
    draw = ImageDraw.Draw(board)
    for col, (cid, (png, _)) in enumerate(columns.items()):
        with Image.open(BytesIO(png)) as image:
            for row, (pid, _, label) in enumerate(rows):
                cell = cells[row][col]
                source_id = cell["source_person_id"]
                heading = f"{cid} {source_id} -> {pid}" if source_id else f"{cid} {pid}"
                x, y = col * pitch_x, row * pitch_y + _HEADER
                draw.text((x + 4, y - _HEADER + 3), f"{heading}  {label}", fill="#142937")
                if cell["crop_xyxy"] is None:
                    cell["tile_xyxy"] = [x, y, x + side, y + side]
                    draw.rectangle((x, y, x + side - 1, y + side - 1), fill="#d4d8dd")
                    draw.text((x + side // 2 - 10, y + side // 2 - 6), "N/A", fill="#343a40")
                    continue
                crop = image.crop(cell["crop_xyxy"])
                scale = side / max(crop.size)
                w, h = (round(v * scale) for v in crop.size)
                x, y = x + (side - w) // 2, y + (side - h) // 2
                tile = crop.resize((w, h), Image.Resampling.NEAREST)
                board.paste(tile, (x, y))
                cell.update(crop_sha256=sha256_bytes(crop.tobytes()), tile_xyxy=[x, y, x + w, y + h])
                if board.crop(cell["tile_xyxy"]).tobytes() != tile.tobytes():
                    raise ValueError(f"ROI board pixel mismatch at {cid}/{cell['region_id']}")
    buf = BytesIO()
    board.save(buf, format="PNG")
    return buf.getvalue(), [cell for row in cells for cell in row]


def build_roi_boards(
    *, source_png: bytes, source_face_boxes: Mapping[str, Sequence[int] | None],
    person_count: int, person_mapping: Sequence[Sequence[str]], anchors: Sequence[RegionSpec],
    candidates: Mapping[str, tuple[bytes, Mapping]], hw: tuple[int, int],
):
    """Only already-authorized RGB PNGs enter here, in anonymous column order."""
    ids = [f"p{i + 1}" for i in range(person_count)]
    if not set(source_face_boxes) <= set(ids):
        raise ValueError("Unknown source person in source_face_boxes")
    pairs = mapping_pairs([list(pair) for pair in person_mapping], person_count)
    src_for = {dst: src for src, dst in pairs} or {pid: pid for pid in ids}
    by_part = {(a.person_id, a.body_part): a.region_id for a in anchors}
    labels = [("face", "face"), ("left_hand", "anatomical L"), ("right_hand", "anatomical R")]
    result = {}
    for name, parts in zip(BOARD_FILES, (labels[:1], labels[1:]), strict=True):
        face = name == BOARD_FILES[0]
        rows = [(pid, part, label) for pid in ids for part, label in parts]
        columns = ({"SRC": (source_png, {})} if face else {}) | dict(candidates)
        side = _MIN_TILE
        cells = [[] for _ in rows]
        for cid, (png, refs) in columns.items():
            digest = sha256_bytes(png)
            with Image.open(BytesIO(png)) as image:
                if cid != "SRC" and image.size != hw[::-1]:
                    raise ValueError("Candidate canvas differs from the measured ROI canvas")
                for row, (pid, part, _) in enumerate(rows):
                    rid = by_part.get((pid, part))
                    ref = refs.get(rid, {}) if rid is not None else {}
                    box = ref.get("bbox_1000")
                    if not ref.get("matched", True) or not ref.get("detectable", True):
                        box = None
                    source_id = src_for[pid] if cid == "SRC" else None
                    if source_id is not None:
                        box = source_face_boxes.get(source_id)
                    wrist = None if face else ref.get("wrist_1000")
                    cell = dict(column=cid, region_id=rid or f"{pid}:{part}", source_person_id=source_id,
                                image_sha256=digest, bbox_1000=None, crop_xyxy=None, crop_sha256=None,
                                wrist_1000=None)
                    cells[row].append(cell)
                    if box is None:
                        continue
                    rect = _context(box, image.size, hand=not face, wrist=wrist)
                    side = max(side, rect[2] - rect[0], rect[3] - rect[1])
                    cell.update(bbox_1000=list(box), crop_xyxy=rect,
                                wrist_1000=list(wrist) if wrist is not None else None)
        result[name] = _render_board(rows, columns, cells, side)
    return result
