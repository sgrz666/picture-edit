"""Native-pixel ROI extraction and lossless detail-panel assembly for group workspaces."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Mapping, Sequence

from PIL import Image, ImageDraw

from ...config import sha256_bytes
from ..auth import Crop, ImageAsset, bbox_to_pixels, prepare_images
from ..schema import RegionSpec
from ..strict import context_box


@dataclass(frozen=True)
class ROICropInfo:
    name: str
    region_id: str | None
    person_id: str | None
    body_part: str
    label: str
    box_1000: tuple[int, int, int, int] | None
    available: bool
    reason: str
    png_bytes: bytes | None
    sha256: str | None
    size_wh: tuple[int, int] | None


@dataclass(frozen=True)
class PanelBuildResult:
    panel_png: bytes
    panel_sha256: str
    panel_size_wh: tuple[int, int]
    tile_rects: dict[str, list[int]]
    rois: tuple[ROICropInfo, ...]


def _roi_slots_for_anchors(anchors: Sequence[RegionSpec]) -> list[tuple[str, str | None, str | None, str, str]]:
    """Return ordered ROI slot specifications dynamically for 1-person or 2-person tasks."""
    by_key = {(s.person_id, s.body_part): s for s in anchors}
    persons = sorted(
        {s.person_id for s in anchors if s.person_id.startswith("p") and s.person_id[1:].isdigit()},
        key=lambda pid: int(pid[1:]),
    )
    slots: list[tuple[str, str | None, str | None, str, str]] = [
        ("lower_body", None, None, "lower_body", "lower_body (full width)"),
    ]
    for pid in persons:
        p_upper = pid.upper()
        for side, tag in (("left_hand", "anatomical L"), ("right_hand", "anatomical R")):
            spec = by_key.get((pid, side))
            slots.append((
                f"{pid}_{side}",
                spec.region_id if spec else f"{pid}:{side}",
                pid,
                side,
                f"{pid}_{side} ({p_upper} {tag})",
            ))
    for pid in persons:
        p_upper = pid.upper()
        spec = by_key.get((pid, "face"))
        slots.append((
            f"{pid}_face",
            spec.region_id if spec else f"{pid}:face",
            pid,
            "face",
            f"{pid}_face ({p_upper})",
        ))
    inter_spec = next((s for s in anchors if s.body_part == "interaction"), None)
    if len(persons) >= 2:
        slots.append((
            "interaction",
            inter_spec.region_id if inter_spec else "p1_p2:interaction",
            "p1_p2",
            "interaction",
            "interaction (P1-P2)",
        ))
    return slots


def _min_crop_size(body_part: str) -> int:
    if body_part == "interaction":
        return 224
    if body_part == "face":
        return 144
    return 112


def extract_candidate_rois(
    image_asset: ImageAsset,
    anchors: Sequence[RegionSpec],
    matched_ref: Mapping[str, Mapping] | None,
    hw: tuple[int, int],
    *,
    allowed_classes: Sequence[str] | None = None,
    external: bool = False,
) -> tuple[ROICropInfo, ...]:
    """Extract lossless native-pixel ROIs reusing strict.context_box.

    Never fabricates crops when a region is unavailable or not applicable.
    """
    spec_by_id = {s.region_id: s for s in anchors}
    matched_ref = matched_ref or {}
    slots = _roi_slots_for_anchors(anchors)
    crop_requests: list[tuple[int, Crop]] = []
    prelim: list[dict] = []

    for idx, (name, region_id, person_id, body_part, label) in enumerate(slots):
        if body_part == "lower_body":
            box = (0, 520, 1000, 1000)
            crop_requests.append((idx, Crop(image_asset, name, box)))
            prelim.append(dict(name=name, region_id=region_id, person_id=person_id, body_part=body_part,
                               label=label, box=box, available=True, reason="available"))
            continue

        boxes: list[tuple[int, int, int, int]] = []
        spec = spec_by_id.get(region_id) if region_id else None
        if spec is not None and spec.bbox is not None:
            boxes.append(tuple(spec.bbox))
        if region_id and region_id in matched_ref:
            ref_box = matched_ref[region_id].get("bbox_1000")
            if ref_box is not None:
                boxes.append(tuple(ref_box))
        # Fallback for dual-person interaction if interaction anchor absent but inner hands exist.
        if body_part == "interaction" and not boxes:
            for hand_spec in anchors:
                if hand_spec.body_part in ("left_hand", "right_hand") and hand_spec.bbox is not None:
                    boxes.append(tuple(hand_spec.bbox))
            if boxes:
                # Only use hands union if explicitly both persons have hands; otherwise mark N/A.
                persons_with_hands = {s.person_id for s in anchors if s.body_part in ("left_hand", "right_hand") and s.bbox is not None}
                if len(persons_with_hands) < 2:
                    boxes = []

        if not boxes:
            prelim.append(dict(name=name, region_id=region_id, person_id=person_id, body_part=body_part,
                               label=label, box=None, available=False, reason="no_valid_bbox_or_not_applicable"))
            continue

        ctx_box = context_box(boxes, hw, _min_crop_size(body_part))
        crop_requests.append((idx, Crop(image_asset, name, ctx_box)))
        prelim.append(dict(name=name, region_id=region_id, person_id=person_id, body_part=body_part,
                           label=label, box=ctx_box, available=True, reason="available"))

    prepared_by_idx: dict[int, tuple[bytes, str, tuple[int, int]]] = {}
    if crop_requests:
        prepared = prepare_images(
            [req for _, req in crop_requests],
            allowed_classes=allowed_classes,
            external=external,
        )
        for (idx, _), item in zip(crop_requests, prepared, strict=True):
            with Image.open(BytesIO(item.png)) as im:
                size_wh = im.size
            prepared_by_idx[idx] = (item.png, item.sha256, size_wh)

    results: list[ROICropInfo] = []
    for idx, entry in enumerate(prelim):
        if idx in prepared_by_idx:
            png, digest, size_wh = prepared_by_idx[idx]
            results.append(ROICropInfo(
                name=entry["name"],
                region_id=entry["region_id"],
                person_id=entry["person_id"],
                body_part=entry["body_part"],
                label=entry["label"],
                box_1000=entry["box"],
                available=True,
                reason=entry["reason"],
                png_bytes=png,
                sha256=digest,
                size_wh=size_wh,
            ))
        else:
            results.append(ROICropInfo(
                name=entry["name"],
                region_id=entry["region_id"],
                person_id=entry["person_id"],
                body_part=entry["body_part"],
                label=entry["label"],
                box_1000=None,
                available=False,
                reason=entry["reason"],
                png_bytes=None,
                sha256=None,
                size_wh=None,
            ))
    return tuple(results)


def build_detail_panel(rois: Sequence[ROICropInfo]) -> PanelBuildResult:
    """Assemble a lossless native-pixel detail panel with zero rescaling and zero overlap.

    Layout rows:
      Row 0: lower_body (full-width crop)
      Row 1: faces + interaction
      Row 2: hands (P1 L/R, P2 L/R)
    Every available tile is byte-verified after pasting into the panel.
    """
    if not rois:
        raise ValueError("Cannot build detail panel with zero ROI entries")

    row_groups: list[list[ROICropInfo]] = [[], [], []]
    for roi in rois:
        if roi.body_part == "lower_body":
            row_groups[0].append(roi)
        elif roi.body_part in ("face", "interaction"):
            row_groups[1].append(roi)
        else:
            row_groups[2].append(roi)
    rows = [r for r in row_groups if r]

    pad_x, pad_y, label_h, gap_x, gap_y = 20, 18, 22, 18, 20
    na_w, na_h = 144, 112

    row_dims: list[tuple[int, int]] = []
    for row in rows:
        w = sum((r.size_wh[0] if r.available and r.size_wh else na_w) for r in row) + gap_x * (len(row) - 1)
        h = max((r.size_wh[1] if r.available and r.size_wh else na_h) for r in row) + label_h
        row_dims.append((w, h))

    canvas_w = max(w for w, _ in row_dims) + 2 * pad_x
    canvas_h = sum(h for _, h in row_dims) + gap_y * (len(rows) - 1) + 2 * pad_y

    panel = Image.new("RGB", (canvas_w, canvas_h), "#e8ebee")
    draw = ImageDraw.Draw(panel)
    tile_rects: dict[str, list[int]] = {}
    y = pad_y

    for row, (_, row_h) in zip(rows, row_dims, strict=True):
        x = pad_x
        for roi in row:
            draw.text((x, y), roi.label, fill="#142937")
            ty = y + label_h
            if roi.available and roi.png_bytes is not None:
                with Image.open(BytesIO(roi.png_bytes)) as im:
                    rgb = im.convert("RGB")
                    rect = [x, ty, x + rgb.width, ty + rgb.height]
                    panel.paste(rgb, (x, ty))
                    # Strict lossless pixel check.
                    if panel.crop(rect).tobytes() != rgb.tobytes():
                        raise ValueError(f"Detail panel tile pixels altered for {roi.name}")
                    tile_rects[roi.name] = rect
                    x += rgb.width + gap_x
            else:
                rect = [x, ty, x + na_w, ty + na_h]
                draw.rectangle(rect, fill="#d4d8dd", outline="#6c757d", width=1)
                draw.text((x + 8, ty + 36), "N/A", fill="#343a40")
                draw.text((x + 8, ty + 54), roi.reason[:20], fill="#495057")
                tile_rects[roi.name] = rect
                x += na_w + gap_x
        y += row_h + gap_y

    # Strict zero-overlap verification across all tiles.
    rect_items = list(tile_rects.items())
    for i, (name_a, a) in enumerate(rect_items):
        for name_b, b in rect_items[i + 1:]:
            if max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3]):
                raise ValueError(f"Detail panel tile overlap detected: {name_a} vs {name_b}")

    buf = BytesIO()
    panel.save(buf, format="PNG")
    panel_png = buf.getvalue()
    return PanelBuildResult(
        panel_png=panel_png,
        panel_sha256=sha256_bytes(panel_png),
        panel_size_wh=panel.size,
        tile_rects=tile_rects,
        rois=tuple(rois),
    )


def verify_roi_pixel_match(full_image_bytes: bytes, roi: ROICropInfo) -> bool:
    """Verify an extracted ROI matches the exact native pixels of the full image."""
    if not roi.available or roi.png_bytes is None or roi.box_1000 is None:
        return True
    with Image.open(BytesIO(full_image_bytes)) as full_im, Image.open(BytesIO(roi.png_bytes)) as roi_im:
        full_rgb = full_im.convert("RGB")
        expected = full_rgb.crop(bbox_to_pixels(roi.box_1000, *full_rgb.size))
        actual = roi_im.convert("RGB")
        return expected.size == actual.size and expected.tobytes() == actual.tobytes()
