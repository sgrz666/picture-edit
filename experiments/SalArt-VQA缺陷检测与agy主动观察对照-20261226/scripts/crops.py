"""Lossless 9-window deterministic cropper and content-independent Arm B window sampler."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image

from common import GLOBAL_SEED, sha256_bytes

WINDOW_LABELS: dict[int, tuple[str, str, str]] = {
    1: ("top-left", "0%", "0%"),
    2: ("top-center", "25%", "0%"),
    3: ("top-right", "50%", "0%"),
    4: ("middle-left", "0%", "25%"),
    5: ("center", "25%", "25%"),
    6: ("middle-right", "50%", "25%"),
    7: ("bottom-left", "0%", "50%"),
    8: ("bottom-center", "25%", "50%"),
    9: ("bottom-right", "50%", "50%"),
}


@dataclass(frozen=True)
class WindowBox:
    window_id: int
    name: str
    x_pct: str
    y_pct: str
    x0: int
    y0: int
    x1: int
    y1: int
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "name": self.name,
            "x_pct": self.x_pct,
            "y_pct": self.y_pct,
            "box": [self.x0, self.y0, self.x1, self.y1],
            "width": self.width,
            "height": self.height,
        }


def compute_nine_window_boxes(width: int, height: int) -> list[WindowBox]:
    """Compute 9 identical-size half-width x half-height windows in row-major order (1..9).

    Unified integer floor rounding rule:
      cw = width // 2, ch = height // 2
      xs = (0, width // 4, width // 2)
      ys = (0, height // 4, height // 2)
      box = (x, y, x + cw, y + ch)

    Because 2 * (N // 2) <= N for all N >= 2, every window has exact dimensions (cw, ch)
    and lies strictly inside [0, width] x [0, height].
    """
    if width < 2 or height < 2:
        raise ValueError(f"Image too small for 9-window cropping: {width}x{height}")
    cw = width // 2
    ch = height // 2
    xs = (0, width // 4, width // 2)
    ys = (0, height // 4, height // 2)
    boxes: list[WindowBox] = []
    wid = 1
    for row_idx, y0 in enumerate(ys):
        for col_idx, x0 in enumerate(xs):
            name, x_pct, y_pct = WINDOW_LABELS[wid]
            x1 = x0 + cw
            y1 = y0 + ch
            assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            assert (x1 - x0) == cw and (y1 - y0) == ch
            boxes.append(WindowBox(wid, name, x_pct, y_pct, x0, y0, x1, y1, cw, ch))
            wid += 1
    return boxes


def _png_bytes_lossless(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def export_full_and_nine_crops(
    raw_image_bytes: bytes,
    out_dir: Path,
    *,
    prefix: str = "img",
) -> dict[str, Any]:
    """Save lossless full PNG + 9 lossless window PNGs and verify exact pixel identity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(raw_image_bytes)) as src_im:
        src_im.load()
        # Convert palette/CMYK to lossless RGB (or keep RGBA if alpha exists) so PNG encoding is lossless.
        if src_im.mode not in ("RGB", "RGBA", "L"):
            im = src_im.convert("RGBA" if "A" in src_im.getbands() else "RGB")
        else:
            im = src_im.copy()

    w, h = im.size
    full_png_bytes = _png_bytes_lossless(im)
    full_path = out_dir / f"{prefix}_full.png"
    full_path.write_bytes(full_png_bytes)

    # Re-open saved full PNG to verify lossless round-trip and compare every crop pixel-for-pixel.
    full_arr = np.asarray(Image.open(BytesIO(full_png_bytes)))
    boxes = compute_nine_window_boxes(w, h)
    windows_meta: dict[str, dict[str, Any]] = {}

    for box in boxes:
        crop_im = im.crop((box.x0, box.y0, box.x1, box.y1))
        crop_bytes = _png_bytes_lossless(crop_im)
        crop_arr = np.asarray(Image.open(BytesIO(crop_bytes)))
        expected_slice = full_arr[box.y0:box.y1, box.x0:box.x1]
        if crop_arr.shape != expected_slice.shape or not np.array_equal(crop_arr, expected_slice):
            raise RuntimeError(f"Pixel mismatch on window {box.window_id} for {prefix}")
        crop_rel = f"{prefix}_w{box.window_id}.png"
        (out_dir / crop_rel).write_bytes(crop_bytes)
        windows_meta[str(box.window_id)] = {
            **box.to_dict(),
            "filename": crop_rel,
            "sha256": sha256_bytes(crop_bytes),
        }

    return {
        "width": w,
        "height": h,
        "mode": im.mode,
        "raw_bytes_sha256": sha256_bytes(raw_image_bytes),
        "full_filename": full_path.name,
        "full_sha256": sha256_bytes(full_png_bytes),
        "crop_width": boxes[0].width,
        "crop_height": boxes[0].height,
        "windows": windows_meta,
    }


def select_arm_b_windows(anon_id: str, seed: int = GLOBAL_SEED) -> list[int]:
    """Deterministically sample 2 distinct windows from 1..9 without replacement, independent of image content."""
    rng = random.Random(f"{seed}|arm_b_fixed_windows|{anon_id}")
    return rng.sample(range(1, 10), 2)


def select_arm_execution_order(anon_id: str, seed: int = GLOBAL_SEED) -> list[str]:
    """Deterministically shuffle ('A', 'B', 'C') per image so arms run adjacently in random order."""
    rng = random.Random(f"{seed}|arm_execution_order|{anon_id}")
    arms = ["A", "B", "C"]
    rng.shuffle(arms)
    return arms
