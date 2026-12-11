"""Authorize immutable image assets before transport or cache lookup."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
from typing import Sequence

from PIL import Image

from ..config import sha256_bytes
from .schema import validate_box


DEFAULT_UPLOAD_CLASSES = frozenset({"synthetic_qwen_t2i", "pose_skeleton_render"})


class ImageRejected(ValueError):
    pass


@dataclass(frozen=True)
class ImageAsset:
    label: str
    path: Path
    upload_class: str
    sha256: str

    @classmethod
    def from_file(cls, label: str, path: str | Path, upload_class: str) -> ImageAsset:
        location = Path(path).resolve(strict=True)
        return cls(label, location, upload_class, sha256_bytes(location.read_bytes()))


@dataclass(frozen=True)
class Crop:
    image: ImageAsset
    region_id: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class PreparedImage:
    label: str
    png: bytes
    sha256: str
    asset_sha256: str


def bbox_to_pixels(box: Sequence[int], width: int, height: int) -> tuple[int, int, int, int]:
    validate_box(box)
    x1, y1, x2, y2 = box
    return x1 * width // 1000, y1 * height // 1000, math.ceil(x2 * width / 1000), math.ceil(y2 * height / 1000)


def prepare_images(
    inputs: Sequence[ImageAsset | Crop],
    *,
    allowed_classes: Sequence[str],
    external: bool,
) -> tuple[PreparedImage, ...]:
    assets = [x.image if isinstance(x, Crop) else x for x in inputs]
    if external:
        allowed = DEFAULT_UPLOAD_CLASSES.intersection(allowed_classes)
        if any(asset.upload_class not in allowed for asset in assets):
            raise ImageRejected("upload_not_authorized")
    decoded = {}
    prepared = []
    for entry, asset in zip(inputs, assets):
        key = (asset.path, asset.sha256)
        if key not in decoded:
            try:
                raw = asset.path.read_bytes()
                if sha256_bytes(raw) != asset.sha256:
                    raise ImageRejected("image_sha_mismatch")
                with Image.open(BytesIO(raw)) as image:
                    if max(image.size) > 8192:
                        raise ImageRejected("image_dimension_limit")
                    rgb = image.convert("RGB")
                    decoded[key] = Image.frombytes("RGB", rgb.size, rgb.tobytes())
            except (OSError, Image.DecompressionBombError):
                raise ImageRejected("image_decode_failed") from None
        rgb = decoded[key]
        label = asset.label
        if isinstance(entry, Crop):
            rgb = rgb.crop(bbox_to_pixels(entry.box, *rgb.size))
            label = f"crop {entry.region_id} full-image bbox {list(entry.box)}"
        buffer = BytesIO()
        rgb.save(buffer, format="PNG")
        data = buffer.getvalue()
        prepared.append(PreparedImage(label, data, sha256_bytes(data), asset.sha256))
    return tuple(prepared)
