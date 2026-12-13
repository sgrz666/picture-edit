"""Keep canvas coordinates for replay and export only the valid content as the final PNG."""

from io import BytesIO
from pathlib import Path

from PIL import Image

from src.data.canvas_contract import CanvasSpec
from .config import sha256_bytes


def save_generated(
    path: Path,
    image: Image.Image,
    canvas: CanvasSpec | None,
    *,
    root: Path | None = None,
    upload_class: str | None = None,
) -> dict:
    if canvas is not None and image.size != canvas.canvas_hw[::-1]:
        raise ValueError("Generated image is not on the bound output canvas")
    rgb = image.convert("RGB")
    path.parent.mkdir(parents=True, exist_ok=True)

    def save(file, pixels):
        with file.open("xb") as stream:
            pixels.save(stream, format="PNG")
        data = file.read_bytes()
        with Image.open(BytesIO(data)) as saved:
            if saved.size != pixels.size or saved.mode != "RGB" or saved.tobytes() != pixels.tobytes():
                raise ValueError("PNG did not preserve the generated pixels")
        row = {"path": file.relative_to(root or path.parent).as_posix(), "sha256": sha256_bytes(data)}
        if upload_class is not None:
            row["upload_class"] = upload_class
        return row

    if canvas is None:
        return {"image": save(path, rgb)}
    result = {
        "output_hw": list(canvas.resized_hw),
        "valid_rect": list(canvas.valid_rect),
        "canvas_id": canvas.fingerprint(),
    }
    if canvas.resized_hw != canvas.canvas_hw:
        result["canvas_image"] = save(path.with_suffix(".canvas.png"), rgb)
        rgb = canvas.unpad(rgb)
    result["image"] = save(path, rgb)
    return result


def rollout_canvas_asset(record: dict) -> dict:
    """Old records used image.png directly. Never accept a manifest-supplied arbitrary path."""
    if record["image"]["path"] != "image.png":
        raise ValueError("Invalid rollout path")
    if "canvas_image" in record:
        if record["canvas_image"]["path"] != "image.canvas.png":
            raise ValueError("Invalid padded rollout path")
        return record["canvas_image"]
    return record["image"]
