"""Run the fixed HandCraft deployment check on two cases and verify box coordinates."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import platform

from PIL import Image, ImageDraw

from audit_v3 import digest, image_and_sha, read_json, require, write_json


REVISION = "2d8a52f1745632336be363ec39d4b1f823a7a7ae"
MODEL_SHA = "8fa7a64d136d9b9356a72ed2238fa4744833cb1dc6078fc395e39c2d664372e2"
MODEL_BYTES = 136682110
REPO_URL = f"https://huggingface.co/spaces/zhenyueqin/handcraft/blob/{REVISION}"
CLASSES = {0: "normal", 1: "malformed"}
CASES = (("Task_006", "C03", "p1:right_hand"), ("Task_007", "C01", "p1:right_hand"))


def expand_box(box, full_wh):
    """Quantize the centered 1.5× extent outwards, then clip to the original canvas."""
    x0, y0, x1, y1 = box
    w, h = full_wh
    dx, dy = (x1 - x0) / 4, (y1 - y0) / 4
    requested = [math.floor(x0 - dx), math.floor(y0 - dy), math.ceil(x1 + dx), math.ceil(y1 + dy)]
    clipped = [max(0, requested[0]), max(0, requested[1]), min(w, requested[2]), min(h, requested[3])]
    return requested, clipped


def map_box_to_full(box, crop, full_wh):
    """Translate a detector box from its original input pixels to the full image."""
    x0, y0, x1, y1 = box
    offset_x, offset_y, crop_x1, crop_y1 = crop
    full_w, full_h = full_wh
    require(0 <= offset_x < crop_x1 <= full_w and 0 <= offset_y < crop_y1 <= full_h, "Invalid crop")
    require(all(math.isfinite(value) for value in box), "Non-finite detection")
    require(0 <= x0 <= x1 <= crop_x1 - offset_x and 0 <= y0 <= y1 <= crop_y1 - offset_y,
            "Detection is outside its actual input image")
    return [x0 + offset_x, y0 + offset_y, x1 + offset_x, y1 + offset_y]


def undo_letterbox(box, inference_hw, input_wh):
    """Recompute the input-space position from the NMS box in tensor pixels."""
    w, h = input_wh
    inference_h, inference_w = inference_hw
    gain = min(inference_h / h, inference_w / w)
    dx = round((inference_w - w * gain) / 2 - 0.1)
    dy = round((inference_h - h * gain) / 2 - 0.1)
    return [max(0.0, min(limit, (value - shift) / gain)) for value, shift, limit in zip(
        box, (dx, dy, dx, dy), (w, h, w, h), strict=True)]


def get_inputs(task, candidate, hand):
    full, full_sha = image_and_sha(Path(candidate["full_png_path"]))
    require(full_sha == candidate["full_png_sha256"], "Full image drift before inference")
    roi, roi_sha = image_and_sha(Path(hand["path"]))
    require(roi_sha == hand["png_sha256"], "Original ROI drift before inference")
    original_box = hand["crop_xyxy"]
    requested, expanded = expand_box(original_box, full.size)
    require(roi.tobytes() == full.crop(original_box).tobytes(), "ROI pixels differ before inference")
    return {
        "A": (full, [0, 0, *full.size], None, full_sha),
        "B": (roi, original_box, None, roi_sha),
        "C": (full.crop(expanded), expanded, requested, None),
    }


def draw_boxes(image, boxes, crop=None):
    panel = image.copy()
    draw = ImageDraw.Draw(panel)
    if crop is not None:
        draw.rectangle(crop, outline="#ffd338", width=3)
    for detection in boxes:
        if detection["confidence"] <= 0.25:
            continue
        color = "#18de80" if detection["class_id"] == 0 else "#ff4242"
        coords = detection["xyxy_input"]
        draw.rectangle(coords, outline=color, width=max(2, image.width // 220))
        draw.text(tuple(coords[:2]), f'{detection["class_id"]}: {detection["confidence"]:.2f}', fill=color,
                  stroke_width=2, stroke_fill="#101010")
    return panel


def write_review(path, review_rows):
    tile_w, tile_h = 254, 320
    panel = Image.new("RGB", (5 * tile_w, 4 * tile_h), "#22252a")
    draw = ImageDraw.Draw(panel)
    for row_index, items in enumerate(review_rows):
        for index, (title, image) in enumerate(items):
            left, top = index * tile_w, row_index * tile_h
            draw.text((left + 7, top + 7), title, fill="white")
            if image is not None:
                thumb = image.copy()
                thumb.thumbnail((tile_w - 14, tile_h - 32))
                panel.paste(thumb, (left + (tile_w - thumb.width) // 2, top + 24))
    with path.open("xb") as stream:
        panel.save(stream, format="PNG")


def run(args):
    for path in (args.predictions, args.model_lock, args.preview):
        require(not path.exists(), f"Output already exists: {path}")
    model_raw = args.weights.read_bytes()
    require(len(model_raw) == MODEL_BYTES and digest(model_raw) == MODEL_SHA, "Pinned official checkpoint integrity failed")
    del model_raw
    manifest, input_manifest_sha = read_json(args.input_manifest)
    require(manifest["schema"] == "handcraft_node1_input_manifest_v1", "Expected validated input manifest")
    os.environ["YOLO_CONFIG_DIR"] = str(args.settings_dir)

    import cv2
    import numpy as np
    import PIL
    import torch
    import torchvision
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import ops

    require(ultralytics.__version__ == "8.0.180", "Expected Ultralytics 8.0.180")
    require(torch.__version__ == "2.0.1+cpu", "Expected locked CPU build")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    class AuditedPredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs):
            self.tensor_hw = tuple(img.shape[2:])
            self.tensor_space_boxes = ops.non_max_suppression(
                preds[0].clone() if isinstance(preds, (list, tuple)) else preds.clone(),
                self.args.conf, self.args.iou, agnostic=self.args.agnostic_nms,
                max_det=self.args.max_det, classes=self.args.classes,
            )[0].cpu().tolist()
            return super().postprocess(preds, img, orig_imgs)

    model = YOLO(str(args.weights), task="detect")
    require(set(model.names) == set(CLASSES), f"Detected unexpected class IDs: {model.names}")
    arg_keys = ("imgsz", "iou", "max_det", "agnostic_nms", "classes", "augment", "half", "conf", "rect")
    rows = []
    review_rows = []
    default_agreement = []
    class_counts = Counter()
    color_checks = []
    coords_error = 0.0
    coords_checked = 0

    for tid, cid, rid in CASES:
        task = next(task for task in manifest["tasks"] if task["task_id"] == tid)
        candidate = next(item for item in task["candidates"] if item["candidate_id"] == cid)
        hand = next(item for item in candidate["hands"] if item["region_id"] == rid)
        full_wh = candidate["full_wh"]
        rendered = {}
        for group, (image, crop, requested, png_sha) in get_inputs(task, candidate, hand).items():
            rgb = np.array(image)
            predicted = {}
            for variant in ("official_default_rgb", "low_threshold_rgb", "low_threshold_bgr"):
                source = rgb if variant != "low_threshold_bgr" else np.ascontiguousarray(rgb[..., ::-1])
                options = {} if variant == "official_default_rgb" else {"conf": 0.01}
                result, = model.predict(source, predictor=AuditedPredictor, device="cpu", verbose=False, **options)
                predictor = model.predictor
                effective = {key: getattr(predictor.args, key, None) for key in arg_keys}
                require(tuple(result.orig_shape) == (image.height, image.width), "Result canvas does not match input")
                boxes = []
                for indices, (raw, result_row) in enumerate(zip(predictor.tensor_space_boxes, result.boxes.data.cpu().tolist(), strict=True)):
                    *local, confidence, class_id = result_row
                    require(class_id in CLASSES and raw[4:] == result_row[4:], "Confidence or class changed after box rescaling")
                    require(math.isfinite(confidence) and effective["conf"] < confidence <= 1, "Invalid confidence")
                    recomputed = undo_letterbox(raw[:4], predictor.tensor_hw, image.size)
                    error = max(abs(a - b) for a, b in zip(local, recomputed, strict=True))
                    require(error < 0.0002, f"Letterbox inverse mismatch: {error:g} px")
                    coords_error = max(error, coords_error)
                    coords_checked += 1
                    class_id = int(class_id)
                    class_counts[(variant, class_id)] += 1
                    boxes.append({"index": indices, "class_id": class_id, "class": CLASSES[class_id],
                                  "confidence": confidence, "xyxy_tensor": raw[:4], "xyxy_input": local,
                                  "xyxy_full": map_box_to_full(local, crop, full_wh)})
                rows.append({"task_id": tid, "candidate_id": cid, "reference_hand_slot": rid, "group": group,
                             "variant": variant, "input_wh": list(image.size), "full_wh": full_wh,
                             "crop_xyxy": crop, "unclipped_crop_xyxy": requested, "input_png_sha256": png_sha,
                             "input_rgb_sha256": digest(image.tobytes()), "tensor_hw": predictor.tensor_hw,
                             "effective_args": effective, "detections": boxes})
                predicted[variant] = boxes
            default = predicted["official_default_rgb"]
            filtered = [box for box in predicted["low_threshold_rgb"] if box["confidence"] > 0.25]
            fields = ("class_id", "confidence", "xyxy_input")
            compare = lambda boxes: [tuple(box[key] for key in fields) for box in boxes]
            default_agreement.append({"task_id": tid, "candidate_id": cid, "group": group,
                                      "exact_agreement": compare(default) == compare(filtered),
                                      "official_count": len(default), "offline_filtered_count": len(filtered)})
            color_checks.append({"task_id": tid, "candidate_id": cid, "group": group,
                                 "exact_agreement": compare(predicted["low_threshold_rgb"]) == compare(predicted["low_threshold_bgr"]),
                                 "official_rgb_ndarray_count": len(predicted["low_threshold_rgb"]),
                                 "bgr_ndarray_count": len(predicted["low_threshold_bgr"])})
            rendered[group] = draw_boxes(image, predicted["low_threshold_rgb"], hand["crop_xyxy"] if group == "A" else None)
        view = task["review_only_assets"]
        first_row = []
        for asset, title in (("source_a", "Source A"), ("target_gt_b", "Target GT B"), ("target_skeleton", "Target skeleton")):
            path = view[asset].get("path")
            image = image_and_sha(Path(path))[0] if path else None
            first_row.append((f"{tid}/{cid} {title}", image))
        review_rows.append(first_row + [("Generated (original)", get_inputs(task, candidate, hand)["A"][0]),
                                        ("A full-image predictions", rendered["A"])])
        review_rows.append([("B original ROI", rendered["B"]), ("C 1.5x clipped ROI", rendered["C"])])

    require(coords_checked > 0, "No real detection boxes were available for coordinate verification")
    require(any(row["unclipped_crop_xyxy"] and row["unclipped_crop_xyxy"] != row["crop_xyxy"] for row in rows),
            "Smoke inputs must include a boundary-clipped crop")
    with args.predictions.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    lock = {
        "schema": "handcraft_node1_model_lock_v1", "revision": REVISION, "weight_path": str(args.weights),
        "weight_sha256": MODEL_SHA, "weight_bytes": MODEL_BYTES,
        "official_sources": {"checkpoint": f"{REPO_URL}/model/yolo.pt", "detector": f"{REPO_URL}/component/bbox.py",
                             "app_input": f"{REPO_URL}/app.py", "requirements": f"{REPO_URL}/requirements.txt"},
        "runtime": {"torch": torch.__version__, "torchvision": torchvision.__version__, "opencv": cv2.__version__,
                    "ultralytics": ultralytics.__version__, "numpy": np.__version__, "pillow": PIL.__version__,
                    "python": platform.python_version(), "device": "cpu", "fp16": False, "torch_threads": 4,
                    "virtualenv_prefix": os.sys.prefix, "package_lock_sha256": digest(args.package_lock.read_bytes())},
        "checkpoint_class_names": model.names, "official_detector_class_semantics": CLASSES,
        "default_effective_args": rows[0]["effective_args"], "low_confidence_effective_args": rows[1]["effective_args"],
        "preprocess": {"official": "Gradio RGB ndarray passed unchanged into YOLO.predict; Ultralytics reverses ndarray channels.",
                       "diagnostic": "BGR ndarray reversed to RGB by Ultralytics; evaluated for color-order sensitivity only.",
                       "letterbox": "Ultralytics LetterBox, auto stride padding for batch size 1, uint8 scaled by 1/255.",
                       "inference_imgsz": list(model.predictor.imgsz), "stride": int(model.predictor.model.stride)},
        "input_manifest_sha256": input_manifest_sha, "inference_calls": len(rows), "unique_inputs": 2 * 3,
        "nms_coordinate_checks": coords_checked, "max_letterbox_inverse_error_px": coords_error,
        "counts_by_variant_and_class": {variant: {CLASSES[cls]: class_counts[variant, cls] for cls in CLASSES}
                                        for variant in ("official_default_rgb", "low_threshold_rgb", "low_threshold_bgr")},
        "default_vs_low_conf_filter": default_agreement, "ndarray_color_order_comparison": color_checks,
        "frame_identity_matching": "None; the smoke check preserves every detection independently of intended hand slot.",
        "formal_evaluation_rule_status": "pending_review",
    }
    write_json(args.model_lock, lock)
    write_review(args.preview, review_rows)
    print(json.dumps({"calls": len(rows), "coordinate_checks": coords_checked,
                      "max_letterbox_inverse_error_px": coords_error}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("weights", "input-manifest", "predictions", "model-lock", "package-lock", "settings-dir", "preview"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
