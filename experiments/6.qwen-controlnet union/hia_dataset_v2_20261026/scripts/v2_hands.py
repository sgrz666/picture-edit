"""Independent native hand localization; absence is not inferred from detector failure."""
from __future__ import annotations
import itertools
import os
import cv2
import numpy as np

ARMS = {"hand_a": (3, 4), "hand_b": (6, 7)}


def expected_hand_box(xy, scores, wrist, hw):
    xy, scores = np.asarray(xy, float), np.asarray(scores, float)
    elbow = 3 if wrist == 4 else 6
    if min(scores[wrist], scores[elbow]) < .3:
        return None
    vector = xy[wrist] - xy[elbow]
    forearm = float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or forearm < 12:
        return None
    center = xy[wrist] + .30 * vector
    side = float(np.clip(forearm * 1.3, 96, 512))
    h, w = hw
    box = [max(0, int(center[0] - side / 2)), max(0, int(center[1] - side / 2)),
           min(w, int(np.ceil(center[0] + side / 2))), min(h, int(np.ceil(center[1] + side / 2)))]
    return box if box[2] - box[0] >= 16 and box[3] - box[1] >= 16 else None


def dwpose_hand_box(xy, scores, slice_range, hw):
    xy, scores = np.asarray(xy, float), np.asarray(scores, float)
    start, end = slice_range
    h, w = hw
    pts = xy[start:end]
    sc = scores[start:end]
    valid = (sc >= .3) & np.isfinite(pts).all(axis=1) & (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if int(np.sum(valid)) < 4:
        return None
    vpts = pts[valid]
    low, high = vpts.min(axis=0), vpts.max(axis=0)
    center = (low + high) / 2.
    span = float(max(high[0] - low[0], high[1] - low[1]))
    side = float(np.clip(span * 2.2, 96, 384))
    box = [max(0, int(center[0] - side / 2)), max(0, int(center[1] - side / 2)),
           min(w, int(np.ceil(center[0] + side / 2))), min(h, int(np.ceil(center[1] + side / 2)))]
    return box if box[2] - box[0] >= 16 and box[3] - box[1] >= 16 else None


def raw_hand_mapping(xy, scores):
    xy = np.asarray(xy, float)
    slots = [(92, 113), (113, 134)]
    options = list(itertools.permutations(slots))
    best = min(options, key=lambda order: sum(np.linalg.norm(xy[slot[0]] - xy[wrist]) for slot, wrist in zip(order, (4, 7))))
    return {name: list(slot) for name, slot in zip(ARMS, best)}


def match_hands(detections, xy, scores):
    xy, scores = np.asarray(xy, float), np.asarray(scores, float)
    costs = []
    for name, (elbow, wrist) in ARMS.items():
        if scores[wrist] < .3:
            continue
        forearm = max(20., float(np.linalg.norm(xy[wrist] - xy[elbow]))) if scores[elbow] >= .3 else 40.
        for i, hand in enumerate(detections):
            points = np.asarray(hand.get("landmarks21", []), float)
            if points.shape != (21, 2) or not np.isfinite(points).all():
                continue
            diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
            allowed = max(24., .8 * diagonal, .8 * forearm) if scores[elbow] >= .3 else max(24., .8 * diagonal)
            distance = float(np.linalg.norm(points[0] - xy[wrist]))
            if distance <= allowed:
                costs.append((distance / max(20., forearm, diagonal), name, i))
    result, used = dict.fromkeys(ARMS), set()
    for _, name, index in sorted(costs):
        if result[name] is None and index not in used:
            result[name] = detections[index]
            used.add(index)
    return result


def _out_of_frame_evidence(xy, scores, wrist, slice_range, hw):
    """Identify half-body or edge-truncated hands where wrist/hand leaves the frame."""
    h, w = hw
    elbow = 3 if wrist == 4 else 6
    shoulder = 2 if wrist == 4 else 5
    start, end = slice_range
    pts, sc = xy[start:end], scores[start:end]
    inframe = (sc >= .3) & np.isfinite(pts).all(axis=1) & (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    raw_visible = int(np.sum(inframe))
    if raw_visible > 3:
        return None
    border = max(24., .04 * max(h, w))
    wxy = xy[wrist]
    near_edge = bool(wxy[0] <= border or wxy[0] >= w - border or wxy[1] <= border or wxy[1] >= h - border)
    if scores[wrist] >= .3 and near_edge and raw_visible <= 2:
        return {"method": "wrist_at_frame_boundary_v2", "raw_hand_inframe_points": raw_visible,
                "wrist_xy": wxy.tolist(), "wrist_response": float(scores[wrist]), "elbow_response": float(scores[elbow])}
    lower_body_missing = int(np.sum(scores[[9, 10, 12, 13]] >= .3)) == 0
    if scores[wrist] < .3 and raw_visible <= 2 and (lower_body_missing or near_edge):
        return {"method": "half_body_wrist_below_frame_v2", "raw_hand_inframe_points": raw_visible,
                "wrist_xy": wxy.tolist(), "wrist_response": float(scores[wrist]), "elbow_response": float(scores[elbow]),
                "lower_body_missing": lower_body_missing}
    if scores[elbow] >= .3 and scores[shoulder] >= .3 and raw_visible <= 2:
        extrapolated = xy[elbow] + 1.1 * (xy[elbow] - xy[shoulder])
        if extrapolated[0] <= border or extrapolated[0] >= w - border or extrapolated[1] <= border or extrapolated[1] >= h - border:
            return {"method": "forearm_extrapolation_outside_frame_v2", "raw_hand_inframe_points": raw_visible,
                    "extrapolated_wrist_xy": extrapolated.tolist(), "wrist_response": float(scores[wrist]),
                    "elbow_response": float(scores[elbow])}
    return None


def _torso_occlusion(image, detection, xy, scores, wrist, expected, raw_visible=0):
    """Conservative clothing/pocket/back-occlusion evidence; audited as occlusion stratum."""
    indices = [idx for idx in (2, 5, 8, 11, 9, 12) if scores[idx] >= .3]
    if len(indices) < 3:
        return None
    h, w = image.shape[:2]
    elbow = 3 if wrist == 4 else 6
    if scores[elbow] >= .3 and scores[wrist] < .35 and raw_visible <= 4:
        return {"method": "torso_clothing_occlusion_rule_v1", "human_verified": False,
                "SubRule": "arm_tucked_behind_or_sleeve", "raw_hand_inframe_points": int(raw_visible),
                "wrist_response": float(scores[wrist]), "elbow_response": float(scores[elbow])}
    if expected is None:
        return None
    pts = xy[indices].astype(np.float32).copy()
    shoulder_span = float(np.linalg.norm(xy[5] - xy[2])) if min(scores[2], scores[5]) >= .3 else 80.
    center_x = float(np.mean(pts[:, 0]))
    pts[:, 0] = center_x + (pts[:, 0] - center_x) * 1.35 + np.sign(pts[:, 0] - center_x) * (.15 * shoulder_span)
    torso = cv2.convexHull(pts)
    forearm = max(24., float(np.linalg.norm(xy[wrist] - xy[elbow]))) if scores[elbow] >= .3 else 48.
    if cv2.pointPolygonTest(torso, tuple(map(float, xy[wrist])), True) < -.25 * forearm:
        return None
    center = xy[wrist] + (.20 * (xy[wrist] - xy[elbow]) if scores[elbow] >= .3 else 0.)
    side = float(np.clip(.60 * forearm, 32, 192))
    x0, y0 = max(0, int(center[0] - side / 2)), max(0, int(center[1] - side / 2))
    x1, y1 = min(w, int(center[0] + side / 2)), min(h, int(center[1] + side / 2))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    grid_x, grid_y = np.meshgrid(np.linspace(x0, x1, 6), np.linspace(y0, y1, 6))
    overlap = np.mean([cv2.pointPolygonTest(torso, (float(x), float(y)), False) >= 0
                       for x, y in zip(grid_x.ravel(), grid_y.ravel())])
    face = detection.get("face")
    if overlap < .35 or not face:
        return None
    fx0, fy0, fx1, fy1 = map(int, face["bbox_xyxy"])
    face_crop = image[max(0, fy0):min(h, fy1), max(0, fx0):min(w, fx1)]
    if min(face_crop.shape[:2], default=0) < 20:
        return None
    fh, fw = face_crop.shape[:2]
    cheek = cv2.cvtColor(face_crop, cv2.COLOR_BGR2YCrCb)[int(fh * .40):int(fh * .66), int(fw * .22):int(fw * .78)].reshape(-1, 3).astype(float)
    median = np.median(cheek, axis=0)
    mad = np.median(np.abs(cheek - median), axis=0)
    tolerance = np.maximum([85, 12, 12], np.minimum([100, 24, 24], mad * 3.5))
    core = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb).astype(float)
    skin_fraction = float(np.mean(np.all(np.abs(core - median) <= tolerance, axis=2)))
    max_skin = .12 if raw_visible < 6 else .06
    if skin_fraction > max_skin:
        return None
    return {"method": "torso_clothing_occlusion_rule_v1", "human_verified": False,
            "torso_overlap": float(overlap), "face_relative_skin_fraction": skin_fraction,
            "core_bbox_xyxy": [x0, y0, x1, y1]}


class HandDetector:
    def __init__(self, model_path, detection_confidence=.45, presence_confidence=.45):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import mediapipe as mp
        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=4, min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence, min_tracking_confidence=.45)
        self.model = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _detect_crop(self, image, box):
        x0, y0, x1, y1 = map(int, box)
        crop = image[y0:y1, x0:x1]
        if min(crop.shape[:2], default=0) < 8:
            return []
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        if max(rgb.shape[:2]) > 960:
            scale = 960 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        result = self.model.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        hands = []
        for index, points in enumerate(result.hand_landmarks):
            native = [[float(x0 + point.x * (x1 - x0)), float(y0 + point.y * (y1 - y0))] for point in points]
            array = np.asarray(native)
            low, high = array.min(0), array.max(0)
            hand = {"landmarks21": native,
                    "bbox_xyxy": [int(np.floor(low[0])), int(np.floor(low[1])), int(np.ceil(high[0])) + 1, int(np.ceil(high[1])) + 1],
                    "presence_evidence": {"method": "successful_mediapipe_hand_landmarker", "input_crop_xyxy": list(box)},
                    "handedness": result.handedness[index][0].category_name if result.handedness else None,
                    "handedness_score": float(result.handedness[index][0].score) if result.handedness else 0.,
                    "landmark_source": "mediapipe_native_crop"}
            hands.append(hand)
        return hands

    def detect(self, image, detection):
        xy = np.asarray(detection["candidate"], float)
        scores = np.asarray(detection["confidence"], float)
        h, w = image.shape[:2]
        primary = detection.get("primary_box") or [0, 0, w, h]
        box = [max(0, int(primary[0])), max(0, int(primary[1])), min(w, int(primary[2])), min(h, int(primary[3]))]
        candidates = self._detect_crop(image, box)
        assigned = match_hands(candidates, xy, scores)
        mapping = raw_hand_mapping(xy, scores)
        crops = {}
        for name, (_, wrist) in ARMS.items():
            expected = expected_hand_box(xy, scores, wrist, (h, w))
            dw_box = dwpose_hand_box(xy, scores, mapping[name], (h, w))
            crops[name] = expected or dw_box
            if assigned[name] is None:
                for roi in (expected, dw_box):
                    if roi is None:
                        continue
                    for hand in self._detect_crop(image, roi):
                        root = np.asarray(hand["landmarks21"][0])
                        if not any(np.linalg.norm(root - np.asarray(old["landmarks21"][0])) < 10 for old in candidates):
                            candidates.append(hand)
        assigned = match_hands(candidates, xy, scores)
        result = {}
        for name, (elbow, wrist) in ARMS.items():
            entry = {"matched_wrist": wrist, "expected_roi": crops[name], "landmarks21": None,
                     "presence_evidence": {"method": "mediapipe_primary_and_wrist_crops", "detections": len(candidates)}}
            if assigned[name] is not None:
                entry.update(assigned[name])
            else:
                start, end = mapping[name]
                pts = xy[start:end]
                sc = scores[start:end]
                inframe = (sc >= .3) & np.isfinite(pts).all(axis=1) & (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
                raw_visible = int(np.sum(inframe))
                entry["visibility_evidence"] = {"method": "independent_detector_missing_not_absence", "raw_hand_inframe_points": raw_visible,
                                                "wrist_xy": xy[wrist].tolist(), "wrist_response": float(scores[wrist]),
                                                "elbow_response": float(scores[elbow])}
                out_ev = _out_of_frame_evidence(xy, scores, wrist, (start, end), (h, w))
                if out_ev is not None:
                    entry.update(verified_out_of_frame=True, out_of_frame_evidence=out_ev)
                elif raw_visible < 8:
                    occlusion = _torso_occlusion(image, detection, xy, scores, wrist, crops[name], raw_visible=raw_visible)
                    if occlusion:
                        entry.update(verified_occlusion=True, occlusion_evidence=occlusion)
            result[name] = entry
        return result

    def close(self):
        self.model.close()
