"""SpatialReward-8B prompts and scalar fusion for Native pose editing."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from src.data.canvas_contract import CanvasSpec
from ..native_v5.conditioning import ROLES, SOURCE_ROLES, verified


UPSTREAM = '0222484b6a30f865525e8dc3a90acf24654e096a'
SCORE_VERSION = 'spatialreward_native_face_hand_v2'
DEFAULT_MODE = 'face-hand'
FACE_ID_HAND_MODE = 'face-id-hand'
REGIONAL_MODES = (DEFAULT_MODE, FACE_ID_HAND_MODE)
LEGACY_FUSION_MODES = ('visual-linear', 'official', 'complementary')
FUSION_MODES = (*REGIONAL_MODES, *LEGACY_FUSION_MODES)
DEFAULT_WEIGHT = .25
PROVISIONAL_STD_FLOOR = .005
SC_PROMPT = (
    'Evaluate the edit in the last image by comparing it with the earlier references and the instruction. '
    'Locate edited areas in the last image before judging them. Return one JSON object with edit_region '
    '(a list of objects with id, label and bbox_2d in 0–1000 image coordinates), brief reasoning, '
    'and score (exactly two numbers from 0 to 25). The first number is instruction following; '
    'the second is preservation of source content that the instruction did not ask to change. '
    'Higher is better. Use <|bbox_{id}|> to cite a localized region and <|global|> for the overall view.'
)
PQ_PROMPT = (
    'Rate the visual quality of this image. Return one JSON object with brief reasoning and score '
    '(exactly two numbers from 0 to 25). First rate naturalness, including human anatomy, perspective and lighting. '
    'Then rate freedom from visual artifacts, such as extra limbs, distortions, seams, watermarks or blur. '
    'Higher means more natural or fewer artifacts, respectively.'
)
ROI_POLICY = 'sdpose_hands42_scrfd_slots_v2'
MIN_VLM_HAND_DIAGONAL = 24.
HAND_ARM_INDICES = {'left_hand': (7, 6), 'right_hand': (4, 3)}  # (wrist, elbow) in geometry-134 order
VISUAL_REWARDS = {'spatial_face': ('face_consistency', .4), 'spatial_hand': ('hand_anatomy', .6)}
VISUAL_REWARDS_INTERACTION = {
    'spatial_face': ('face_consistency', .35),
    'spatial_hand': ('hand_anatomy', .45),
    'spatial_interaction': ('interaction_quality', .20),
}
SEVERITIES = ('normal', 'mild', 'obvious', 'severe')
REGION_FORMAT = (
    'Return one JSON object with assessable (boolean), score (exactly two numbers in [0,25]), '
    'severity (normal, mild, obvious, or severe), reasoning, and edit_region (optional localized boxes in 0–1000 '
    'coordinates of the last crop). Normal scores 20–25, mild 15–19, obvious 5–14, severe 0–3. '
    'For a genuinely unassessable region, set assessable=false, score=null and severity=null. '
)
FACE_SC_PROMPT = (
    'The first crop is the expected source face and the second is the corresponding generated face. '
    'Score identity preservation first, then preservation of distinctive facial features. Allow expression, '
    'viewpoint and lighting changes. A clearly different identity scores very low. ' + REGION_FORMAT
)
FACE_PQ_PROMPT = (
    'Inspect only the generated face in this crop. Score facial structure first, then freedom from local artifacts. '
    'Inspect eye, nose and mouth alignment, distortions and broken features. Ignore background or clothing. ' + REGION_FORMAT
)
HAND_PQ_PROMPT = (
    'Inspect the generated hand in this crop. Score finger anatomy first (count, separation and connections), '
    'then palm shape and wrist attachment. Treat clear extra fingers, fusion or severe deformation as severe. '
    'Allow natural occlusion and normal finger contact. Judge visible evidence and ignore the background. ' + REGION_FORMAT
)
HAND_CONTEXT_PROMPT = (
    'Inspect this expanded hand-and-forearm crop. Score wrist attachment and forearm-to-hand anatomical continuity '
    'first, then natural separation or contact when another person or hand is nearby. Treat disconnected wrists, '
    'hands attached to the wrong arm, or fused cross-person hands as severe. Allow natural occlusion. ' + REGION_FORMAT
)
INTERACTION_PQ_PROMPT = (
    'Inspect this dual-person interaction crop where two people overlap or are close together. Score natural '
    'front-to-back occlusion and limb boundary separation first, then absence of fused fingers, merged arms, or '
    'anatomical interpenetration. Allow natural holding hands and hugging. Treat merged limbs or fused hands as severe. '
    + REGION_FORMAT
)
STRUCTURE_PROMPT = (
    'Inspect the whole generated image for major human topology defects. Count visible people and examine extra arms '
    'or hands, duplicated limbs, hands attached to the wrong wrist, and unnaturally fused limbs across people. '
    'Allow natural occlusion and contact. Score overall limb connectivity first, then freedom from duplication. '
    + REGION_FORMAT
)


def add_spatial_arguments(parser):
    parser.add_argument('--spatial-model', type=Path, help='Enable a local frozen SpatialReward-8B model')
    parser.add_argument('--spatial-python', type=Path, help='Interpreter for the isolated SpatialReward process')
    parser.add_argument('--spatial-device', default='cpu')
    parser.add_argument('--spatial-references', choices=('rgb',), default='rgb')
    parser.add_argument('--spatial-mode', choices=REGIONAL_MODES, default=DEFAULT_MODE)
    parser.add_argument('--spatial-weight', type=float, help='Default when enabled: .25. Use 0 for scoring only')
    parser.add_argument('--spatial-std-floor', type=float, help='SpatialReward Guarded-GDPO floor (provisional default: .005)')
    parser.add_argument('--spatial-batch-size', type=int, default=2)
    parser.add_argument('--spatial-max-pixels', type=int, default=262144)
    parser.add_argument('--spatial-timeout', type=int, default=900)
    parser.add_argument('--spatial-structure-audit', action='store_true',
                        help='Add one low-resolution whole-image topology check for diagnostics')
    parser.add_argument('--spatial-dual-scale-hand', action='store_true',
                        help='Pair each tight hand crop with an expanded forearm-context crop for wrist/contact evaluation')
    parser.add_argument('--spatial-interaction-crop', action='store_true',
                        help='Add an explicit dual-person interaction crop when two target people overlap or hands are close')
    parser.add_argument('--spatial-min-hand-px', type=float, default=MIN_VLM_HAND_DIAGONAL,
                        help='Minimum target hand diagonal in pixels for VLM hand ROI eligibility')
    parser.add_argument('--spatial-min-face-px', type=float, default=0.,
                        help='Minimum target face short side in pixels for VLM face ROI eligibility (0 disables)')
    parser.add_argument('--spatial-parse-retries', type=int, default=2,
                        help='Bounded single-item deterministic retries on malformed VLM JSON before failing')


def configure_spatial(parser, args):
    weight, floor = args.spatial_weight, args.spatial_std_floor
    dual_scale = getattr(args, 'spatial_dual_scale_hand', False)
    interaction_crop = getattr(args, 'spatial_interaction_crop', False)
    min_hand_px = getattr(args, 'spatial_min_hand_px', MIN_VLM_HAND_DIAGONAL)
    min_face_px = getattr(args, 'spatial_min_face_px', 0.)
    parse_retries = getattr(args, 'spatial_parse_retries', 2)
    if (args.spatial_model is None and (weight is not None or floor is not None or args.spatial_structure_audit
                                        or dual_scale or interaction_crop) or
            weight is not None and not 0 <= weight < 1 or floor is not None and not 0 <= floor <= .5 or
            not math.isfinite(min_hand_px) or min_hand_px < 8. or
            not math.isfinite(min_face_px) or min_face_px < 0. or parse_retries < 0 or
            min(args.spatial_batch_size, args.spatial_max_pixels, args.spatial_timeout) < 1):
        parser.error('Invalid SpatialReward model, weight, variance floor or worker settings')
    if weight is None:
        args.spatial_weight = DEFAULT_WEIGHT if args.spatial_model is not None else 0.
    guarded = args.spatial_weight and getattr(args, 'aggregation', 'gdpo-guarded') == 'gdpo-guarded'
    if floor is not None and not guarded:
        parser.error('--spatial-std-floor requires a positively weighted SpatialReward in Guarded-GDPO')
    if guarded and floor is None:
        args.spatial_std_floor = max(PROVISIONAL_STD_FLOOR, getattr(args, 'std_floor', .001))


def spatial_arguments(args):
    if args.spatial_model is None:
        return []
    arguments = []
    for name, value in vars(args).items():
        if not name.startswith('spatial_') or value is None or value is False:
            continue
        arguments.append('--' + name.replace('_', '-'))
        if value is not True:
            arguments.append(str(value.absolute() if isinstance(value, Path) else value))
    return arguments


@dataclass(frozen=True)
class SpatialTarget:
    roles: tuple
    references: tuple
    instruction: str
    candidate_canvas: dict
    region_plan: dict | None = None
    face_references: dict | None = None

    @property
    def prompt_sha256(self):
        return hashlib.sha256(self.instruction.encode('utf8')).hexdigest()

    def record(self):
        record = {'roles': self.roles, 'references': self.references, 'prompt_sha256': self.prompt_sha256,
                  'candidate_canvas': self.candidate_canvas}
        if self.region_plan is not None:
            record.update(region_plan=self.region_plan, face_references=self.face_references, roi_policy=ROI_POLICY)
        return record


def visual_reward_spec(*, interaction_crop=False):
    return VISUAL_REWARDS_INTERACTION if interaction_crop else VISUAL_REWARDS


def with_spatial_weight(weights, weight, *, interaction_crop=False):
    if not weight:
        return dict(weights)
    total = sum(weights.values())
    spec = visual_reward_spec(interaction_crop=interaction_crop)
    return {**{name: value * (1 - weight) / total for name, value in weights.items()},
            **{name: weight * fraction for name, (_, fraction) in spec.items()}}


def visual_components(report, *, interaction_crop=False, reward_interaction=True):
    spec = visual_reward_spec(interaction_crop=(interaction_crop or report.get('interaction_quality') is not None) and reward_interaction)
    return {name: report[field] for name, (field, _) in spec.items() if report.get(field) is not None}


def spatial_floors(floor, *, interaction_crop=False, reward_interaction=True):
    if floor is None:
        return None
    spec = visual_reward_spec(interaction_crop=interaction_crop and reward_interaction)
    return {name: floor for name in spec}


def roi_box(box, bounds, *, margin=.25, min_aspect_ratio=0.):
    if box is None:
        return None
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or np.any(values[2:] <= values[:2]):
        return None
    padding = np.maximum(2., margin * (values[2:] - values[:2])) if margin else np.zeros(2)
    lo = values[:2] - padding
    hi = values[2:] + padding
    if min_aspect_ratio > 0:
        span = hi - lo
        target_min = min_aspect_ratio * float(span.max())
        for axis in (0, 1):
            if span[axis] < target_min:
                center = .5 * (lo[axis] + hi[axis])
                half = .5 * target_min
                lo[axis], hi[axis] = center - half, center + half
                if lo[axis] < bounds[axis]:
                    shift = bounds[axis] - lo[axis]
                    lo[axis] += shift
                    hi[axis] += shift
                elif hi[axis] > bounds[axis + 2]:
                    shift = hi[axis] - bounds[axis + 2]
                    lo[axis] -= shift
                    hi[axis] -= shift
    left = np.maximum(np.floor(lo), bounds[:2]).astype(int)
    right = np.minimum(np.ceil(hi), bounds[2:]).astype(int)
    return [*map(int, left), *map(int, right)] if (right > left).all() else None


def _validated_wholebody(points, valid, bounds):
    points, valid = np.asarray(points, dtype=float), np.asarray(valid, dtype=bool)
    if points.shape != (134, 2) or valid.shape != (134,):
        raise ValueError('SpatialReward requires geometry-order Hands42 keypoints')
    in_bounds = (valid & np.isfinite(points).all(axis=1) & (points >= bounds[:2]).all(axis=1)
                 & (points < bounds[2:]).all(axis=1))
    return points, in_bounds


def hand_rois(points, valid, bounds, *, slot=0, minimum=8, min_diagonal=MIN_VLM_HAND_DIAGONAL,
              include_wrist=True, skipped=None):
    from ..region_rewards import LEFT21, MIN_HAND_DIAGONAL, RIGHT21

    if points is None:
        return {}
    points, valid = _validated_wholebody(points, valid, bounds)
    threshold = max(float(min_diagonal), MIN_HAND_DIAGONAL)
    rois = {}
    for side, ids in (('left_hand', LEFT21), ('right_hand', RIGHT21)):
        visible = points[ids][valid[ids]]
        if len(visible) < minimum:
            continue
        lo, hi = visible.min(axis=0), visible.max(axis=0)
        diagonal = float(np.linalg.norm(hi - lo))
        if diagonal < threshold:
            if skipped is not None:
                skipped[f'{slot}:{side}'] = {'reason': 'hand_too_small', 'diagonal_px': diagonal,
                                             'min_diagonal_px': threshold}
            continue
        if include_wrist:
            wrist_idx = HAND_ARM_INDICES[side][0]
            if valid[wrist_idx]:
                lo = np.minimum(lo, points[wrist_idx])
                hi = np.maximum(hi, points[wrist_idx])
        box = roi_box([*(lo - 1), *(hi + 1)], bounds, margin=.35, min_aspect_ratio=.75)
        if box is not None:
            rois[f'{slot}:{side}'] = box
    return rois


def hand_context_rois(points, valid, bounds, *, slot=0, minimum=8, min_diagonal=MIN_VLM_HAND_DIAGONAL):
    """Expanded hand-and-forearm ROIs to inspect wrist attachment and nearby hand interaction."""
    from ..region_rewards import LEFT21, MIN_HAND_DIAGONAL, RIGHT21

    if points is None:
        return {}
    points, valid = _validated_wholebody(points, valid, bounds)
    threshold = max(float(min_diagonal), MIN_HAND_DIAGONAL)
    rois = {}
    for side, ids in (('left_hand', LEFT21), ('right_hand', RIGHT21)):
        visible = points[ids][valid[ids]]
        if len(visible) < minimum:
            continue
        lo, hi = visible.min(axis=0), visible.max(axis=0)
        if float(np.linalg.norm(hi - lo)) < threshold:
            continue
        wrist_idx, elbow_idx = HAND_ARM_INDICES[side]
        anchors = [lo, hi]
        margin = .85
        if valid[wrist_idx]:
            wrist = points[wrist_idx]
            anchors.append(wrist)
            if valid[elbow_idx]:
                elbow = points[elbow_idx]
                anchors.append(wrist + .65 * (elbow - wrist))
                margin = .35
        stacked = np.vstack(anchors)
        box = roi_box([*(stacked.min(axis=0) - 1), *(stacked.max(axis=0) + 1)], bounds, margin=margin)
        if box is not None:
            rois[f'{slot}:{side}'] = box
    return rois


def interaction_roi(poses, bounds, *, min_box_iou=.05, hand_proximity_ratio=.12):
    """Build a dual-person interaction ROI when people overlap or hands are close."""
    if len(poses) != 2 or any(p is None for p in poses):
        return None
    a, b = poses[0].box, poses[1].box
    inter_lo = np.maximum(a[:2], b[:2])
    inter_hi = np.minimum(a[2:], b[2:])
    inter_area = float(np.maximum(0., inter_hi - inter_lo).prod())
    union_area = max(1., float(np.maximum(0., a[2:] - a[:2]).prod() + np.maximum(0., b[2:] - b[:2]).prod() - inter_area))
    box_iou = inter_area / union_area
    diagonal = max(1., float(np.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1])))
    close_boxes = []
    for p0_side in (4, 7):
        if poses[0].wholebody is None or not poses[0].wholebody_valid[p0_side]:
            continue
        pt0 = poses[0].wholebody[p0_side]
        for p1_side in (4, 7):
            if poses[1].wholebody is None or not poses[1].wholebody_valid[p1_side]:
                continue
            pt1 = poses[1].wholebody[p1_side]
            if float(np.linalg.norm(pt0 - pt1)) <= hand_proximity_ratio * diagonal:
                close_boxes.append(np.concatenate((np.minimum(pt0, pt1) - .04 * diagonal,
                                                   np.maximum(pt0, pt1) + .04 * diagonal)))
    regions = []
    if box_iou >= min_box_iou and inter_area > 0:
        regions.append(np.concatenate((inter_lo, inter_hi)))
    regions.extend(close_boxes)
    if not regions:
        return None
    stacked = np.vstack(regions)
    merged = [float(stacked[:, 0].min()), float(stacked[:, 1].min()),
              float(stacked[:, 2].max()), float(stacked[:, 3].max())]
    crop = roi_box(merged, bounds, margin=.35)
    if crop is None or min(crop[2] - crop[0], crop[3] - crop[1]) < 32:
        return None
    return crop


def checked_crop(box, bounds):
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or
            any(type(value) is not int for value in box) or
            not (bounds[0] <= box[0] < box[2] <= bounds[2] and bounds[1] <= box[1] < box[3] <= bounds[3])):
        raise ValueError('SpatialReward ROI lies outside its bound Canvas')
    return list(box)


def spatial_target(condition, reference_mode, *, slot_sources=None, region_plan=None, spatial_mode=DEFAULT_MODE):
    profile = condition.get('profile')
    images = condition.get('images', ())
    if (profile not in ROLES or tuple(entry.get('role') for entry in images) != ROLES[profile]
            or condition.get('primary_source_index') != 0):
        raise ValueError('SpatialReward requires ordered Native references with Source A at image 0')
    if reference_mode not in ('rgb', 'guides'):
        raise ValueError('Unknown SpatialReward reference mode')
    if region_plan is not None and reference_mode != 'rgb':
        raise ValueError('Face/hand SpatialReward requires RGB sources')
    entries = [entry for entry in images if reference_mode == 'guides' or entry['role'] in SOURCE_ROLES]
    roles = tuple(entry['role'] for entry in entries)
    references = []
    target_canvas = None
    for entry in images:
        canvas = CanvasSpec.from_record(entry['canvas'])
        if (canvas.fingerprint() != entry['canvas_id'] or entry['space'] not in ('original', 'canvas')
                or entry['role'] not in SOURCE_ROLES and entry['canvas_id'] != condition['target_canvas_id']):
            raise ValueError('SpatialReward references differ from their bound Canvases')
        if entry['role'] not in SOURCE_ROLES:
            target_canvas = canvas
        if entry['role'] in roles:
            path = verified(entry['file'])
            padded = entry['space'] == 'canvas'
            references.append({**entry['file'], 'path': str(path), 'crop': canvas.valid_rect if padded else None,
                               'size': (canvas.canvas_hw if padded else canvas.original_hw)[::-1]})
    names = {
        'source': 'Source A', 'source_a': 'Source A', 'source_b': 'Source B', 'target_pose': 'target skeleton',
        'combined_pose': 'combined target skeleton', 'person_0_pose': 'target skeleton for slot 0',
        'person_1_pose': 'target skeleton for slot 1',
    }
    order = ', '.join(f'{i + 1} = {names[role]}' for i, role in enumerate(roles))
    count = 'one person' if profile == 'single_2ref' else 'two distinct people'
    guidance = ('Follow the supplied target skeletons.' if reference_mode == 'guides' else
                'Judge the visible change of pose. The exact target skeleton is not provided.')
    if profile == 'dual_source_5ref' and reference_mode == 'guides':
        if slot_sources is None:
            raise ValueError('Dual-source guided SpatialReward requires the Native slot-to-source binding')
        slots = tuple(slot_sources)
        if len(slots) != 2 or any(type(slot) is not int for slot in slots) or set(slots) != {0, 1}:
            raise ValueError('Invalid SpatialReward slot-to-source binding')
        guidance += f' Slot 0 belongs to Source {"AB"[slots[0]]}; slot 1 belongs to Source {"AB"[slots[1]]}.'
    elif profile == 'dual_4ref' and reference_mode == 'guides':
        evidence = (condition.get('person_order') or {}).get('evidence') or {}
        left, slot0 = evidence.get('left_actor'), (condition.get('person_order') or {}).get('slot0_identity')
        if left in ('A', 'B') and slot0 in ('A', 'B'):
            side = 'left' if left == slot0 else 'right'
            guidance += f' Slot 0 is the person on the {side} in Source A.'
    instruction = (f'Reference order: {order}. Image {len(roles) + 1} is the edit. '
                   f'Change the pose of {count}. {guidance} Preserve original identities, clothing, hairstyle and '
                   'body proportions. Preserve the scene and background from Source A. Keep natural anatomy and clean details.')
    candidate_canvas = {'size': target_canvas.canvas_hw[::-1], 'crop': target_canvas.valid_rect}
    if region_plan is None:
        return SpatialTarget(roles, tuple(references), instruction, candidate_canvas)

    target_rois, source_faces = region_plan['target_rois'], region_plan['source_faces']
    slots = range(1 if profile == 'single_2ref' else 2)
    allowed = {f'{slot}:{part}' for slot in slots for part in ('face', 'left_hand', 'right_hand')}
    if profile != 'single_2ref':
        allowed.add('0_1:interaction')
    if set(target_rois) - allowed or set(source_faces) != {key for key in target_rois if key.endswith(':face')}:
        raise ValueError('SpatialReward region plan must bind each eligible face to its Native source slot')
    for box in target_rois.values():
        checked_crop(box, target_canvas.valid_rect)
    if profile == 'dual_source_5ref' and (slot_sources is None or
            len(slot_sources) != 2 or any(type(index) is not int for index in slot_sources) or set(slot_sources) != {0, 1}):
        raise ValueError('Dual-source SpatialReward requires the Native slot-to-source binding')
    face_references = {}
    for key, item in source_faces.items():
        index = item['source_index']
        expected = slot_sources[int(key.split(':')[0])] if profile == 'dual_source_5ref' else 0
        if type(index) is not int or index != expected:
            raise ValueError('SpatialReward face ROI differs from the Native source binding')
        entry = images[index]
        canvas = CanvasSpec.from_record(entry['canvas'])
        box = np.asarray(checked_crop(item['box'], canvas.valid_rect), dtype=float)
        ref = references[index]
        if entry['space'] == 'original':
            sx, sy = canvas.scale_xy
            x, y = canvas.offset_xy
            box = (box - [x, y, x, y]) / [sx, sy, sx, sy]
        crop = roi_box(box, (0, 0, *ref['size']), margin=0)
        if crop is None:
            raise ValueError('SpatialReward face ROI does not intersect its Source image')
        face_references[key] = {**ref, 'crop': crop}
    instruction = FACE_SC_PROMPT + '\n' + FACE_PQ_PROMPT + '\n' + HAND_PQ_PROMPT
    plan = {'target_rois': target_rois, 'source_faces': source_faces,
            'slot_sources': list(slot_sources) if slot_sources is not None else None}
    if region_plan.get('skipped_hands'):
        plan['skipped_hands'] = region_plan['skipped_hands']
    if region_plan.get('skipped_faces'):
        plan['skipped_faces'] = region_plan['skipped_faces']
    if spatial_mode == FACE_ID_HAND_MODE:
        instruction = FACE_SC_PROMPT + chr(10) + HAND_PQ_PROMPT
    return SpatialTarget(roles, tuple(references), instruction, candidate_canvas, plan, face_references)


def _two_scores(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 2 or
            any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 25 for value in values)):
        raise ValueError('SpatialReward requires two finite numeric scores in [0, 25]')
    return list(values)


def _json_object(text):
    decoder = json.JSONDecoder()
    candidates = []
    index = 0
    while True:
        start = text.find('{', index)
        if start < 0:
            break
        try:
            payload, end = decoder.raw_decode(text, start)
        except ValueError:
            index = start + 1
            continue
        if isinstance(payload, dict):
            candidates.append(payload)
        index = end
    if not candidates:
        if '{' not in text or text.rfind('}') <= text.find('{'):
            raise ValueError('SpatialReward returned no JSON object')
        raise ValueError('SpatialReward returned malformed JSON')
    payload = candidates[-1]
    try:
        # Verify nested metadata as well before forwarding it through JSONL.
        json.dumps(payload, allow_nan=False)
    except ValueError as exc:
        raise ValueError('SpatialReward returned malformed JSON') from exc
    return payload


def parse_response(text, *, stream='sc'):
    payload = _json_object(text)
    # SpatialReward-8B also emits explicit named PQ fields. Preserve their
    # semantics and apply the same numeric checks as for an ordered score list.
    if stream == 'pq' and 'score' not in payload:
        values = [payload.get('naturalness'), payload.get('artifacts')]
    else:
        values = payload.get('score')
    evidence = {key: payload[key] for key in ('edit_region', 'reasoning') if key in payload}
    return {'score': _two_scores(values), 'evidence': evidence}


def parse_scores(text, *, stream='sc'):
    return parse_response(text, stream=stream)['score']


def spatial_score(semantic, quality, mode):
    follow, consistency = _two_scores(semantic)
    naturalness, artifacts = _two_scores(quality)
    sc = (.6 * follow + .4 * consistency) / 25.
    pq = (.5 * naturalness + .5 * artifacts) / 25.
    if mode not in LEGACY_FUSION_MODES:
        raise ValueError('Unknown SpatialReward fusion mode')
    if mode == 'visual-linear':
        reward = (.4 * consistency + .3 * naturalness + .3 * artifacts) / 25.
    else:
        semantic_score = sc if mode == 'official' else consistency / 25.
        reward = semantic_score**.8 * pq**.2
    return {'instruction_following': follow, 'source_consistency': consistency,
            'naturalness': naturalness, 'artifact_free': artifacts, 'sc': sc, 'pq': pq,
            'reward': reward}


def _region_value(record):
    assessable = record.get('assessable')
    severity = record.get('severity')
    if assessable is False and record.get('score') is None and severity is None:
        return 0.
    if assessable is not True or severity not in SEVERITIES:
        raise ValueError('SpatialReward regional assessability or severity is invalid')
    value = sum(_two_scores(record.get('score'))) / 50.
    return min(value, .12) if severity == 'severe' else value


def parse_region_response(text):
    payload = _json_object(text)
    _region_value(payload)
    return {key: payload[key] for key in ('assessable', 'score', 'severity', 'reasoning', 'edit_region') if key in payload}


def _stream_status(streams):
    unassessable = [name for name, rec in streams.items() if not rec['assessable']]
    if not unassessable:
        return 'scored', []
    if len(unassessable) == len(streams):
        return 'unassessable', unassessable
    return 'partial_unassessable', unassessable


def region_score(rows, region_ids, *, mode=DEFAULT_MODE):
    from ..region_rewards import person_balance

    if not isinstance(rows, dict) or set(rows) != set(region_ids):
        raise ValueError('SpatialReward returned a different region set')
    regions, faces, hands = {}, {}, {}
    interaction = None
    for key, row in sorted(rows.items()):
        face = key.endswith(':face')
        is_interaction = key.endswith(':interaction')
        if row is None:
            score = 0.
            regions[key] = {'status': 'missing_detection', 'score': score}
        else:
            if face and mode == FACE_ID_HAND_MODE:
                sc = row['sc']
                streams = {'sc': sc}
                score = _region_value(sc)
                if sc.get('severity') == 'severe':
                    score = min(score, .12)
            else:
                pq = row['pq']
                score = _region_value(pq)
                streams = {'pq': pq}
                if face:
                    sc = row['sc']
                    streams['sc'] = sc
                    # Each unassessable stream contributes 0 while preserving valid signal from the other stream.
                    score = .5 * (_region_value(sc) + score)
                    if 'severe' in (sc.get('severity'), pq.get('severity')):
                        score = min(score, .12)
                elif not is_interaction and 'context_pq' in row:
                    ctx = row['context_pq']
                    streams['context_pq'] = ctx
                    score = .7 * score + .3 * _region_value(ctx)
                    if 'severe' in (pq.get('severity'), ctx.get('severity')):
                        score = min(score, .12)
            status, unassessable_streams = _stream_status(streams)
            entry = {**row, 'status': status, 'score': score}
            if 'sc' in streams and streams['sc'].get('assessable'):
                entry['sc_score'] = _region_value(streams['sc'])
            if 'pq' in streams and streams['pq'].get('assessable'):
                entry['pq_score'] = _region_value(streams['pq'])
            if unassessable_streams:
                entry['unassessable_streams'] = unassessable_streams
            regions[key] = entry
        if is_interaction:
            interaction = score
            continue
        slot = key.split(':')[0]
        if face:
            faces[slot] = score
        else:
            hands.setdefault(slot, []).append(score)
    hands = {slot: .5 * (sum(scores) / len(scores) + min(scores)) for slot, scores in hands.items()}
    face_score = person_balance(list(faces.values())) if faces else None
    hand_score = person_balance(list(hands.values())) if hands else None
    spec = visual_reward_spec(interaction_crop=interaction is not None)
    by_field = {'face_consistency': face_score, 'hand_anatomy': hand_score, 'interaction_quality': interaction}
    active = [(fraction, by_field[field]) for field, fraction in spec.values() if by_field[field] is not None]
    reward = sum(weight * value for weight, value in active) / sum(weight for weight, _ in active) if active else None
    result = {'reward': reward, 'face_consistency': face_score, 'hand_anatomy': hand_score, 'regions': regions,
              'person_face_scores': faces, 'person_hand_anatomy': hands}
    if interaction is not None:
        result['interaction_quality'] = interaction
    return result
