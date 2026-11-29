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
FUSION_MODES = (DEFAULT_MODE, 'visual-linear', 'official', 'complementary')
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
ROI_POLICY = 'sdpose_hands42_scrfd_slots_v1'
VISUAL_REWARDS = {'spatial_face': ('face_consistency', .4), 'spatial_hand': ('hand_anatomy', .6)}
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
    parser.add_argument('--spatial-mode', choices=(DEFAULT_MODE,), default=DEFAULT_MODE)
    parser.add_argument('--spatial-weight', type=float, help='Default when enabled: .25. Use 0 for scoring only')
    parser.add_argument('--spatial-std-floor', type=float, help='SpatialReward Guarded-GDPO floor (provisional default: .005)')
    parser.add_argument('--spatial-batch-size', type=int, default=2)
    parser.add_argument('--spatial-max-pixels', type=int, default=262144)
    parser.add_argument('--spatial-timeout', type=int, default=900)
    parser.add_argument('--spatial-structure-audit', action='store_true',
                        help='Add one low-resolution whole-image topology check for diagnostics')


def configure_spatial(parser, args):
    weight, floor = args.spatial_weight, args.spatial_std_floor
    if (args.spatial_model is None and (weight is not None or floor is not None or args.spatial_structure_audit) or
            weight is not None and not 0 <= weight < 1 or floor is not None and not 0 <= floor <= .5 or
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


def with_spatial_weight(weights, weight):
    if not weight:
        return dict(weights)
    total = sum(weights.values())
    return {**{name: value * (1 - weight) / total for name, value in weights.items()},
            **{name: weight * fraction for name, (_, fraction) in VISUAL_REWARDS.items()}}


def visual_components(report):
    return {name: report[field] for name, (field, _) in VISUAL_REWARDS.items() if report.get(field) is not None}


def spatial_floors(floor):
    return {name: floor for name in VISUAL_REWARDS} if floor is not None else None


def roi_box(box, bounds, *, margin=.25):
    if box is None:
        return None
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or np.any(values[2:] <= values[:2]):
        return None
    padding = np.maximum(2., margin * (values[2:] - values[:2])) if margin else np.zeros(2)
    left = np.maximum(np.floor(values[:2] - padding), bounds[:2]).astype(int)
    right = np.minimum(np.ceil(values[2:] + padding), bounds[2:]).astype(int)
    return [*map(int, left), *map(int, right)] if (right > left).all() else None


def hand_rois(points, valid, bounds, *, slot=0, minimum=8):
    from ..region_rewards import LEFT21, MIN_HAND_DIAGONAL, RIGHT21

    if points is None:
        return {}
    points, valid = np.asarray(points, dtype=float), np.asarray(valid, dtype=bool)
    if points.shape != (134, 2) or valid.shape != (134,):
        raise ValueError('SpatialReward requires geometry-order Hands42 keypoints')
    valid = (valid & np.isfinite(points).all(axis=1) & (points >= bounds[:2]).all(axis=1)
             & (points < bounds[2:]).all(axis=1))
    rois = {}
    for side, ids in (('left_hand', LEFT21), ('right_hand', RIGHT21)):
        visible = points[ids][valid[ids]]
        if len(visible) < minimum:
            continue
        lo, hi = visible.min(axis=0), visible.max(axis=0)
        if np.linalg.norm(hi - lo) < MIN_HAND_DIAGONAL:
            continue
        box = roi_box([*(lo - 1), *(hi + 1)], bounds, margin=.35)
        if box is not None:
            rois[f'{slot}:{side}'] = box
    return rois


def checked_crop(box, bounds):
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or
            any(type(value) is not int for value in box) or
            not (bounds[0] <= box[0] < box[2] <= bounds[2] and bounds[1] <= box[1] < box[3] <= bounds[3])):
        raise ValueError('SpatialReward ROI lies outside its bound Canvas')
    return list(box)


def spatial_target(condition, reference_mode, *, slot_sources=None, region_plan=None):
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
    return SpatialTarget(roles, tuple(references), instruction, candidate_canvas, plan, face_references)


def _two_scores(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 2 or
            any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 25 for value in values)):
        raise ValueError('SpatialReward requires two finite numeric scores in [0, 25]')
    return list(values)


def _json_object(text):
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end <= start:
        raise ValueError('SpatialReward returned no JSON object')
    try:
        payload = json.loads(text[start:end + 1])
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
    if mode not in FUSION_MODES[1:]:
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


def region_score(rows, region_ids):
    from ..region_rewards import person_balance

    if not isinstance(rows, dict) or set(rows) != set(region_ids):
        raise ValueError('SpatialReward returned a different region set')
    regions, faces, hands = {}, {}, {}
    for key, row in sorted(rows.items()):
        face = key.endswith(':face')
        if row is None:
            score = 0.
            regions[key] = {'status': 'missing_detection', 'score': score}
        else:
            pq = row['pq']
            score = _region_value(pq)
            if face:
                sc = row['sc']
                score = .5 * (_region_value(sc) + score)
                if 'severe' in (sc.get('severity'), pq.get('severity')):
                    score = min(score, .12)
            status = 'scored' if pq['assessable'] and (not face or sc['assessable']) else 'unassessable'
            regions[key] = {**row, 'status': status, 'score': score}
        slot = key.split(':')[0]
        if face:
            faces[slot] = score
        else:
            hands.setdefault(slot, []).append(score)
    hands = {slot: .5 * (sum(scores) / len(scores) + min(scores)) for slot, scores in hands.items()}
    face_score = person_balance(list(faces.values())) if faces else None
    hand_score = person_balance(list(hands.values())) if hands else None
    active = [(weight, value) for weight, value in ((.4, face_score), (.6, hand_score)) if value is not None]
    reward = sum(weight * value for weight, value in active) / sum(weight for weight, _ in active) if active else None
    return {'reward': reward, 'face_consistency': face_score, 'hand_anatomy': hand_score, 'regions': regions,
            'person_face_scores': faces, 'person_hand_anatomy': hands}
