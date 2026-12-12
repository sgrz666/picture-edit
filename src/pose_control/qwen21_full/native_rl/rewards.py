"""Fixed target eligibility and identity-blind matching for rendered images."""

from dataclasses import dataclass
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment


SINGLE_WEIGHTS = {'pose': .45, 'identity': .40, 'background': .15}
DUAL_WEIGHTS = {'pose': .27, 'identity': .23, 'binding': .18, 'layout': .13, 'contact': .09, 'background': .10}
DUAL_UNLABELED = {'pose': 20, 'hands': 15, 'identity': 15, 'binding': 15, 'layout': 5, 'background': 5}
V911_DUAL_RATIOS = {'pose': 20, 'hands': 15, 'identity': 20, 'binding': 10, 'layout': 5, 'background': 5}
HANDS42_RATIOS = {
    'single': {'pose': 30, 'hands': 20, 'identity': 25, 'background': 15},
    'dual': {'pose': 20, 'hands': 15, 'identity': 20, 'binding': 15, 'layout': 8, 'contact': 7, 'background': 5},
}
OKS_SIGMAS = np.array([.026, .025, .025, .035, .035, .079, .079, .072, .072,
                       .062, .062, .107, .107, .087, .087, .089, .089])
PART_POINTS = ((0,), (5, 6, 11, 12), (5, 7), (7, 9), (9,), (6, 8), (8, 10),
               (10,), (11, 13), (13, 15), (15,), (12, 14), (14, 16), (16,))


def reward_weights(scene, *, pose_only, background_weight=None, profile='legacy', spatial_weight=0.,
                   appearance_weight=0., interaction_crop=False, custom_weights=None, contact_weight=None,
                   person_count_weight=None):
    from .spatial_reward import with_spatial_weight

    if pose_only:
        return {'pose': 1.}
    if custom_weights is not None:
        if not isinstance(custom_weights, dict) or not custom_weights or any(v < 0 for v in custom_weights.values()):
            raise ValueError('Custom reward weights must be a nonempty mapping of nonnegative numbers')
        total = float(sum(custom_weights.values()))
        if total <= 0:
            raise ValueError('Custom reward weights must sum to a positive value')
        return {k: float(v) / total for k, v in custom_weights.items() if float(v) > 0}
    if profile in ('dual-unlabeled', 'v911_dual') and scene != 'dual':
        raise ValueError(f'{profile} requires a dual Native profile')
    if profile in ('hands42', 'dual-unlabeled', 'v911_dual'):
        if profile == 'v911_dual':
            ratios = dict(V911_DUAL_RATIOS)
            if contact_weight is not None and contact_weight > 0:
                ratios['contact'] = float(contact_weight)
        else:
            ratios = DUAL_UNLABELED if profile == 'dual-unlabeled' else HANDS42_RATIOS[scene]
        total = sum(ratios.values())
        weights = {name: value / total for name, value in ratios.items()}
    else:
        weights = dict(SINGLE_WEIGHTS if scene == 'single' else DUAL_WEIGHTS)
    if scene == 'dual' and profile != 'v911_dual':
        weights = {name: weight * .95 for name, weight in weights.items()}
        weights['person_count'] = .05
    elif scene == 'dual' and person_count_weight:
        weights = {name: weight * (1. - person_count_weight) for name, weight in weights.items()}
        weights['person_count'] = float(person_count_weight)
    if background_weight is not None:
        factor = (1 - background_weight) / (1 - weights.pop('background', 0.))
        weights = {name: weight * factor for name, weight in weights.items()}
        if background_weight:
            weights['background'] = background_weight
    if appearance_weight:
        if not 0 < appearance_weight < 1:
            raise ValueError('Appearance weight must lie in (0, 1)')
        total = sum(weights.values())
        weights = {name: weight * (1 - appearance_weight) / total for name, weight in weights.items()}
        weights['appearance'] = appearance_weight
    return with_spatial_weight(weights, spatial_weight, interaction_crop=interaction_crop)


def evaluator_assets(models_root):
    from pathlib import Path
    from src.evaluation import native_kprpe, sdpose

    files = sdpose.scoring_model_files() + [Path(sdpose.__file__), Path(native_kprpe.__file__)]
    files += [Path(models_root) / 'antelopev2' / name for name in ('scrfd_10g_bnkps.onnx', 'glintr100.onnx')]
    return sorted(set(files))


@dataclass(frozen=True)
class PersonPose:
    points: np.ndarray
    valid: np.ndarray
    box: np.ndarray
    wholebody: np.ndarray | None = None
    wholebody_valid: np.ndarray | None = None


@dataclass(frozen=True)
class RewardTarget:
    poses: tuple
    identities: tuple
    content_hw: tuple
    contacts: tuple = ()
    background: object | None = None
    background_status: str = 'alignment_unverified'
    spatial: object | None = None
    contact_status: str = 'no_contact_evidence'
    contact_label_count: int = 0
    appearance: tuple = ()
    target_box_iou: float | None = None
    target_hand_proximity: float | None = None
    target_detections: int | None = None


class UnscorableTarget(ValueError):
    """Fixed target pose is missing or ambiguous."""


def _assign(scores, minimum):
    """One-to-one slot assignment, allowing a slot to remain unmatched."""
    slots, count = scores.shape
    allowed = np.where(scores >= minimum, scores, -1.)
    _, columns = linear_sum_assignment(np.concatenate((allowed, np.zeros((slots, slots))), axis=1), maximize=True)
    return tuple(int(i) if i < count else None for i in columns)


def _iou(a, b):
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return intersection / max(1., np.maximum(0, a[2:] - a[:2]).prod() + np.maximum(0, b[2:] - b[:2]).prod() - intersection)


def _pose_score(target, predicted, diagonal):
    valid = target.valid
    if not valid.any():
        raise ValueError('Pose reward requires visible target joints')
    if predicted is None:
        return 0., 0., 0.
    matched = valid & predicted.valid
    distance = np.linalg.norm(predicted.points[matched] - target.points[matched], axis=1)
    area = max(1., (target.box[2:] - target.box[:2]).prod())
    oks = np.exp(-distance**2 / (8 * area * OKS_SIGMAS[matched]**2)).sum() / valid.sum()
    return float(oks), float((distance < .02 * diagonal).sum() / valid.sum()), float(matched.sum() / valid.sum())


def _part(pose, part):
    ids = list(PART_POINTS[part])
    if pose is None or not pose.valid[ids].all():
        return None
    return pose.points[ids].mean(axis=0)


def _cosine(a, b):
    cosine = float(a @ b)
    if not np.isfinite(cosine):
        raise ValueError('Non-finite identity similarity')
    return float(np.clip(cosine, -1, 1))


def rendered_rgb(image):
    if image.mode == 'RGBA':
        background = Image.new('RGBA', image.size, (128, 128, 128, 255))
        image = Image.alpha_composite(background, image)
    return image.convert('RGB')


def _hand_proximity(poses, diagonal):
    if len(poses) != 2 or diagonal <= 0:
        return None
    distances = []
    for i0 in (4, 7):
        p0 = poses[0]
        if p0.wholebody is None or not p0.wholebody_valid[i0]:
            continue
        for i1 in (4, 7):
            p1 = poses[1]
            if p1.wholebody is None or not p1.wholebody_valid[i1]:
                continue
            distances.append(float(np.linalg.norm(p0.wholebody[i0] - p1.wholebody[i1])) / diagonal)
    return min(distances) if distances else None


def score_candidate(target, poses, identities, *, face_boxes=None, appearance_features=None,
                    dual_scale_hand=False, min_hand_px=None):
    from ..region_rewards import person_balance, pose_metrics

    if len(poses) != len(identities):
        raise ValueError('Generated face features must follow the detected pose order')
    if appearance_features is not None and len(poses) != len(appearance_features):
        raise ValueError('Generated appearance features must follow the detected pose order')
    diagonal = float(np.hypot(*target.content_hw))
    scores = np.empty((len(target.poses), len(poses)))
    for i, gt in enumerate(target.poses):
        for j, pose in enumerate(poses):
            oks, _, _ = _pose_score(gt, pose, diagonal)
            scores[i, j] = .6 * _iou(gt.box, pose.box) + .4 * oks
    match = _assign(scores, .10)
    assigned = [poses[j] if j is not None else None for j in match]
    faces = [identities[j] if j is not None else None for j in match]
    pose_rows = [_pose_score(gt, pred, diagonal) for gt, pred in zip(target.poses, assigned)]
    oks, pck, recall = np.asarray(pose_rows).T
    reward = {'pose': float(person_balance(oks))}
    eligible = [i for i, source in enumerate(target.identities) if source is not None]
    seen = [i for i in eligible if faces[i] is not None]
    cosines = {i: _cosine(faces[i], target.identities[i]) for i in seen}
    confident_detections = sum(int(pose.valid.sum()) >= 4 for pose in poses)
    details = {'person_pose': oks.tolist(), 'pck_002': float(pck.mean()), 'joint_recall': float(recall.mean()),
               'matched_people': sum(j is not None for j in match), 'detections': len(poses),
               'confident_detections': confident_detections,
               'id_eligible': len(eligible), 'id_missing': len(eligible) - len(seen),
               'id_cosine': [cosines.get(i) for i in range(len(target.poses))],
               'worst_person_pose': float(oks.min())}
    if eligible:
        identity = [(cosines[i] + 1.) / 2. if i in seen else 0. for i in eligible]
        reward['identity'] = person_balance(identity)
        details['worst_person_identity'] = min(identity)
        details['person_identity'] = dict(zip(map(str, eligible), identity, strict=True))
    if target.appearance and any(feat is not None for feat in target.appearance) and appearance_features is not None:
        from .appearance import score_appearance

        matched_app = [appearance_features[j] if j is not None else None for j in match]
        app_reward, app_details = score_appearance(target.appearance, matched_app)
        if app_reward is not None:
            reward['appearance'] = app_reward
            details.update(app_details)
    eligible_hands = []
    person_hands = []
    for i, (gt, pred) in enumerate(zip(target.poses, assigned)):
        hand_pck = None
        if gt.wholebody is not None:
            regions = pose_metrics(gt.wholebody, gt.wholebody_valid,
                                   None if pred is None else pred.wholebody,
                                   None if pred is None else pred.wholebody_valid, target.content_hw)
            hand_pck = regions['hands']['pck_002']
            eligible_hands.extend(regions[side] for side in ('left_hand', 'right_hand')
                                if regions[side]['applicable'])
            if regions['hands']['applicable']:
                person_hands.append(regions['hands']['training_reward'])
                details[f'person{i}_hands_reward'] = person_hands[-1]
        details[f'person{i}_hand_pck_002'] = hand_pck
    details['eligible_hands'] = len(eligible_hands)
    if eligible_hands:
        reward['hands'] = person_balance(person_hands)
        details['worst_person_hands'] = min(person_hands)
        details['hands_placement'] = float(np.mean([hand['placement_reward'] for hand in eligible_hands]))
        gesture = [hand['gesture_reward'] for hand in eligible_hands if hand['gesture_reward'] is not None]
        details['hands_gesture'] = float(np.mean(gesture)) if gesture else None
        details['eligible_gestures'] = len(gesture)
    if face_boxes is not None:
        from .spatial_reward import MIN_VLM_HAND_DIAGONAL, hand_context_rois, hand_rois, interaction_roi, roi_box

        bounds = target.spatial.candidate_canvas['crop']
        hand_floor = MIN_VLM_HAND_DIAGONAL if min_hand_px is None else float(min_hand_px)
        plan_rois = target.spatial.region_plan['target_rois']
        rois, context_rois = {}, {}
        for slot, index in enumerate(match):
            if index is None:
                continue
            pose = poses[index]
            face = roi_box(face_boxes[index], bounds)
            if face is not None:
                rois[f'{slot}:face'] = face
            rois.update(hand_rois(pose.wholebody, pose.wholebody_valid, bounds, slot=slot, minimum=4,
                                  min_diagonal=min(hand_floor, 16.)))
            if dual_scale_hand:
                context_rois.update(hand_context_rois(pose.wholebody, pose.wholebody_valid, bounds, slot=slot,
                                                      minimum=4, min_diagonal=min(hand_floor, 16.)))
        if '0_1:interaction' in plan_rois and all(p is not None for p in assigned):
            cand_interaction = interaction_roi(assigned, bounds)
            rois['0_1:interaction'] = cand_interaction if cand_interaction is not None else list(plan_rois['0_1:interaction'])
        filtered_rois = {key: value for key, value in rois.items() if key in plan_rois}
        details['spatial_rois'] = filtered_rois
        if dual_scale_hand:
            details['spatial_hand_context_rois'] = {key: value for key, value in context_rois.items()
                                                    if key in filtered_rois}
        if len(target.poses) == 2:
            overlaps = []
            slot0_hands = [(k, np.asarray(v, dtype=float)) for k, v in filtered_rois.items()
                           if k.startswith('0:') and k.endswith('_hand')]
            slot1_hands = [(k, np.asarray(v, dtype=float)) for k, v in filtered_rois.items()
                           if k.startswith('1:') and k.endswith('_hand')]
            for k0, b0 in slot0_hands:
                for k1, b1 in slot1_hands:
                    iou = float(_iou(b0, b1))
                    if iou > .15:
                        overlaps.append({'left': k0, 'right': k1, 'iou': iou})
            if overlaps:
                details['hand_overlap_pairs'] = overlaps
    if len(target.poses) == 2:
        gt_box_iou = float(_iou(target.poses[0].box, target.poses[1].box)) if target.target_box_iou is None else target.target_box_iou
        details['target_box_iou'] = gt_box_iou
        details['target_min_visible_joints'] = int(min(p.valid.sum() for p in target.poses))
        if target.target_detections is not None and target.target_detections > 2:
            # Scenes with verified background bystanders in Source A/Target should not fail count when both actors match.
            details['target_detections'] = target.target_detections
            valid_count = (details['matched_people'] == 2 and 2 <= len(poses) <= target.target_detections)
            details['person_count_error'] = not valid_count
            details['two_person_detected'] = valid_count
        else:
            details['person_count_error'] = len(poses) != 2
            details['two_person_detected'] = len(poses) == details['matched_people'] == 2
        reward['person_count'] = float(not details['person_count_error'])
        details['occlusion_consistency'] = None
        details['occlusion_status'] = 'generated_depth_order_unavailable'
        details['mesh_intersection_status'] = 'generated_mesh_unavailable'
        details['contact_status'] = 'eligible_2d_proxy' if target.contacts else target.contact_status
        details['contact_label_count'] = target.contact_label_count
        details['contact_scored_pairs'] = len(target.contacts)
        reward['layout'] = 0.
        if all(p is not None for p in assigned):
            def layout(pair):
                a, b = (pose.box for pose in pair)
                shift = (b[:2] + b[2:] - a[:2] - a[2:]) / (2 * diagonal)
                scales = np.log(np.maximum(1, np.stack((a[2:] - a[:2], b[2:] - b[:2]))) / diagonal)
                return shift, scales

            gd, gs = layout(target.poses)
            pd, ps = layout(assigned)
            reward['layout'] = float(np.exp(-.5 * (np.sum(((gd - pd) / .10)**2) + np.mean(((gs - ps) / .35)**2))))
        if len(eligible) == 2:
            reward['binding'] = 0.
            details['id_swap'] = None
            details['identity_collapse'] = None
            details['id_error_type'] = 'missing_face'
            if len(seen) == 2:
                direct = [cosines[0], cosines[1]]
                cross = [_cosine(faces[0], target.identities[1]), _cosine(faces[1], target.identities[0])]
                gains = [cross[i] - direct[i] for i in (0, 1)]
                margin = -sum(gains)
                source_sim = _cosine(target.identities[0], target.identities[1])
                gen_pair_sim = _cosine(faces[0], faces[1])
                slot_binding = [float((1 + np.tanh(-g / .2)) / 2) for g in gains]
                reward['binding'] = float(person_balance(slot_binding))
                details['id_swap'] = bool(margin < 0)
                details['identity_swap_margin'] = margin
                details['identity_cross_gains'] = gains
                details['identity_direct_cosines'] = direct
                details['identity_cross_cosines'] = cross
                details['identity_similarity_matrix'] = [[direct[0], cross[1]], [cross[0], direct[1]]]
                details['source_identity_similarity'] = source_sim
                details['generated_identity_similarity'] = gen_pair_sim
                details['person_binding'] = slot_binding
                details['worst_person_binding'] = min(slot_binding)
                if margin < 0 and min(gains) > 0:
                    error_type = 'bidirectional_swap'
                elif source_sim < .7 and max(gains) >= .20 and cross[int(np.argmax(gains))] >= .35:
                    error_type = 'identity_collapse'
                else:
                    error_type = 'none'
                details['id_error_type'] = error_type
                details['identity_collapse'] = (error_type == 'identity_collapse')
        if target.contacts:
            contacts = []
            for a, b, expected in target.contacts:
                p0, p1 = _part(assigned[0], a), _part(assigned[1], b)
                contacts.append(0. if p0 is None or p1 is None else
                                np.exp(-.5 * ((np.linalg.norm(p0 - p1) - expected) / (.06 * diagonal))**2))
            reward['contact'] = float(np.mean(contacts))
    return reward, details


class ImageRewardBank:
    def __init__(self, models_root, *, pose, spatial=None, identity=None, appearance=None):
        from src.evaluation.joint_pilot_metrics import IdentityMetric

        self.pose = pose
        self.spatial = spatial
        self.identity = identity if identity is not None else IdentityMetric(models_root)
        self.appearance = appearance

    def _poses(self, image, canvas):
        from src.evaluation.sdpose import coco17, valid_joints

        if image.size != canvas.canvas_hw[::-1]:
            raise ValueError('Reward image and target Canvas differ')
        x0, y0, x1, y1 = canvas.valid_rect
        people = self.pose.detect(image.crop(canvas.valid_rect))['people']
        output = []
        for person in people[:16]:
            xy, score = coco17(person)
            valid = valid_joints(xy, score, x1 - x0, y1 - y0)
            if valid.any():
                box = np.clip(person['box_xyxy'], 0, [x1 - x0, y1 - y0, x1 - x0, y1 - y0])
                wholebody, confidence = np.asarray(person['points']), np.asarray(person['scores'])
                whole_valid = valid_joints(wholebody, confidence, x1 - x0, y1 - y0)
                output.append(PersonPose(xy + [x0, y0], valid, box + [x0, y0, x0, y0],
                                         wholebody + [x0, y0], whole_valid))
        return tuple(output)

    def _faces(self, image, boxes, *, return_boxes=False):
        import cv2
        from src.evaluation.native_kprpe import normalized_embedding

        if not boxes:
            return ((), ()) if return_boxes else ()
        bgr = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2BGR)
        detected, landmarks = self.identity.det.detect(bgr)
        if not len(detected):
            missing = (None,) * len(boxes)
            return (missing, missing) if return_boxes else missing
        scores = np.array([[_iou(box, face[:4]) if box is not None else 0. for face in detected] for box in boxes])
        output, crops = [], []
        for i in _assign(scores, .10):
            embedding = None
            if i is not None:
                if hasattr(self.identity, 'encode'):
                    feature = self.identity.encode(bgr, landmarks[i])
                else:
                    crop = self.identity.face_align.norm_crop(bgr, landmark=landmarks[i])
                    feature = self.identity.recognition.get_feat(crop).reshape(-1).astype(np.float32)
                embedding = normalized_embedding(feature)
            output.append(embedding)
            crops.append(None if i is None else detected[i][:4])
        return (tuple(output), tuple(crops)) if return_boxes else tuple(output)

    def target(self, sample, condition, background_entry=None, *, background_failure=None):
        from src.data.canvas_contract import CanvasSpec
        from ..native_v5.conditioning import reference_images
        from ..native_v62.conditions import part_contact_permissions
        from ..qwen_runtime import dataset_image_to_pil
        from .background import native_background

        canvas = CanvasSpec.from_record(sample['target_canvas'])
        local = sample['local_condition_v4']
        slots = local.person_valid[0].nonzero().flatten().tolist()
        if slots not in ([0], [0, 1]):
            raise ValueError('Native RL requires canonical active person slots')
        target_image = dataset_image_to_pil(sample['tgt_image'])
        detections = self._poses(target_image, canvas)
        masks = [sample['human_mask' if i == 0 else 'human_mask_b'].squeeze().bool().cpu().numpy() for i in slots]
        scores = np.empty((len(slots), len(detections)))
        for i, mask in enumerate(masks):
            body_box = _mask_box(mask)
            for j, pose in enumerate(detections):
                x, y = pose.points[pose.valid].astype(int).T
                scores[i, j] = .6 * mask[y, x].mean() + .4 * (_iou(body_box, pose.box) if body_box is not None else 0.)
        match = _assign(scores, .15)
        if any(j is None or detections[j].valid.sum() < 4 for j in match):
            raise UnscorableTarget('No reliable SDPose match for each Native person slot')
        poses = tuple(detections[j] for j in match)
        use_spatial = self.spatial is not None
        gt_faces = self._faces(target_image, [_head_box(p) for p in poses], return_boxes=use_spatial)
        if use_spatial:
            gt_faces, gt_face_boxes = gt_faces
        bank = sample.get('source_bank_v5')
        source_image = dataset_image_to_pil(sample['src_image'])
        background, reason = ((None, background_failure) if background_failure else
                              native_background(sample, condition, source_image, masks, background_entry))
        appearance_features = ()
        if bank is None:
            head_masks = sample['source_head_mask']
            source_faces = self._faces(source_image, [_mask_box(head_masks[int(local.source_indices[0, i])]) for i in slots],
                                       return_boxes=use_spatial)
            source_indices = [0] * len(slots)
            if use_spatial:
                source_faces, source_face_boxes = source_faces
            if getattr(self, 'appearance', None) is not None:
                person_masks = sample['source_person_mask']
                appearance_features = tuple(
                    self.appearance.encode_source_person(source_image, person_masks[int(local.source_indices[0, i])])
                    for i in slots
                )
        else:
            images = reference_images(condition)
            source_faces, source_face_boxes, source_indices = [], [], []
            app_list = []
            for i in slots:
                source = bank.sources[int(bank.target_qwen_image_indices[0, i])]
                physical = int(bank.target_person_indices[0, i])
                index = source.qwen_image_index
                found = self._faces(images[index], [_mask_box(source.head_mask[0, physical])], return_boxes=use_spatial)
                if use_spatial:
                    found, boxes = found
                    source_face_boxes.append(boxes[0])
                source_faces.append(found[0])
                source_indices.append(index)
                if getattr(self, 'appearance', None) is not None:
                    app_list.append(self.appearance.encode_source_person(images[index], source.person_mask[0, physical]))
            appearance_features = tuple(app_list)
        faces = tuple(src if gt is not None else None for src, gt in zip(source_faces, gt_faces))
        contacts = []
        contact_status, contact_label_count = 'no_contact_evidence', 0
        if len(slots) == 2 and 'dual_depth' in sample:
            positive, _ = part_contact_permissions(sample['dual_depth'].part_contact[0])
            labeled = positive.nonzero().tolist()
            contact_label_count = len(labeled)
            contact_status = 'target_contact_parts_not_visible' if labeled else 'no_positive_contact_labels'
            for a, b in labeled:
                p0, p1 = _part(poses[0], a), _part(poses[1], b)
                if p0 is not None and p1 is not None:
                    contacts.append((a, b, float(np.linalg.norm(p0 - p1))))
            if contacts:
                contact_status = 'eligible_2d_proxy'
        target_box_iou = float(_iou(poses[0].box, poses[1].box)) if len(poses) == 2 else None
        target_hand_proximity = _hand_proximity(poses, float(np.hypot(*canvas.resized_hw))) if len(poses) == 2 else None
        spatial = None
        if use_spatial:
            from .spatial_reward import MIN_VLM_HAND_DIAGONAL, hand_rois, interaction_roi, roi_box, spatial_target

            min_hand_px = getattr(self.spatial, 'min_hand_px', MIN_VLM_HAND_DIAGONAL)
            min_face_px = getattr(self.spatial, 'min_face_px', 0.)
            target_rois, source_boxes, skipped_hands, skipped_faces = {}, {}, {}, {}
            for slot, (pose, index) in enumerate(zip(poses, source_indices, strict=True)):
                target_rois.update(hand_rois(pose.wholebody, pose.wholebody_valid, canvas.valid_rect, slot=slot,
                                             min_diagonal=min_hand_px, skipped=skipped_hands))
                source_canvas = CanvasSpec.from_record(condition['images'][index]['canvas'])
                src_box = roi_box(source_face_boxes[slot], source_canvas.valid_rect)
                tgt_box = roi_box(gt_face_boxes[slot], canvas.valid_rect)
                if src_box is not None and tgt_box is not None:
                    short_side = min(tgt_box[2] - tgt_box[0], tgt_box[3] - tgt_box[1])
                    key = f'{slot}:face'
                    if min_face_px > 0 and short_side < min_face_px:
                        skipped_faces[key] = {'reason': 'face_too_small', 'short_side_px': int(short_side),
                                              'min_face_px': float(min_face_px)}
                    else:
                        target_rois[key] = tgt_box
                        source_boxes[key] = {'source_index': index, 'box': src_box}
            if getattr(self.spatial, 'interaction_crop', False) and len(poses) == 2:
                inter_box = interaction_roi(poses, canvas.valid_rect)
                if inter_box is not None:
                    target_rois['0_1:interaction'] = inter_box
            plan = {'target_rois': target_rois, 'source_faces': source_boxes}
            if skipped_hands:
                plan['skipped_hands'] = skipped_hands
            if skipped_faces:
                plan['skipped_faces'] = skipped_faces
            spatial_mode = getattr(self.spatial, 'mode', 'face-hand')
            spatial = spatial_target(condition, self.spatial.references, slot_sources=source_indices,
                                     region_plan=plan, spatial_mode=spatial_mode)
        return RewardTarget(poses, faces, canvas.resized_hw, tuple(contacts), background, reason or 'aligned', spatial,
                            contact_status, contact_label_count, appearance_features, target_box_iou,
                            target_hand_proximity, len(detections)), canvas

    def score(self, target, canvas, image):
        image = rendered_rgb(image)
        poses = self._poses(image, canvas)
        head_boxes = [_head_box(p) for p in poses]
        if target.spatial is None:
            faces, face_boxes = self._faces(image, head_boxes), None
        else:
            faces, face_boxes = self._faces(image, head_boxes, return_boxes=True)
        cand_appearance = None
        if target.appearance and any(feat is not None for feat in target.appearance) and getattr(self, 'appearance', None) is not None:
            bounds = canvas.valid_rect if canvas is not None else (0, 0, image.width, image.height)
            cand_appearance = tuple(self.appearance.encode_candidate_person(image, pose, bounds) for pose in poses)
        dual_scale = getattr(getattr(self, 'spatial', None), 'dual_scale_hand', False)
        min_hand_px = getattr(getattr(self, 'spatial', None), 'min_hand_px', None)
        reward, details = score_candidate(target, poses, faces, face_boxes=face_boxes,
                                          appearance_features=cand_appearance,
                                          dual_scale_hand=dual_scale, min_hand_px=min_hand_px)
        details['background_status'] = target.background_status
        if target.background is not None:
            metrics = target.background.score(image)
            reward['background'] = metrics['background_reward']
            details.update(source_background_l1=metrics['background_l1'], source_background_mse=metrics['background_mse'],
                           background_mapping=target.background.mapping, background_reference='source_a',
                           background_source_index=0)
        return reward, details


def _mask_box(mask):
    y, x = np.where(np.asarray(mask).squeeze())
    if not len(x):
        return None
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])


def _head_box(pose):
    points = pose.points[:5][pose.valid[:5]]
    if not len(points):
        return None
    lo, hi = points.min(0), points.max(0)
    margin = max(4., (pose.box[3] - pose.box[1]) * .09)
    return np.concatenate([lo - margin, hi + margin])
