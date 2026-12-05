"""Conservative visibility evidence, independent of torch and frame identity."""
import numpy as np

DW_LHAND = slice(92,113)
DW_RHAND = slice(113,134)


def classify_both_hands(dw, kp_sap, sc_sap, init_j2d_np, init_j3d_np, W, H):
    conf = np.asarray(dw.get('confidence',[]), dtype=float)
    cand = np.asarray(dw.get('candidate',[]), dtype=float)
    scale = float(max(W,H))
    result = []
    for side,block,wr,el,sh,sw,se,ss,iw in (
        ('left',DW_LHAND,7,6,5,62,7,5,20),
        ('right',DW_RHAND,4,3,2,41,8,6,21)):
        hc = conf[block] if len(conf)>=134 else np.zeros(21)
        hxy = cand[block,:2] if len(cand)>=134 else np.zeros((21,2))
        valid = hc>.3
        wrist_score = float(conf[wr]) if len(conf)>wr else 0.
        wrist_xy = cand[wr,:2] if len(cand)>wr else np.array([-100.,-100.])
        in_frame = lambda pt: bool(.02*W<pt[0]<.98*W and .02*H<pt[1]<.98*H)
        sap_ids = np.arange(42,62) if side=='left' else np.arange(21,41)
        sap_center = kp_sap[sap_ids].mean(0)
        dw_center = hxy[valid].mean(0) if valid.any() else wrist_xy
        center_dist = float(np.linalg.norm(sap_center-dw_center)/scale)
        wrist_dist = float(np.linalg.norm(kp_sap[sw,:2]-wrist_xy)/scale)
        sap_hand_mean=float(np.asarray(sc_sap)[sap_ids].mean())
        shoulder=init_j2d_np[16 if side=='left' else 17]
        hip=init_j2d_np[1 if side=='left' else 2]
        torso=max(abs(float(hip[1]-shoulder[1])),.1*H)
        raised=init_j2d_np[iw,1]<shoulder[1]+.4*torso
        forward=init_j3d_np[iw,2]<init_j3d_np[16 if side=='left' else 17,2]-.12
        info = dict(state='unknown',mean_conf=float(hc.mean()),n_conf_gt_0_3=int(valid.sum()),
                    wrist_conf=wrist_score,sap_wrist_conf=float(sc_sap[sw]),
                    sap_dw_wrist_dist_norm=wrist_dist,sap_dw_hand_dist_norm=center_dist,
                    sap_hand_mean=sap_hand_mean,reason='insufficient_or_conflicting_observations')
        # Close hands may be touching; proximity alone supplies no side ownership.
        if valid.sum()>=8 and hc.mean()>=.4 and wrist_score>=.3 and in_frame(wrist_xy) and center_dist<.10:
            state='visible'; info['reason']='dense_dw_hand_agrees_with_sapiens'
        elif wrist_score>=.3 and in_frame(wrist_xy) and sc_sap[sw]>=.6 and wrist_dist<.04:
            state='wrist_only'; info['reason']='two_observers_localize_wrist_fingers_uncertain'
        elif wrist_score>=.7 and in_frame(wrist_xy):
            state='wrist_only'; info['reason']='strong_dw_wrist_sapiens_disagreement'
        elif wrist_score>=.45 and not in_frame(wrist_xy):
            state='cropped'; info['reason']='reliable_wrist_outside_image'
        elif sc_sap[sw]>=.65 and sap_hand_mean>=.6 and raised and forward and in_frame(kp_sap[sw]):
            state='wrist_only'; info['reason']='strong_sapiens_forward_hand_dw_fingers_missing'
        elif hc.mean()<.25 and valid.sum()<=3 and sap_hand_mean<.4 and wrist_score<.3 and len(conf)>el and conf[el]>.5 and sc_sap[se]>.6 and not raised:
            state='occluded_candidate'; info['reason']='both_hand_detectors_weak_lower_arm_elbow_supported'
        else:
            state='unknown'
        info['state']=state
        result.extend([state,info])
    return tuple(result)


def arm_parameter_mask(side):
    """Only shoulder/elbow/wrist; clavicle and spine stay fixed in hidden phase."""
    mask=np.zeros(63,dtype=np.float32)
    joints=(15,17,19) if side=='left' else (16,18,20)
    for j in joints:
        mask[3*j:3*j+3]=1
    return mask


def candidate_is_safe(initial_body_error, candidate_body_error, torso_drift_px, finite=True):
    """Gate on the same independent DWPose body set for every candidate."""
    return bool(finite and np.isfinite(candidate_body_error) and np.isfinite(torso_drift_px)
                and candidate_body_error<=initial_body_error+2.0 and torso_drift_px<=1.0)
