#!/usr/bin/env python3
"""Score fixed Contact Hand comparisons with pose, image, background and seam metrics."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def seam_metrics(baseline, adapted, mask, *, width=16):
    import numpy as np
    from scipy.ndimage import binary_dilation

    mask = mask.astype(bool)
    ring = binary_dilation(mask, iterations=width) & ~mask
    difference = np.abs(baseline.astype(np.float32) - adapted.astype(np.float32)).mean(2)
    return {
        "seam_pixels": int(ring.sum()), "edit_pixels": int(mask.sum()),
        "seam_mae_0_255": float(difference[ring].mean()) if ring.any() else None,
        "edit_mae_0_255": float(difference[mask].mean()) if mask.any() else None,
        "outside_mae_0_255": float(difference[~binary_dilation(mask, iterations=width)].mean())
        if (~binary_dilation(mask, iterations=width)).any() else None,
    }


def _arm_summary(rows):
    hands = [hand for row in rows for hand in row["hands"].values()]
    output = {
        "cases": len(rows), "person_detected": sum(row["person_detected"] for row in rows),
        "eligible_hands": len(hands), "hand_detected": _mean(hand["hand_detected"] for hand in hands),
        "hand_pck_005": _mean(hand["hand_pck_005"] for hand in hands),
        "hand_pck_010": _mean(hand["hand_pck_010"] for hand in hands),
        "wrist_relative": _mean(hand["wrist_relative"] for hand in hands),
    }
    for name in ("target_mae_0_255", "source_background_mae_0_255", "target_background_mae_0_255",
                 "ssim_target", "lpips_target", "target_background_lpips", "elapsed_seconds", "peak_allocated_gib"):
        output[name] = _mean(row.get(name) for row in rows)
    return output


def summarize_validation(results):
    summary = {}
    for arm in sorted({row["arm"] for row in results}):
        rows = [row for row in results if row["arm"] == arm]
        groups = {}
        for category in sorted({str(row.get("category")) for row in rows}):
            selected = [row for row in rows if str(row.get("category")) == category]
            groups[category] = _arm_summary(selected)
        summary[arm] = {**_arm_summary(rows), "groups": groups,
                        "subjects": len({row.get("subject") for row in rows}),
                        "sequences": len({row.get("sequence") for row in rows})}
    return summary


def _tensor(image, device):
    import numpy as np
    import torch

    array = np.asarray(image.convert("RGB").resize((512, 512), resample=3))
    value = torch.from_numpy(array.copy()).permute(2, 0, 1).float().to(device) / 127.5 - 1
    return value[None]


def _lpips(model, reference, output, device):
    import torch

    with torch.no_grad():
        return float(model(_tensor(reference, device), _tensor(output, device)).item())


def _image_metrics(reference, output, background, model, device):
    import numpy as np
    from PIL import Image
    from skimage.metrics import structural_similarity

    a = np.asarray(reference.convert("RGB"), dtype=np.float32)
    b = np.asarray(output.convert("RGB"), dtype=np.float32)
    difference = np.abs(a - b)
    return {
        "target_mae_0_255": float(difference.mean()),
        "target_background_mae_0_255": float(difference[background].mean()) if background.any() else None,
        "ssim_target": float(structural_similarity(a, b, channel_axis=2, data_range=255)),
        "lpips_target": _lpips(model, reference, output, device),
        "target_background_lpips": _lpips(model, Image.fromarray((a * background[..., None]).astype("uint8")),
                                   Image.fromarray((b * background[..., None]).astype("uint8")), device)
        if background.any() else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    import lpips
    import numpy as np
    import torch
    from PIL import Image

    from scripts.eval.diagnose_contact_hand_adapter import _hand_score, _reference_joints
    from src.evaluation import sdpose

    eval_root = args.eval.resolve(strict=True)
    receipts = sorted(eval_root.glob("*/verification.json"))
    if not receipts:
        raise ValueError("No evaluation verification receipts found")
    device = torch.device(args.device)
    runtime = sdpose.load_scoring_runtime(device=device)
    model = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)
    weight = Path(lpips.__file__).parent / "weights/v0.1/vgg.pth"
    trunk = Path(torch.hub.get_dir()) / "checkpoints/vgg16-397923af.pth"
    results, seams = [], []
    for index, path in enumerate(receipts, start=1):
        receipt = json.loads(path.read_text())
        case = path.parent
        target = Image.open(case / "target.png").convert("RGB")
        baseline = Image.open(case / "baseline.png").convert("RGB")
        adapted = Image.open(case / "lora.png").convert("RGB")
        background = np.asarray(Image.open(case / "background.png").convert("L")) >= 128
        target_joints, visible = _reference_joints(receipt["target_joints"]["target"])
        interhand = receipt.get("interhand", {})
        quality = interhand.get("quality") or {}
        for arm, image in (("baseline", baseline), ("lora", adapted)):
            people = sdpose.score_people(np.asarray(image)[..., ::-1].copy(), runtime)
            person = people[0] if people else None
            pred = None if person is None else person["points"]
            validity = None if person is None else sdpose.valid_joints(pred, person["scores"], 512, 512)
            row = {
                "case": receipt["id"], "seed": receipt["seed"], "arm": arm,
                "subject": receipt["group"], "sequence": interhand.get("sequence"),
                "category": quality.get("category"), "motion_bin": quality.get("motion_bin"),
                "person_detected": bool(people), "hands": _hand_score(target_joints, visible, pred, validity),
                "elapsed_seconds": receipt["elapsed_seconds"],
                "peak_allocated_gib": (receipt.get("peak_vram") or {}).get("allocated_gib"),
                "image": str(case / f"{arm}.png"),
            }
            row.update(_image_metrics(target, image, background, model, device))
            row["source_background_mae_0_255"] = receipt["metrics"][arm]["background_mae_0_255"]
            results.append(row)
        if (case / "edit_mask.png").is_file():
            mask = np.asarray(Image.open(case / "edit_mask.png").convert("L")) >= 128
            seams.append({"case": receipt["id"], "seed": receipt["seed"],
                          **seam_metrics(np.asarray(baseline), np.asarray(adapted), mask)})
        if index % 10 == 0:
            print(f"scored {index}/{len(receipts)}", flush=True)
    output = {
        "pose_backend": "sdpose", "evaluator": sdpose.scoring_identity(),
        "lpips": {"backend": "lpips", "network": "vgg", "weights": str(weight),
                  "weights_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
                  "trunk": str(trunk), "trunk_sha256": hashlib.sha256(trunk.read_bytes()).hexdigest()},
        "not_tested": {"3d_wrist_relative_mpjpe": "no independent monocular 3D evaluator",
                       "contact_precision_recall": "no independently labeled contact subset",
                       "finger_count_anastomosis_blind_review": "no anonymous human labels"},
        "variants": summarize_validation(results), "seam": seams, "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"variants": output["variants"], "seam_cases": len(seams)}, indent=2))


if __name__ == "__main__":
    main()
