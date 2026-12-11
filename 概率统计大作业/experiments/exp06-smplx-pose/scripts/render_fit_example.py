"""Reproject an archived SMPLest-X fit and show its body-pose-only decode."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from pose_mesh import _decode_poses, _mesh_faces_for_plot


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def project(vertices, focal, principal):
    if not np.isfinite(vertices).all() or (vertices[:, 2] <= 0).any():
        raise ValueError("All archived camera vertices must have positive finite depth")
    return vertices[:, :2] / (vertices[:, 2:] + 1e-4) * focal + principal


def overlay(rgb, vertices, pixels, faces):
    import cv2

    triangles = vertices[faces]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    magnitude = np.linalg.norm(normal, axis=1)
    toward_camera = np.divide(-normal[:, 2], magnitude, out=np.zeros_like(magnitude), where=magnitude > 0)
    colors = (np.array([22.0, 146.0, 181.0]) * (0.74 + 0.26 * np.clip(toward_camera, 0, 1)[:, None])).astype(int)
    image_triangles = np.rint(pixels[faces] * 16).astype(np.int32)
    mesh = np.zeros_like(rgb)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for index in np.argsort(-triangles[:, :, 2].mean(axis=1), kind="stable"):
        cv2.fillConvexPoly(mesh, image_triangles[index], colors[index].tolist(), shift=4)
        cv2.fillConvexPoly(mask, image_triangles[index], 255, shift=4)
    if not mask.any():
        raise ValueError("No fitted mesh pixels landed on the frame")
    result = rgb.copy()
    selected = mask != 0
    result[selected] = np.rint(0.44 * rgb[selected] + 0.56 * mesh[selected]).astype(np.uint8)
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, outlines, -1, (43, 227, 245), thickness=1, lineType=cv2.LINE_AA)
    return result, int(selected.sum())


def render_triptych(rgb, projected_image, neutral, faces, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.6, 5.7), dpi=190, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    figure.subplots_adjust(left=0.015, right=0.985, top=0.92, bottom=0.015, wspace=0.025)
    for axis, title in zip(axes, ("A  Original frame", "B  Fitted mesh on the frame", "C  Body pose on a neutral mesh")):
        axis.set_axis_off()
        axis.set_title(title, fontsize=11.5, fontweight="semibold", color="#20334a", pad=9)
    axes[0].imshow(rgb)
    axes[1].imshow(projected_image)
    polygons, colors = _mesh_faces_for_plot(neutral, faces)
    axes[2].add_collection(PolyCollection(polygons, facecolors=colors, edgecolors="none", antialiased=False))
    lower, upper = neutral[:, :2].min(0), neutral[:, :2].max(0)
    center = (lower + upper) / 2
    height = (upper[1] - lower[1]) * 1.12
    width = max((upper[0] - lower[0]) * 1.12, height * rgb.shape[1] / rgb.shape[0])
    axes[2].set(aspect="equal", xlim=(center[0] - width / 2, center[0] + width / 2),
                ylim=(center[1] - height / 2, center[1] + height / 2))
    with path.open("xb") as handle:
        canvas.print_png(handle)


def make_figure(run, pair, model_path, pose_archive, output):
    import torch

    raw = pair / "B_target.png"
    staged = run / "inputs/B_rgb.png"
    fitted = run / "geometry/B_smplx.pt"
    camera_file = run / "geometry/B_camera.json"
    metadata = read_json(pair / "meta.json")
    camera = read_json(camera_file)
    stage = read_json(run / "geometry/request.json")
    input_sha = sha256(raw)
    if input_sha != metadata["b_target_sha256"]:
        raise ValueError("The raw image bytes differ from the archival pair metadata")
    with Image.open(raw) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(staged) as image:
        if not np.array_equal(rgb, np.array(image.convert("RGB"))):
            raise ValueError("The archived original and staged PNG do not have the same RGB pixels")
    if [rgb.shape[1], rgb.shape[0]] != camera["B_size"]:
        raise ValueError("Camera and RGB dimensions disagree")
    params = torch.load(fitted, map_location="cpu", weights_only=True)
    vertices = params["mesh_cam"][0].numpy().astype(np.float64)
    body_pose = params["body_pose"][0].numpy().astype(np.float64)
    focal = params["focal_length_xy"][0].numpy()
    principal = params["princpt"][0].numpy()
    if not (np.array_equal(focal, camera["focal_xy"]) and np.array_equal(principal, camera["principal_xy"])):
        raise ValueError("Camera file and fitted parameter camera disagree")
    canonical = Rotation.from_rotvec(body_pose.reshape(-1, 3)).as_rotvec().reshape(1, 63)
    neutral, faces = _decode_poses(canonical.astype(np.float32), model_path, "cpu")
    if vertices.shape != neutral[0].shape:
        raise ValueError("Archived and neutral body meshes have different vertex counts")
    pixels = project(vertices, focal, principal)
    image_overlay, coverage = overlay(rgb, vertices, pixels, faces)

    with np.load(pose_archive, allow_pickle=False) as frozen:
        delta = frozen["test"] - canonical
        distances = np.sqrt(np.mean(delta**2, axis=1))
        nearest = int(distances.argmin())
        group = str(frozen["test_groups"][nearest])
    output.mkdir(parents=True, exist_ok=False)
    figure_path = output / "fit-example.png"
    render_triptych(rgb, image_overlay, neutral[0], faces, figure_path)
    result = {
        "purpose": "Archived same-dataset workflow fit for illustration, not a replacement for the EXP-06 frozen pose bank.",
        "example": {
            "sequence": metadata["sequence_id"], "frame": metadata["target_stem"],
            "source_video_group": metadata["source_video_group"], "archived_workflow": str(run),
            "pair_metadata_dir": str(pair),
            "smplest_checkpoint_name": stage["identity"]["settings"]["smplest_checkpoint"],
            "original_size_wh": camera["B_size"], "original_and_staged_rgb_pixel_identical": True,
            "original_frame_sha256": input_sha, "staged_png_sha256": sha256(staged),
            "fitted_params_sha256": sha256(fitted), "archived_camera_sha256": sha256(camera_file),
        },
        "camera": {"focal_xy_px": focal.tolist(), "principal_xy_px": principal.tolist(),
                   "projection_denominator_epsilon": 1e-4, "projected_mesh_pixels": coverage,
                   "vertices": len(vertices), "faces": len(faces)},
        "body_pose": {"size": 63, "representation": "SMPL-X principal axis-angle, radians",
                      "first_rotvec": canonical[0, :3].tolist()},
        "frozen_archive_check": {
            "archive_sha256": sha256(pose_archive), "nearest_test_row_zero_based": nearest,
            "nearest_source_video_group": group, "rmse_rad_per_coordinate": float(distances[nearest]),
            "max_abs_coordinate_error_rad": float(np.abs(delta[nearest]).max()),
        },
        "neutral_body_model_sha256": sha256(model_path),
        "neutral_view": "orthographic, looking from positive Z",
        "figure_sha256": sha256(figure_path),
    }
    with (output / "fit_example_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "pair", "smplx-model", "pose-archive", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(make_figure(args.run, args.pair, args.smplx_model, args.pose_archive, args.output), indent=2))


if __name__ == "__main__":
    main()
