"""Render sampled Body21 axis-angle vectors on a common neutral SMPL-X mesh."""

from io import BytesIO
from pathlib import Path

import numpy as np


SAMPLE_COLUMNS = 4
BODY_POSE_SIZE = 63
CAMERA_YAW_DEG = 18
CAMERA_ELEVATION_DEG = 7


def _select_pose_samples(poses_by_method):
    if not poses_by_method:
        raise ValueError("at least one method is required for the mesh grid")

    selected = {}
    for method, values in poses_by_method.items():
        poses = np.asarray(values)
        if poses.ndim != 2 or poses.shape[1] != BODY_POSE_SIZE or len(poses) == 0:
            raise ValueError(f"{method}: expected pose shape (N, {BODY_POSE_SIZE}) with N > 0")
        if poses.dtype.kind not in "fiu" or not np.all(np.isfinite(poses)):
            raise ValueError(f"{method}: poses must be finite real numbers")
        limit = float(np.finfo(np.float32).max)
        if np.min(poses) < -limit or np.max(poses) > limit:
            raise ValueError(f"{method}: poses must be finite in float32")
        selected[method] = poses[:SAMPLE_COLUMNS].astype(np.float32)
    return selected


def _mesh_faces_for_plot(projected_vertices, faces):
    triangles = projected_vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    light = np.array([-0.32, 0.52, 0.79])
    light /= np.linalg.norm(light)
    shade = 0.44 + 0.56 * np.clip(normals @ light, 0.0, 1.0)
    colors = shade[:, None] * np.array([0.56, 0.70, 0.79])
    face_order = np.argsort(triangles[:, :, 2].mean(axis=1), kind="stable")
    return triangles[face_order, :, :2], colors[face_order]


def _decode_poses(poses, model_path, device):
    import smplx
    import torch

    count = len(poses)
    model = smplx.SMPLX(
        str(model_path),
        gender="neutral",
        batch_size=count,
        num_betas=10,
        num_expression_coeffs=10,
        use_pca=False,
        flat_hand_mean=True,
    ).to(device).eval()

    def zeros(size):
        return torch.zeros(count, size, dtype=torch.float32, device=device)

    with torch.inference_mode():
        output = model(
            body_pose=torch.as_tensor(poses, device=device),
            betas=zeros(model.num_betas),
            global_orient=zeros(3),
            transl=zeros(3),
            left_hand_pose=zeros(45),
            right_hand_pose=zeros(45),
            expression=zeros(model.num_expression_coeffs),
            jaw_pose=zeros(3),
            leye_pose=zeros(3),
            reye_pose=zeros(3),
            return_verts=True,
            pose2rot=True,
        )
        vertices = output.vertices.cpu().numpy()
    if vertices.ndim != 3 or vertices.shape[0] != count or vertices.shape[1] == 0 or vertices.shape[2] != 3:
        raise ValueError(f"SMPL-X produced an invalid vertex shape {vertices.shape}")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("SMPL-X produced non-finite mesh vertices")

    faces = np.asarray(model.faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0 or faces.dtype.kind not in "iu":
        raise ValueError(f"SMPL-X produced invalid triangle connectivity {faces.shape}")
    if faces.min() < 0 or faces.max() >= vertices.shape[1]:
        raise ValueError("SMPL-X triangle indices fall outside the vertex array")
    return vertices, faces


def _write_grid(vertices, faces, samples_per_method, output_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    yaw, elevation = np.deg2rad([CAMERA_YAW_DEG, CAMERA_ELEVATION_DEG])
    sin_yaw, cos_yaw = np.sin(yaw), np.cos(yaw)
    sin_elevation, cos_elevation = np.sin(elevation), np.cos(elevation)
    camera_basis = np.array([
        [cos_yaw, -sin_yaw * sin_elevation, sin_yaw * cos_elevation],
        [0, cos_elevation, sin_elevation],
        [-sin_yaw, -cos_yaw * sin_elevation, cos_yaw * cos_elevation],
    ])
    projected = vertices @ camera_basis
    lower = projected[:, :, :2].min(axis=(0, 1))
    upper = projected[:, :, :2].max(axis=(0, 1))
    margin = 0.045 * max(upper - lower)
    x_limits, y_limits = np.column_stack([lower - margin, upper + margin]).tolist()

    rows = len(samples_per_method)
    figure = Figure(figsize=(9.2, 2.3 * rows + 0.9), dpi=180, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(rows, SAMPLE_COLUMNS, squeeze=False)
    figure.subplots_adjust(left=0.20, right=0.98, bottom=0.05, top=1 - 0.85 / figure.get_figheight(),
                           hspace=0.10, wspace=0.08)
    figure.text(0.04, 1 - 0.21 / figure.get_figheight(), "SMPL-X body-pose samples",
                fontsize=15, fontweight="bold", color="#1c2733", va="top")

    pose_index = 0
    for row, (method, sample_count) in enumerate(samples_per_method.items()):
        for column, axis in enumerate(axes[row]):
            axis.set_axis_off()
            axis.set(xlim=x_limits, ylim=y_limits, aspect="equal")
            if row == 0:
                axis.set_title(f"Sample {column + 1}", fontsize=9, color="#526170")
            if column >= sample_count:
                continue
            geometry, colors = _mesh_faces_for_plot(projected[pose_index], faces)
            axis.add_collection(PolyCollection(geometry, facecolors=colors, edgecolors="none",
                                               antialiased=False))
            pose_index += 1
        position = axes[row, 0].get_position()
        figure.text(0.04, (position.y0 + position.y1) / 2, method,
                    fontsize=9, color="#1c2733", va="center")

    image = BytesIO()
    canvas.print_png(image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as destination:
        destination.write(image.getbuffer())
    return {"projection": "orthographic", "yaw_deg": CAMERA_YAW_DEG,
            "elevation_deg": CAMERA_ELEVATION_DEG, "x_limits": x_limits, "y_limits": y_limits}


def render_mesh_grid(
    poses_by_method: dict[str, np.ndarray], model_path: Path, output_path: Path, device: str,
) -> dict:
    """Write one PNG using the first four samples from each method in mapping order."""
    selected = _select_pose_samples(poses_by_method)
    model_path, output_path = Path(model_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    if output_path.suffix.lower() != ".png":
        raise ValueError("the mesh grid output must be a .png file")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if model_path.resolve().name.upper() != "SMPLX_NEUTRAL.NPZ":
        raise ValueError("the renderer requires the neutral SMPL-X NPZ model")

    samples_per_method = {method: len(poses) for method, poses in selected.items()}
    poses = np.concatenate(list(selected.values()), axis=0)
    vertices, faces = _decode_poses(poses, model_path, device)
    camera = _write_grid(vertices, faces, samples_per_method, output_path)
    return {
        "poses_rendered": len(vertices),
        "vertices_per_pose": vertices.shape[1],
        "decoded_vertex_count": len(vertices) * vertices.shape[1],
        "faces_per_pose": len(faces),
        "samples_per_method": samples_per_method,
        "model_path": str(model_path.resolve()),
        "flat_hand_mean": True,
        "camera": camera,
    }
