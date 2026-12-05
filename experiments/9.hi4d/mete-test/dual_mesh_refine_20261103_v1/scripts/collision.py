from __future__ import annotations
import numpy as np


def signed_volume(vertices, faces):
    vertices = np.asarray(vertices, np.float64); faces = np.asarray(faces, np.int64)
    triangles = vertices[faces]
    return float(np.einsum('ij,ij->i', triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6.)


def query_signed(source_points, target_vertices, target_faces, max_dist_m=2., device='cuda:0'):
    import warp as wp
    wp.init()
    source_points = np.ascontiguousarray(source_points, dtype=np.float32).reshape(-1, 3)
    target_vertices = np.ascontiguousarray(target_vertices, dtype=np.float32).reshape(-1, 3)
    target_faces = np.ascontiguousarray(target_faces, dtype=np.int32).reshape(-1, 3)
    if not np.isfinite(source_points).all() or not np.isfinite(target_vertices).all():
        raise ValueError('Collision geometry must be finite')
    if signed_volume(target_vertices, target_faces) <= 0:
        raise ValueError('Target mesh must have outward winding and positive signed volume')

    @wp.kernel
    def closest_signed(mesh_id: wp.uint64, points: wp.array(dtype=wp.vec3), max_dist: wp.float32,
                       hit: wp.array(dtype=wp.int32), sign: wp.array(dtype=wp.float32),
                       face_out: wp.array(dtype=wp.int32), u_out: wp.array(dtype=wp.float32),
                       v_out: wp.array(dtype=wp.float32)):
        tid = wp.tid()
        inside = wp.float32(0.)
        face = wp.int32(0)
        u = wp.float32(0.)
        v = wp.float32(0.)
        found = wp.mesh_query_point(mesh_id, points[tid], max_dist, inside, face, u, v)
        hit[tid] = 1 if found else 0
        sign[tid] = inside
        face_out[tid] = face
        u_out[tid] = u
        v_out[tid] = v

    with wp.ScopedDevice(device):
        vertices_wp = wp.array(target_vertices, dtype=wp.vec3)
        indices_wp = wp.array(target_faces.reshape(-1), dtype=wp.int32)
        points_wp = wp.array(source_points, dtype=wp.vec3)
        mesh = wp.Mesh(points=vertices_wp, indices=indices_wp, support_winding_number=False)
        outputs = [wp.zeros(len(source_points), dtype=dtype) for dtype in
                   (wp.int32, wp.float32, wp.int32, wp.float32, wp.float32)]
        wp.launch(closest_signed, dim=len(source_points),
                  inputs=[mesh.id, points_wp, float(max_dist_m)] + outputs)
        hit, sign, face, u, v = [value.numpy().copy() for value in outputs]
    hit = hit.astype(bool); face = np.clip(face, 0, len(target_faces) - 1)
    triangles = target_vertices[target_faces[face]]
    closest = ((1. - u[:, None] - v[:, None]) * triangles[:, 0] +
               u[:, None] * triangles[:, 1] + v[:, None] * triangles[:, 2])
    distance = np.linalg.norm(source_points - closest, axis=1)
    depth = np.where(hit & (sign < 0), distance, 0.)
    return {'hit': hit, 'sign': sign, 'face': face, 'u': u, 'v': v,
            'closest': closest, 'distance': distance, 'penetration_depth': depth}


def penetration_metrics(directional_queries):
    depth = np.concatenate([np.asarray(q['penetration_depth'], float).reshape(-1) for q in directional_queries])
    positive = depth[depth > 0]
    return {'query_vertex_count': int(len(depth)),
            'mean_positive_depth_m': float(depth.mean()),
            'penetrating_vertex_rate_2mm': float(np.mean(depth >= .002)),
            'penetrating_p95_m': float(np.percentile(positive, 95)) if len(positive) else 0.,
            'max_penetration_m': float(depth.max()) if len(depth) else 0.,
            'max_penetration_over_5mm': bool(len(depth) and depth.max() > .005)}


def semi_implicit_penetration(source_vertices, target_vertices, faces, query):
    import torch
    face = torch.as_tensor(query['face'], dtype=torch.long, device=source_vertices.device)
    u = torch.as_tensor(query['u'], dtype=source_vertices.dtype, device=source_vertices.device)
    v = torch.as_tensor(query['v'], dtype=source_vertices.dtype, device=source_vertices.device)
    hit = torch.as_tensor(query['hit'], dtype=torch.bool, device=source_vertices.device)
    inside = torch.as_tensor(query['sign'] < 0, dtype=torch.bool, device=source_vertices.device)
    face_indices = torch.as_tensor(faces, dtype=torch.long, device=source_vertices.device)
    triangles = target_vertices.detach()[face_indices[face]]
    closest = ((1. - u[:, None] - v[:, None]) * triangles[:, 0] +
               u[:, None] * triangles[:, 1] + v[:, None] * triangles[:, 2])
    distance = torch.linalg.vector_norm(source_vertices - closest, dim=1)
    active = hit & inside
    return (distance * active.to(distance.dtype)).mean()


def bidirectional_collision(vertices, faces, max_dist_m=2.):
    queries = [query_signed(vertices[0], vertices[1], faces, max_dist_m),
               query_signed(vertices[1], vertices[0], faces, max_dist_m)]
    return queries, penetration_metrics(queries)
