import importlib.util
from pathlib import Path
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_collision', ROOT / 'scripts/collision.py')
collision = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collision)


def has_warp_cuda():
    if importlib.util.find_spec('warp') is None or importlib.util.find_spec('torch') is None:
        return False
    import torch
    return torch.cuda.is_available()


def sphere(center=(0., 0., 0.), radius=1., segments=64, rings=32):
    vertices = []
    for r in range(rings + 1):
        theta = np.pi * r / rings
        for s in range(segments):
            phi = 2 * np.pi * s / segments
            vertices.append([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    faces = []
    for r in range(rings):
        for s in range(segments):
            a = r * segments + s; b = r * segments + (s + 1) % segments
            c = (r + 1) * segments + s; d = (r + 1) * segments + (s + 1) % segments
            faces.extend([(a, c, b), (b, c, d)])
    return np.asarray(vertices, np.float32) * radius + center, np.asarray(faces, np.int32)


class CollisionTests(unittest.TestCase):
    @unittest.skipUnless(has_warp_cuda(), 'requires Warp and CUDA')
    def test_sphere_signed_depth_has_analytic_scale(self):
        vertices, faces = sphere()
        points = np.array([[0, 0, 0], [.5, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32)
        query = collision.query_signed(points, vertices, faces, 2.)
        np.testing.assert_allclose(query['penetration_depth'][:2], [1., .5], atol=.02)
        self.assertLessEqual(query['penetration_depth'][2], .02)
        self.assertEqual(query['penetration_depth'][3], 0.)

    @unittest.skipUnless(has_warp_cuda(), 'requires Warp and CUDA')
    def test_separated_tangent_shallow_and_deep_overlap_are_ordered(self):
        values = []
        for centre in (3., 2., 1.5, .5):
            source, faces = sphere(center=(centre, 0, 0)); target, _ = sphere()
            query = collision.query_signed(source, target, faces, 2.)
            values.append(collision.penetration_metrics([query])['mean_positive_depth_m'])
        self.assertEqual(values[0], 0.)
        self.assertLessEqual(values[1], 1e-6)
        self.assertGreater(values[2], values[1]); self.assertGreater(values[3], values[2])

    @unittest.skipUnless(has_warp_cuda(), 'requires Warp and CUDA')
    def test_reversed_winding_fails_orientation_probe(self):
        vertices, faces = sphere()
        self.assertGreater(collision.signed_volume(vertices, faces), 0.)
        self.assertLess(collision.signed_volume(vertices, faces[:, ::-1]), 0.)
        with self.assertRaises(ValueError):
            collision.query_signed(np.zeros((1, 3), np.float32), vertices, faces[:, ::-1], 2.)

    def test_both_directions_and_all_vertices_are_in_denominator(self):
        query = {'hit': np.array([1, 1, 1, 0]), 'sign': np.array([-1., -1., 1., 0.]),
                 'penetration_depth': np.array([.002, .01, 0., 0.])}
        metrics = collision.penetration_metrics([query, query])
        self.assertEqual(metrics['query_vertex_count'], 8)
        self.assertAlmostEqual(metrics['mean_positive_depth_m'], .003)
        self.assertAlmostEqual(metrics['penetrating_vertex_rate_2mm'], .5)
        self.assertAlmostEqual(metrics['penetrating_p95_m'], .01)

    def test_semi_implicit_loss_moves_query_point_but_not_target(self):
        import torch
        source = torch.tensor([[0., 0., 0.]], requires_grad=True)
        target = torch.tensor([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]], requires_grad=True)
        query = {'hit': np.array([True]), 'sign': np.array([-1.]), 'face': np.array([0]),
                 'u': np.array([0.]), 'v': np.array([0.])}
        loss = collision.semi_implicit_penetration(source, target, np.array([[0, 1, 2]]), query)
        self.assertAlmostEqual(float(loss.detach()), 1.)
        loss.backward()
        self.assertIsNotNone(source.grad)
        self.assertGreater(float(source.grad.norm()), 0.)
        self.assertIsNone(target.grad)

    def test_artificially_deeper_query_has_larger_torch_loss(self):
        import torch
        target = torch.tensor([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
        query = {'hit': np.array([True]), 'sign': np.array([-1.]), 'face': np.array([0]),
                 'u': np.array([0.]), 'v': np.array([0.])}
        shallow = collision.semi_implicit_penetration(torch.tensor([[0., 0., .8]]), target, np.array([[0, 1, 2]]), query)
        deep = collision.semi_implicit_penetration(torch.tensor([[0., 0., 0.]]), target, np.array([[0, 1, 2]]), query)
        self.assertGreater(float(deep), float(shallow))


if __name__ == '__main__':
    unittest.main()
