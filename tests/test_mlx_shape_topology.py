"""Topology contract for post-merge MLX Shape mesh export."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hy3dshape"))

from hy3dshape.mlx_shape_vae import _drop_postmerge_repeated_index_faces  # noqa: E402


class MLXShapeTopologyTests(unittest.TestCase):
    def test_removes_only_faces_with_repeated_indices_after_default_merge(self):
        vertices = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],  # merged with vertex 0 by default Trimesh processing
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.5, 1e-7, 1.0],  # a valid, intentionally very thin triangle
        ])
        faces = np.array([
            [0, 1, 2],
            [0, 3, 1],  # becomes a repeated-index face after the merge
            [4, 5, 6],
        ])
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        vertices_before = np.asarray(mesh.vertices).copy()
        faces_before = np.asarray(mesh.faces).copy()
        expected = faces_before[
            (faces_before[:, 0] != faces_before[:, 1])
            & (faces_before[:, 1] != faces_before[:, 2])
            & (faces_before[:, 0] != faces_before[:, 2])
        ]
        self.assertEqual(faces_before.shape[0] - expected.shape[0], 1)

        returned = _drop_postmerge_repeated_index_faces(mesh)

        self.assertIs(returned, mesh)
        np.testing.assert_array_equal(mesh.vertices, vertices_before)
        np.testing.assert_array_equal(mesh.faces, expected)
        self.assertEqual(mesh.faces.shape[0], 2)
        self.assertLess(float(mesh.area_faces[-1]), 1e-6)
        self.assertGreater(float(mesh.area_faces[-1]), 0.0)

    def test_no_repeated_indices_leaves_mesh_bytes_and_face_order_unchanged(self):
        mesh = trimesh.Trimesh(
            vertices=np.array([
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]),
            faces=np.array([[2, 1, 0], [0, 1, 3]]),
        )
        vertices_before = np.asarray(mesh.vertices).copy()
        faces_before = np.asarray(mesh.faces).copy()

        _drop_postmerge_repeated_index_faces(mesh)

        np.testing.assert_array_equal(mesh.vertices, vertices_before)
        np.testing.assert_array_equal(mesh.faces, faces_before)


if __name__ == "__main__":
    unittest.main()
