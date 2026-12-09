"""Portable GLB contracts for the standalone MLX export path."""

import base64
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh


def _glb_json(path: Path) -> dict:
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data)
    assert magic == b"glTF"
    assert version == 2
    assert length == len(data)
    json_length, chunk_type = struct.unpack_from("<I4s", data, 12)
    assert chunk_type == b"JSON"
    return json.loads(data[20:20 + json_length].decode("utf-8"))


class PortableMlxGlbTests(unittest.TestCase):
    _PNG = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        paint_path = str(root / "hy3dpaint")
        if paint_path not in sys.path:
            sys.path.insert(0, paint_path)

    @staticmethod
    def _scene_with_source_metadata(source_path: Path) -> trimesh.Scene:
        vertices = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
        faces = np.array([[0, 1, 2]])
        first = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            process=False,
            metadata={
                "file_path": str(source_path),
                "file_name": source_path.name,
                "geometry_tag": "first",
            },
        )
        second = trimesh.Trimesh(
            vertices=vertices + [0.0, 0.0, 1.0],
            faces=faces,
            process=False,
            metadata={
                "file_path": str(source_path),
                "file_name": source_path.name,
                "geometry_tag": "second",
            },
        )
        return trimesh.Scene(
            geometry={"first": first, "second": second},
            metadata={
                "file_path": str(source_path),
                "file_name": source_path.name,
                "scene_tag": "keep-me",
            },
        )

    @classmethod
    def _write_textured_obj(cls, directory: Path) -> Path:
        obj = directory / "textured.obj"
        (directory / "textured.png").write_bytes(cls._PNG)
        (directory / "textured_metallic.jpg").write_bytes(cls._PNG)
        (directory / "textured_roughness.jpg").write_bytes(cls._PNG)
        (directory / "textured.mtl").write_text(
            "newmtl Material\nmap_Kd textured.png\n"
        )
        obj.write_text(
            "mtllib textured.mtl\n"
            "o textured\n"
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "v 0.0 1.0 0.0\n"
            "vt 0.0 0.0\n"
            "vt 1.0 0.0\n"
            "vt 0.0 1.0\n"
            "usemtl Material\n"
            "f 1/1 2/2 3/3\n"
        )
        return obj

    def test_portable_export_removes_only_source_path_for_scene_and_geometry(self):
        from DifferentiableRenderer.mesh_utils import convert_obj_to_glb

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "nested" / "textured.obj"
            source.parent.mkdir()
            out = Path(directory) / "portable.glb"
            with mock.patch("trimesh.load", return_value=self._scene_with_source_metadata(source)):
                self.assertTrue(convert_obj_to_glb(str(source), str(out), portable=True))

            exported = _glb_json(out)
            self.assertEqual(exported["scenes"][0]["extras"], {
                "file_name": "textured.obj",
                "scene_tag": "keep-me",
            })
            mesh_extras = [mesh["extras"] for mesh in exported["meshes"]]
            self.assertEqual(mesh_extras, [
                {"file_name": "textured.obj", "geometry_tag": "first"},
                {"file_name": "textured.obj", "geometry_tag": "second"},
            ])

    def test_default_export_keeps_legacy_source_metadata(self):
        from DifferentiableRenderer.mesh_utils import convert_obj_to_glb

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "textured.obj"
            out = Path(directory) / "legacy.glb"
            with mock.patch("trimesh.load", return_value=self._scene_with_source_metadata(source)):
                self.assertTrue(convert_obj_to_glb(str(source), str(out)))

            exported = _glb_json(out)
            self.assertEqual(exported["scenes"][0]["extras"]["file_path"], str(source))
            self.assertEqual(exported["meshes"][0]["extras"]["file_path"], str(source))

    def test_portable_export_removes_source_path_for_single_mesh(self):
        from DifferentiableRenderer.mesh_utils import convert_obj_to_glb

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "textured.obj"
            out = Path(directory) / "portable.glb"
            mesh = self._scene_with_source_metadata(source).geometry["first"]
            with mock.patch("trimesh.load", return_value=mesh):
                self.assertTrue(convert_obj_to_glb(str(source), str(out), portable=True))

            exported = _glb_json(out)
            self.assertEqual(exported["meshes"][0]["extras"], {
                "file_name": "textured.obj",
                "geometry_tag": "first",
            })

    def test_portable_export_is_byte_identical_across_source_directories(self):
        from DifferentiableRenderer.mesh_utils import convert_obj_to_glb

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = []
            for name in ("one", "two"):
                source_dir = root / name
                source_dir.mkdir()
                source = self._write_textured_obj(source_dir)
                out = source.with_suffix(".glb")
                self.assertTrue(convert_obj_to_glb(str(source), str(out), portable=True))
                exported = _glb_json(out)
                self.assertNotIn(str(source.parent), json.dumps(exported))
                outputs.append(out.read_bytes())

            self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
