"""CPU-only bundle declaration checks with synthetic source shapes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from convert import (COMPONENTS, DEFAULT_COMPONENTS, PAINT_INNER, SHAPE_CONDITIONER, SHAPE_VAE,
                     describe, validate_inner_source)
from verify import validate_manifest, verify_component, verify_file, verify_modules


def component(name):
    source, family, bits = COMPONENTS[name]
    item = {
        "id": name, "tensor_layout": "safetensors", "source": {"relative_path": source},
        "precision": "float32" if name.endswith("fp32") else "float16",
        "quantization": {"scheme": "affine", "bits": bits, "group_size": 64,
                         "packed_weight": "uint32", "module_paths": ["blocks.0.q"]} if bits else None,
    }
    if family == "dino":
        item["config"] = {"file": "dino-giant.config.json"}
        if bits:
            item["quantization"]["module_paths"] = ["encoder.layer.0.k"]
    if family == "inner":
        item["source"]["file"] = Path(source).name
        item["payload"] = {"file": f"{name}.safetensors"}
        item["tensor_count"] = 2014
        item["quantization"]["module_paths"] = [
            f"down_block_0.attentions.{i}.proj_in" for i in range(479)
        ] + ["mid_attn.proj_out"]
    return item


def manifest(*items):
    return {
        "schema": "hunyuan3d.mobile.model-bundle", "version": 2,
        "compatibility": {"required_formats": ["safetensors"], "optional_quantization": "mlx-affine-v1"},
        "producer": {"tool": "mlx-python", "version": "0.32.999"},
        "components": list(items),
    }


class BundleContractTests(unittest.TestCase):
    def test_shape_alpha_and_producer_patch(self):
        alpha = manifest(component(SHAPE_CONDITIONER), component("shape-dit-q8-blocks-only"), component(SHAPE_VAE))
        validate_manifest(alpha)
        alpha["producer"]["version"] = "0.32.4"
        validate_manifest(alpha)

    def test_component_identity_and_precision(self):
        item = component("paint-reference-lean-fp32")
        validate_manifest(manifest(item))
        with self.assertRaises(ValueError):
            validate_manifest(manifest(item, item))
        for changes in ({"id": "unknown"}, {"precision": "float16"}, {"source": {"relative_path": "other"}},
                        {"quantization": {}}, {"config": {}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_manifest(manifest(item | changes))

    def test_quantization_contract(self):
        for name in ("shape-dit-q8-blocks-only", "shape-dit-q4-blocks-only", "dino-giant-q8", PAINT_INNER):
            item = component(name)
            q = item["quantization"]
            validate_manifest(manifest(item))
            other_bits = 4 if q["bits"] == 8 else 8
            for invalid in (None, {}, q | {"bits": other_bits}, q | {"group_size": 32},
                            q | {"packed_weight": "uint8"}, q | {"scheme": "other"}):
                with self.subTest(name=name, invalid=invalid), self.assertRaises(ValueError):
                    validate_manifest(manifest(item | {"quantization": invalid}))

    def test_all_and_only_eligible_linears(self):
        linear = SimpleNamespace(ndim=2, shape=(32, 128))
        shape = ["blocks.0.q", "blocks.1.v"]
        dino = ["encoder.layer.0.k", "encoder.layer.1.v"]
        sensitive = ["t_embedder", "x_embedder", "final_layer", "blocks.0.moe.gate", "embeddings"]
        source = {key + ".weight": linear for key in shape + dino + sensitive}
        source["blocks.2.bias"] = linear
        source["blocks.2.conv.weight"] = SimpleNamespace(ndim=3, shape=(2, 4, 64))
        source["blocks.2.odd.weight"] = SimpleNamespace(ndim=2, shape=(64, 31))
        for name, expected in (("shape-dit-q8-blocks-only", shape), ("dino-giant-q8", dino)):
            item = component(name)
            item["quantization"]["module_paths"] = expected[::-1]
            self.assertEqual(verify_modules(item, source), set(expected))
            for paths in ([], expected[:1], expected[:1] * 2, expected + ["extra"], expected + expected,
                          *([expected[0], key] for key in sensitive)):
                item["quantization"]["module_paths"] = paths
                with self.subTest(name=name, paths=paths), self.assertRaises(ValueError):
                    verify_modules(item, source)

    def test_inner_is_opt_in_and_requires_480_unique_transformers(self):
        self.assertEqual(len(DEFAULT_COMPONENTS), 6)
        self.assertNotIn(PAINT_INNER, DEFAULT_COMPONENTS)
        item = component(PAINT_INNER)
        validate_manifest(manifest(item))
        with self.assertRaises(ValueError):
            validate_manifest(manifest(item | {"tensor_count": 1054}))
        paths = item["quantization"]["module_paths"]
        for invalid in (paths[:-1], paths[:-1] + [paths[0]], paths[:-1] + ["time_embedding.linear_1"]):
            item["quantization"]["module_paths"] = invalid
            with self.assertRaises(ValueError):
                validate_manifest(manifest(item))

    def test_inner_source_precision_and_layout(self):
        metadata = {"schema": "hy3d-inner-unet-mlx-v1", "dtype": "float16",
                    "layout": "conv2d=OHWI;linear=OI;norm=channels", "parameter_count": "1054"}
        source = {f"layer.{i}.weight": SimpleNamespace(dtype="F16") for i in range(1054)}
        validate_inner_source(source, metadata, "F16")
        for key in metadata:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_inner_source(source, metadata | {key: "other"}, "F16")
        source["layer.0.weight"].dtype = "F32"
        with self.assertRaises(ValueError):
            validate_inner_source(source, metadata, "F16")
        del source["layer.0.weight"]
        with self.assertRaises(ValueError):
            validate_inner_source(source, metadata, "F16")

    def test_inner_filenames_match_the_swift_consumer(self):
        for key in ("source", "payload"):
            item = component(PAINT_INNER)
            item[key]["file"] = "other.safetensors"
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_manifest(manifest(item))

    def test_inner_only_packs_two_dimensional_transformers(self):
        item = component(PAINT_INNER)
        paths = item["quantization"]["module_paths"]
        linear = SimpleNamespace(ndim=2, shape=(128, 64))
        source = {path + ".weight": linear for path in paths}
        source.update({
            "time_embedding.linear_1.weight": linear,
            "down_block_0.resnets.0.time_emb_proj.weight": linear,
            "mid_attn.proj_out.bias": linear,
            "mid_attn.norm.weight": SimpleNamespace(ndim=1, shape=(128,)),
            "down_block_0.attentions.0.conv.weight": SimpleNamespace(ndim=4, shape=(128, 3, 3, 64)),
        })
        self.assertEqual(verify_modules(item, source), set(paths))
        item["quantization"]["module_paths"] = paths[:-1] + ["mid_attn.unknown"]
        with self.assertRaisesRegex(ValueError, "layer set"):
            verify_modules(item, source)
        source["mid_attn.proj_out.weight"] = SimpleNamespace(ndim=2, shape=(128, 63))
        with self.assertRaisesRegex(ValueError, "width"):
            verify_modules(item, source)
        del source["mid_attn.proj_out.weight"]
        with self.assertRaisesRegex(ValueError, "480"):
            verify_modules(item, source)

    def test_lean_reference_rejects_unused_layers(self):
        with self.assertRaisesRegex(ValueError, "lean reference"):
            verify_modules(component("paint-reference-lean-fp16"), {"block.attn_ref_0.to_q.weight": None})

    def test_dino_config_required_and_bound_to_source(self):
        item = component("dino-giant-fp16")
        del item["config"]
        with self.assertRaises(ValueError):
            validate_manifest(manifest(item))
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "config.json").write_bytes(b'{"hidden_size":1536}')
            (root / "other.json").write_bytes(b'{"hidden_size":256}')
            (root / "model.safetensors").write_bytes(b"placeholder")
            item["payload"] = describe(root / "model.safetensors")
            item["config"] = describe(root / "other.json")
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                verify_component(None, item, root, root / "model.safetensors", root)

    def test_bundle_files_must_be_direct_children(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            nested = root / "nested" / "model.safetensors"
            nested.parent.mkdir()
            nested.write_bytes(b"payload")
            receipt = describe(nested)
            self.assertEqual(verify_file(root, receipt, "nested/model.safetensors"), nested)
            for name in ("nested/model.safetensors", str(nested), "../model.safetensors"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    verify_file(root, receipt | {"file": name})
            (root / nested.name).symlink_to(nested)
            with self.assertRaises(ValueError):
                verify_file(root, receipt)


if __name__ == "__main__":
    unittest.main()
