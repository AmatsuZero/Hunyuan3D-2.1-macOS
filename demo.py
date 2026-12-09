import sys
from pathlib import Path

from hunyuan3d_launcher.hybrid_runtime import configure_paint_config
from hunyuan3d_launcher.launcher import build_cli_parser
from tools.quality_demo.mlx_entrypoint import launch_if_requested


ROOT = Path(__file__).resolve().parent


def _paint_config(max_num_view: int, resolution: int):
    from textureGenPipeline import Hunyuan3DPaintConfig

    return configure_paint_config(Hunyuan3DPaintConfig(max_num_view, resolution), ROOT)


def prepare_input_image(image, remover_factory=None):
    """Remove an opaque RGB background while retaining existing alpha unchanged."""
    if image.mode != "RGB":
        return image.convert("RGBA")
    if remover_factory is None:
        from hy3dshape.rembg import BackgroundRemover

        remover_factory = BackgroundRemover
    return remover_factory()(image)


def load_input_image(image_path: str):
    from PIL import Image

    return prepare_input_image(Image.open(image_path))

def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    mlx_exit = launch_if_requested(
        arguments,
        target=ROOT / "tools" / "quality_demo" / "run_mlx_end_to_end.py",
    )
    if mlx_exit is not None:
        return mlx_exit

    parser = build_cli_parser(default_device="cuda")
    args = parser.parse_args(arguments)
    input_path = Path(args.image).expanduser()
    if not input_path.is_file():
        parser.error(f"input image was not found: {input_path}")
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT / "hy3dshape"))
    sys.path.insert(0, str(ROOT / "hy3dpaint"))

    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    try:
        from torchvision_fix import apply_fix
        apply_fix()
    except ImportError:
        print("Warning: torchvision_fix module not found, proceeding without compatibility fix")
    except Exception as exc:
        print(f"Warning: Failed to apply torchvision fix: {exc}")

    pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2.1", device=args.device
    )
    image_path = str(input_path)
    image = load_input_image(image_path)

    mesh = pipeline_shapegen(image=image)[0]
    shape_path = output_dir / "demo.glb"
    mesh.export(shape_path)
    if args.no_texture:
        return 0

    from textureGenPipeline import Hunyuan3DPaintPipeline

    paint_pipeline = Hunyuan3DPaintPipeline(_paint_config(max_num_view=6, resolution=512))
    paint_pipeline(
        mesh_path=str(shape_path),
        image_path=image_path,
        output_mesh_path=str(output_dir / "demo_textured.glb"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
