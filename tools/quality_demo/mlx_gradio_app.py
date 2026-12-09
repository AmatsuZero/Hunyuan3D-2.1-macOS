#!/usr/bin/env python3
"""Torch-free Gradio UI for the explicit standalone MLX backend."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import gradio as gr
from PIL import Image

from mlx_entrypoint import require_torch_free
from mlx_foreground import DEFAULT_MODEL, SUPPORTED_MODELS, SUPPORTED_MODES


RUNNER = Path(__file__).with_name("run_mlx_end_to_end.py")


def run_standalone(
    image: Image.Image,
    foreground: str,
    foreground_model: str,
    shape_steps: int,
    paint_steps: int,
    octree_resolution: int,
    render_size: int,
    texture_size: int,
    remesh_faces: int,
    seed: int,
) -> tuple[str, str, str, str]:
    """Save an upload, execute the no-Torch runner, and return its textured GLB."""
    if image is None:
        raise gr.Error("Choose an input image.")
    output_dir = Path(tempfile.mkdtemp(prefix="hunyuan3d-mlx-"))
    input_path = output_dir / "input.png"
    image.save(input_path)
    command = [
        sys.executable,
        str(RUNNER),
        "--image", str(input_path),
        "--output-dir", str(output_dir / "output"),
        "--foreground", foreground,
        "--foreground-model", foreground_model,
        "--shape-steps", str(int(shape_steps)),
        "--paint-steps", str(int(paint_steps)),
        "--octree-resolution", str(int(octree_resolution)),
        "--render-size", str(int(render_size)),
        "--texture-size", str(int(texture_size)),
        "--remesh-faces", str(int(remesh_faces)),
        "--seed", str(int(seed)),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        detail = completed.stderr.strip().splitlines() or completed.stdout.strip().splitlines() or [f"exit {completed.returncode}"]
        raise gr.Error(f"Standalone MLX generation failed: {detail[-1]}")
    textured_glb = output_dir / "output" / "textured_mlx_torchfree.glb"
    report = output_dir / "output" / "report.json"
    preview = output_dir / "output" / "textured_4view_preview.png"
    if not all(path.is_file() for path in (textured_glb, report, preview)):
        raise gr.Error("Standalone runner exited without a GLB, preview, or report.")
    return str(textured_glb), str(preview), str(textured_glb), str(report)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Hunyuan3D MLX Standalone") as app:
        gr.Markdown(
            "# Hunyuan3D MLX standalone\n"
            "This explicit opt-in UI runs the Torch-free MLX image-to-textured-GLB pipeline."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Reference image", type="pil", image_mode="RGBA")
                foreground = gr.Radio(SUPPORTED_MODES, value="auto", label="Foreground")
                foreground_model = gr.Radio(SUPPORTED_MODELS, value=DEFAULT_MODEL, label="Foreground engine")
                with gr.Accordion("Generation settings", open=False):
                    shape_steps = gr.Slider(1, 60, value=30, step=1, label="Shape steps")
                    paint_steps = gr.Slider(1, 30, value=15, step=1, label="Paint steps")
                    octree_resolution = gr.Dropdown([128, 256], value=256, label="Octree resolution")
                    render_size = gr.Dropdown([512, 1024], value=1024, label="Render size")
                    texture_size = gr.Dropdown([1024, 2048], value=2048, label="Texture size")
                    remesh_faces = gr.Slider(10000, 80000, value=40000, step=1000, label="Remesh faces")
                    seed = gr.Number(value=42, precision=0, label="Seed")
                generate = gr.Button("Generate textured GLB", variant="primary")
            with gr.Column():
                model = gr.Model3D(label="Textured GLB")
                preview = gr.Image(label="Four-view texture preview", interactive=False)
                download = gr.File(label="Download GLB")
                report = gr.File(label="Report JSON")
        generate.click(
            run_standalone,
            inputs=[
                image, foreground, foreground_model, shape_steps, paint_steps,
                octree_resolution, render_size, texture_size, remesh_faces, seed,
            ],
            outputs=[model, preview, download, report],
            api_name="generate",
        )
    return app.queue(default_concurrency_limit=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", "--server-name", dest="host", default="127.0.0.1")
    parser.add_argument("--listen", action="store_true", help="Bind to 0.0.0.0 instead of localhost.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        require_torch_free()
    except RuntimeError as exc:
        sys.exit(str(exc))
    host = "0.0.0.0" if args.listen else args.host
    build_app().launch(server_name=host, server_port=args.port)


if __name__ == "__main__":
    main()
