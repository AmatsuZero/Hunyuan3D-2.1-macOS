# Hunyuan3D-2.1-Shape

## Quick Inference

For Apple Silicon inference in this checkout, use the [root uv setup and CLI](../README.md#choose-a-macos-backend). The local `requirements.txt` is the legacy pip list; it is not the macOS lockfile. The CUDA/DeepSpeed training workflow below is separate.

Given a reference image `image.png`, you can run inference using the following code. The result will be saved as `demo.glb`.

```bash
python3 minimal_demo.py
```

**Memory Recommendation:** For we recommend using a GPU with at least **10GB VRAM**.

# Training

Here we demonstrate the complete training workflow of DiT on a small dataset.

## Data Preprocessing

The rendering and watertight mesh generation process is described in detail in [this document](tools/README.md). After preprocessing, the dataset directory structure should look like the following:

```yaml
dataset/preprocessed/{uid}
├── geo_data
│   ├── {uid}_sdf.npz
│   ├── {uid}_surface.npz
│   └── {uid}_watertight.obj
└── render_cond
    ├── 000.png
    ├── ...
    ├── 023.png
    ├── mesh.ply
    └── transforms.json
```

The DiT training configs use eight preprocessed Objaverse-XL examples. From this directory (`hy3dshape/`), fetch them before starting a training run:

```bash
uv run --isolated --locked --only-group asset-tools ../tools/fetch_mini_trainset.py
```

This restores `tools/mini_trainset/preprocessed/`, the path already used by the training configs. The helper uses the pinned `huggingface-hub` asset-tools group; inference needs neither the samples nor this download step. It verifies all 224 files (about 92 MiB) against [the original source tree](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tree/82920d643c0dc2f7bfd7255f45f62d386edfe60c/hy3dshape/tools/mini_trainset/preprocessed). An existing verified copy works offline. An incomplete or modified copy is left untouched; to install elsewhere, use `--output-dir /path/to/preprocessed` and update the training config.

To use `hf` directly **from the repository root in a fresh checkout**, fetch only the sample directory from the [pinned Tencent Space](https://huggingface.co/spaces/tencent/Hunyuan3D-2.1/tree/61d23d8ce7d066d418ed501df7c3ee4329817f14/hy3dshape/tools/mini_trainset/preprocessed):

```bash
hf download tencent/Hunyuan3D-2.1 --repo-type space \
  --revision 61d23d8ce7d066d418ed501df7c3ee4329817f14 \
  --include 'hy3dshape/tools/mini_trainset/preprocessed/*' --local-dir .
uv run --isolated --locked --only-group asset-tools tools/fetch_mini_trainset.py  # verify the downloaded files
```

## Launching Training

We provide example configuration files and launch scripts for reference. By default, the training runs on a single node with 8 GPUs using DeepSpeed. Users can modify the configurations and scripts as needed to suit their environment.

Configuration File
```
configs/hunyuandit-mini-overfitting-flowmatching-dinol518-bf16-lr1e4-4096.yaml
```
Launch Script

```
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export num_gpu_per_node=8

export node_num=1
export node_rank=0
export master_ip=0.0.0.0 # set your master_ip

# export config=configs/hunyuandit-finetuning-flowmatching-dinol518-bf16-lr1e5-4096.yaml
# export output_dir=output_folder/dit/fintuning_lr1e5
export config=configs/hunyuandit-mini-overfitting-flowmatching-dinol518-bf16-lr1e4-4096.yaml
export output_dir=output_folder/dit/overfitting_depth_16_token_4096_lr1e4

bash scripts/train_deepspeed.sh $node_num $node_rank $num_gpu_per_node $master_ip $config $output_dir
```
