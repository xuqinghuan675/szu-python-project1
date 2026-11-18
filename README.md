# Project 1: OpenCLIP ViT-B-32 Image Encoder in NumPy

Pure NumPy forward implementation of the OpenCLIP ViT-B-32 visual encoder (`image_encoder.py`), producing L2-normalized `[B, 512]` image embeddings matching the FP32 teacher reference.

## Environment Setup

Python 3.9+ is required. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Reproduce Results

1. **Verify all intermediate stages and final outputs** (requires `weights/image_encoder.npz` and `assets/` from the course attachment):

```bash
python check.py --stage all
```

2. **Generate output embeddings** for the supplied 10 images (or custom image paths):

```bash
python run.py --output output_tokens.npz
python run.py --images path/to/img1.jpg path/to/img2.png --output my_tokens.npz
```

## Implemented Modules (`image_encoder.py`)

- `TODO-01`: `ImageEncoder.patchify` — `[B, 3, 224, 224] -> [B, 49, 3072]`
- `TODO-02`: `MultiHeadAttention.split_heads` — `[B, N, 768] -> [B, 12, N, 64]`
- `TODO-03`: `MultiHeadAttention.__call__` — scaled dot-product attention, head merging, output projection
- `TODO-04`: `TransformerBlock.__call__` — residual connections and 2-layer GELU MLP
- `TODO-05`: `ImageEncoder.embed` — patch projection, CLS token prepending, positional embedding
- `TODO-06`: `ImageEncoder.__call__` — CLS selection, post-LayerNorm, `[768, 512]` projection, unit normalization
