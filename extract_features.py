"""Step 2: turn every image into numbers and save them.

Colour histogram: 8 bins per RGB channel = 512 numbers per image.
CLIP (ViT-B/32): 512-number image embedding, scaled to length 1.

Usage:
    python extract_features.py                       # both methods
    python extract_features.py --methods colour      # only colour
    python extract_features.py --force               # recompute even if files exist
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import BASE_DIR, CLIP_MODEL, DATA_DIR, FEATURE_FILES, METADATA_CSV


def color_hist(path, bins=8):
    img = np.array(Image.open(path).convert("RGB"))
    h, _ = np.histogramdd(img.reshape(-1, 3), bins=(bins,) * 3, range=((0, 256),) * 3)
    h = h.flatten()
    return (h / h.sum()).astype("float32")


def extract_colour(df, out_file):
    feats = np.stack([color_hist(DATA_DIR / r) for r in tqdm(df["rel_path"], desc="colour")])
    np.save(out_file, feats)
    print("Saved", out_file, feats.shape)


def extract_clip(df, out_file, chunk_dir, chunk=1000, batch_size=64):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("CLIP device:", device)
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)

    def embed(imgs):
        pixel_values = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            out = model.vision_model(pixel_values=pixel_values)
            f = model.visual_projection(out.pooler_output)
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype("float32")

    chunk_dir.mkdir(parents=True, exist_ok=True)
    paths = [DATA_DIR / r for r in df["rel_path"]]
    for start in tqdm(range(0, len(paths), chunk), desc="clip chunks"):
        part = chunk_dir / f"chunk_{start:06d}.npy"
        if part.exists():                       # resume after a disconnect
            continue
        end = min(start + chunk, len(paths))
        feats = []
        for i in range(start, end, batch_size):
            j = min(i + batch_size, end)
            feats.append(embed([Image.open(p).convert("RGB") for p in paths[i:j]]))
        np.save(part, np.concatenate(feats))

    files = sorted(chunk_dir.glob("chunk_*.npy"))
    clip_feats = np.concatenate([np.load(f) for f in files])
    np.save(out_file, clip_feats)
    print("Saved", out_file, clip_feats.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", choices=["colour", "clip"], default=["colour", "clip"])
    ap.add_argument("--out-dir", default=str(BASE_DIR), help="where to save the .npy files")
    ap.add_argument("--force", action="store_true", help="recompute even if the file exists")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_CSV)

    if "colour" in args.methods:
        f = out_dir / FEATURE_FILES["Colour histogram"].name
        if f.exists() and not args.force:
            print(f.name, "already exists (use --force to recompute)")
        else:
            extract_colour(df, f)

    if "clip" in args.methods:
        f = out_dir / FEATURE_FILES["CLIP"].name
        if f.exists() and not args.force:
            print(f.name, "already exists (use --force to recompute)")
        else:
            extract_clip(df, f, out_dir / "cache" / "clip_chunks")
