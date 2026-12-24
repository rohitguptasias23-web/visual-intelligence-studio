"""Step 1: get the EuroSAT RGB images and build metadata.csv (one row per image, fixed IDs).

Usage:
    python prepare_dataset.py --download            # download from Zenodo and unzip into data/
    python prepare_dataset.py --zip EuroSAT_RGB.zip # use a zip you already downloaded
    python prepare_dataset.py                       # images already unzipped, only build metadata.csv
"""
import argparse
import urllib.request
import zipfile

import pandas as pd

from config import DATA_DIR, DATASET_URL, METADATA_CSV


def unzip_dataset(zip_path):
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    print("Unzipping", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR.parent)


def download_dataset():
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR.parent / "EuroSAT_RGB.zip"
    if not zip_path.exists():
        print("Downloading", DATASET_URL)
        urllib.request.urlretrieve(DATASET_URL, zip_path)
    unzip_dataset(zip_path)


def build_metadata():
    files = sorted(DATA_DIR.rglob("*.jpg"))   # sorted order = stable IDs
    if not files:
        raise SystemExit(f"No .jpg images found in {DATA_DIR}. Use --download or --zip.")
    rows = [
        {"id": i, "filename": p.name, "label": p.parent.name,
         "rel_path": f"{p.parent.name}/{p.name}"}
        for i, p in enumerate(files)
    ]
    df = pd.DataFrame(rows)
    df.to_csv(METADATA_CSV, index=False)
    print(f"Saved {METADATA_CSV.name}: {len(df)} images")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download EuroSAT RGB from Zenodo")
    ap.add_argument("--zip", help="path to an already downloaded EuroSAT_RGB.zip")
    args = ap.parse_args()

    if args.zip:
        unzip_dataset(args.zip)
    elif args.download:
        download_dataset()
    build_metadata()
