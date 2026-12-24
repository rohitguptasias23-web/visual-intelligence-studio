"""Paths and settings shared by all scripts."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Where the EuroSAT RGB images are. Override with the EUROSAT_DIR environment variable.
DATA_DIR = Path(os.environ.get("EUROSAT_DIR", BASE_DIR / "data" / "EuroSAT_RGB"))

METADATA_CSV = BASE_DIR / "metadata.csv"
FIGURES_DIR = BASE_DIR / "figures"

FEATURE_FILES = {
    "Colour histogram": BASE_DIR / "features_colorhist.npy",
    "CLIP": BASE_DIR / "embeddings.npy",
}

CLIP_MODEL = "openai/clip-vit-base-patch32"

# Zenodo file link. Check it against the Download button on the EuroSAT Zenodo page.
DATASET_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
