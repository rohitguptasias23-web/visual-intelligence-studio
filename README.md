# Visual Intelligence Studio

**Student:** Rohit Gupta, Krea University  
**Course:** Visual AI, Mini Project, December 2026

A visual explorer for the EuroSAT RGB satellite images (27,000 tiles, 10 land-use classes). It compares two ways of finding similar images: **colour histograms** and **CLIP embeddings**.

## Screenshots

[Open the Screenshot folder](Screenshot/). Click any picture to open it in full size.

### Gradio grid

[![Gradio grid](Screenshot/gradio_grid.jpeg)](Screenshot/gradio_grid.jpeg)

### Gradio similar images

[![Gradio similar images](Screenshot/gradio_similar.jpeg)](Screenshot/gradio_similar.jpeg)

### Streamlit grid

[![Streamlit grid](Screenshot/streamlit_grid.jpeg)](Screenshot/streamlit_grid.jpeg)

### Streamlit similar images

[![Streamlit similar images](Screenshot/streamlit_similar.jpeg)](Screenshot/streamlit_similar.jpeg)

### Streamlit clustered layout

[![Streamlit clustered layout](Screenshot/streamlit_clustered.jpeg)](Screenshot/streamlit_clustered.jpeg)

## Features

- Grid arrangements: Raster, Random, Similarity and Clustered (t-SNE)
- Select any image and see its 8 most similar images under both methods
- Two web apps (Gradio and Streamlit) and Python command-line scripts

## Method

| Feature type | Description | Size per image |
|---|---|---|
| Colour histogram | 8 bins per RGB channel | 512 numbers |
| CLIP (ViT-B/32) | Image embedding from `openai/clip-vit-base-patch32` | 512 numbers |

All vectors are scaled to length 1. Similarity is measured with cosine similarity.

## Setup

Python 3.10 or newer is needed.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python prepare_dataset.py --download   # download EuroSAT RGB from Zenodo
python extract_features.py             # create the feature files (a GPU makes CLIP much faster)
```

The dataset and the `.npy` feature files are not stored in this repository because of their size. The commands above create them.

## Run

```bash
python app_gradio.py                   # http://127.0.0.1:7860
streamlit run app_streamlit.py         # http://localhost:8501
python visual_analysis.py              # comparison results
python grid_generator.py --feature CLIP
```

On Google Colab, use `python app_gradio.py --share` to get a public link. Streamlit needs a tunnel such as `cloudflared`.

## Results

Precision@8 is the share of the 8 nearest images that have the same class as the selected image (200 random images per class).

| Class | Colour histogram | CLIP |
|---|---|---|
| Forest | 0.778 | 0.981 |
| Residential | 0.711 | 0.940 |
| Industrial | 0.793 | 0.939 |
| SeaLake | 0.794 | 0.929 |
| HerbaceousVegetation | 0.606 | 0.898 |
| AnnualCrop | 0.576 | 0.889 |
| Pasture | 0.590 | 0.809 |
| PermanentCrop | 0.567 | 0.772 |
| River | 0.517 | 0.712 |
| Highway | 0.300 | 0.693 |
| **Average** | **0.623** | **0.856** |

## Findings

- CLIP scores higher than colour histograms in all 10 classes. The largest gain is for Highway.
- With CLIP, the biggest mix-ups are between River and Highway, and from PermanentCrop to AnnualCrop.
- 381 of 27,000 images have no neighbour of their own class under CLIP. River and Highway have the most.
- The two methods pick very different neighbours. Their average overlap is only 2.3%, and for 84.8% of images they share none.
- In 37 cases colour histograms did well (at least 7 of 8) while CLIP got 0 of 8.

## Project structure

```
config.py              paths and settings
prepare_dataset.py     get images and build metadata.csv
extract_features.py    colour histogram and CLIP features
visual_analysis.py     similarity and comparison
grid_generator.py      grid layouts
app_gradio.py          Gradio app
app_streamlit.py       Streamlit app
figures/               output plots
```

## Dataset

- **Name:** EuroSAT, RGB version (all 27,000 images, 64×64 JPEG, 10 classes)
- **Source:** https://zenodo.org/records/7711810 (file `EuroSAT_RGB.zip`)
- **Licence:** MIT. The images come from Copernicus Sentinel-2 data.
- **Citation:** Helber et al. (2019), "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification", IEEE JSTARS.

The images are not included in this repository.

## Report and video

- Report: [report.pdf](report.pdf)
- Video: ADD_YOUTUBE_LINK

## AI use disclosure

| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude | Helped write the Streamlit app, this README and Colab run steps, and helped fix hosting problems | ADD_WHAT_YOU_CHECKED |

## Collaboration

ADD_COLLABORATORS_OR_WRITE_NONE
