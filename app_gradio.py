"""Gradio app: explore EuroSAT as a grid, select an image, see similar images.

Usage:
    python app_gradio.py            # opens on http://127.0.0.1:7860
    python app_gradio.py --share    # also creates a public link (use this on Colab)
"""
import argparse
from functools import lru_cache

import numpy as np
import gradio as gr
from PIL import Image

from grid_generator import arrange, class_colors, make_grid, sample_ids
from visual_analysis import get_similar, load_data

df, FEATS = load_data()
CLASSES = sorted(df["label"].unique())
COLORS = class_colors(df)
COLS, K = 20, 8
THUMB, BORDER = 48, 3
CELL = THUMB + 2 * BORDER
ARRANGEMENTS = ["Raster", "Random", "Similarity", "Clustered"]
METHODS = list(FEATS)          # ["Colour histogram", "CLIP"]
DEFAULT_QUERY = int(df.index[df["label"] == "Highway"][0])

LEGEND = "  ".join(
    f"<span style='color:rgb{COLORS[c]}; font-size:20px'>&#9632;</span> {c}" for c in CLASSES
) + "  <span style='color:rgb(255,215,0); font-size:20px'>&#9632;</span> query (gold)" \
    "  <span style='color:black; font-size:20px'>&#9632;</span> its 8 nearest neighbours (black)"


@lru_cache(maxsize=32)
def clustered_order(feature, ids_tuple, seed):
    return arrange("Clustered", np.array(ids_tuple), FEATS[feature], None, COLS, seed)


def neighbours_panel(method, q):
    top, scores = get_similar(FEATS[method], q, K)
    q_label = df.loc[q, "label"]
    items, same = [], 0
    for i, s in zip(top, scores):
        lab = df.loc[i, "label"]
        same += int(lab == q_label)
        img = Image.open(df.loc[i, "path"]).convert("RGB").resize((128, 128), Image.BICUBIC)
        items.append((img, f"id {i} | {lab} | {s:.2f}"))
    return f"**{method}**: {same} of {K} neighbours have the label *{q_label}*", items


def run(feature, arrangement, n, seed, query_id):
    n, seed = int(n), int(seed)
    q = int(np.clip(query_id, 0, len(df) - 1))
    X = FEATS[feature]
    top, _ = get_similar(X, q, K)

    # sample of n images that always contains the query and its 8 neighbours
    forced = [q] + [int(i) for i in top]
    pool = [int(i) for i in sample_ids(len(df), n + len(forced), seed) if int(i) not in forced]
    ids = np.sort(np.array(pool[: n - len(forced)] + forced))

    if arrangement == "Clustered":
        order = clustered_order(feature, tuple(int(i) for i in ids), seed)
    else:
        order = arrange(arrangement, ids, X, q, COLS, seed)

    grid = make_grid(df, order, COLS, thumb=THUMB, border=BORDER, query=q, highlight=top)

    row = df.loc[q]
    details = (f"### Selected image: id {q}\n"
               f"Class: **{row['label']}** | file: `{row['rel_path']}` | "
               f"grid: {arrangement}, {feature}, {n} images")
    q_img = Image.open(row["path"]).convert("RGB").resize((256, 256), Image.BICUBIC)

    cap_a, gal_a = neighbours_panel(METHODS[0], q)
    cap_b, gal_b = neighbours_panel(METHODS[1], q)
    return grid, [int(i) for i in order], details, q_img, cap_a, gal_a, cap_b, gal_b, q


def pick_random(cls):
    return int(np.random.default_rng().choice(df.index[df["label"] == cls]))


def on_click(order, evt: gr.SelectData):
    """Click on a tile in the grid -> that image becomes the query."""
    try:
        x, y = evt.index
        return int(order[int(y // CELL) * COLS + int(x // CELL)])
    except Exception:
        return gr.update()


with gr.Blocks(title="EuroSAT Visual Intelligence Studio") as demo:
    gr.Markdown(
        "# EuroSAT Visual Intelligence Studio\n"
        "27,000 satellite tiles, 10 land-use classes. Choose a feature type and an arrangement, "
        "then select an image (click a tile, type an ID, or pick a random one) to see its most similar images."
    )
    order_state = gr.State([])

    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            feature = gr.Radio(METHODS, value="CLIP", label="Feature type (used for similarity)")
            arrangement = gr.Radio(ARRANGEMENTS, value="Similarity", label="Arrangement")
            n = gr.Slider(100, 800, value=400, step=20, label="Images in the grid")
            seed = gr.Number(value=0, precision=0, label="Sample seed (changes which images are shown)")
            cls = gr.Dropdown(CLASSES, value="Highway", label="Class")
            rand_btn = gr.Button("Pick a random image from this class")
            query_id = gr.Number(value=DEFAULT_QUERY, precision=0, label="Query image ID (0 to 26999)")
            go = gr.Button("Update grid", variant="primary")
            q_img = gr.Image(label="Selected image (enlarged)", interactive=False, height=256)
        with gr.Column(scale=3):
            grid = gr.Image(label="Grid (click a tile to select it)", type="pil", interactive=False)
            gr.HTML(LEGEND)

    details = gr.Markdown()
    with gr.Row():
        with gr.Column():
            cap_a = gr.Markdown()
            gal_a = gr.Gallery(label=f"8 most similar - {METHODS[0]}", columns=4, height=330)
        with gr.Column():
            cap_b = gr.Markdown()
            gal_b = gr.Gallery(label=f"8 most similar - {METHODS[1]}", columns=4, height=330)

    inputs = [feature, arrangement, n, seed, query_id]
    outputs = [grid, order_state, details, q_img, cap_a, gal_a, cap_b, gal_b, query_id]

    go.click(run, inputs, outputs)
    rand_btn.click(pick_random, [cls], [query_id]).then(run, inputs, outputs)
    grid.select(on_click, [order_state], [query_id]).then(run, inputs, outputs)
    demo.load(run, inputs, outputs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public link (needed on Colab)")
    args = ap.parse_args()
    demo.launch(share=args.share)
