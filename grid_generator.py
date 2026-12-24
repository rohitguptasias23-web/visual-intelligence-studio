"""Step 4: grid arrangements (raster, random, similarity, clustered).

Each tile has a border in its class colour. The query image gets a gold border,
highlighted images get a black border.

Usage:
    python grid_generator.py --feature CLIP --n 400
    python grid_generator.py --feature "Colour histogram" --query 9053
"""
import argparse

import numpy as np
from PIL import Image

from config import FIGURES_DIR

QUERY_COLOR = (255, 215, 0)
HIGHLIGHT_COLOR = (0, 0, 0)
_PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
            (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)]


def class_colors(df):
    """One colour per class (alphabetical order)."""
    return {c: _PALETTE[i % len(_PALETTE)] for i, c in enumerate(sorted(df["label"].unique()))}


_thumb_cache = {}
def get_thumb(path, size=64):
    key = (path, size)
    if key not in _thumb_cache:
        im = Image.open(path).convert("RGB")
        if im.size[0] != size:
            im = im.resize((size, size), Image.NEAREST)
        _thumb_cache[key] = im
    return _thumb_cache[key]


def make_grid(df, ids, cols, thumb=64, border=3, query=None, highlight=()):
    """Draw the images `ids` (in this order) as one grid picture. df must be indexed by image id."""
    colors = class_colors(df)
    highlight = {int(i) for i in highlight}
    rows = int(np.ceil(len(ids) / cols))
    cell = thumb + 2 * border
    canvas = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    for n, i in enumerate(ids):
        i = int(i)
        if query is not None and i == int(query):
            colour = QUERY_COLOR
        elif i in highlight:
            colour = HIGHLIGHT_COLOR
        else:
            colour = colors[df.loc[i, "label"]]
        tile = Image.new("RGB", (cell, cell), colour)
        tile.paste(get_thumb(df.loc[i, "path"], thumb), (border, border))
        r, c = divmod(n, cols)
        canvas.paste(tile, (c * cell, r * cell))
    return canvas


def sample_ids(n_total, n=400, seed=0):
    return np.sort(np.random.default_rng(seed).choice(n_total, n, replace=False))


def ensure_query(ids, q):
    ids = list(ids)
    if q not in ids:
        ids[-1] = q
    return np.sort(np.array(ids))


def arrange_raster(ids):
    return np.sort(ids)


def arrange_random(ids, seed=1):
    return np.random.default_rng(seed).permutation(ids)


def arrange_similarity(ids, X, query):
    """Most similar to the query first."""
    return ids[np.argsort(-(X[ids] @ X[query]))]


def arrange_clustered(ids, X, cols, seed=0):
    """t-SNE puts similar images close together, then each image gets its own grid cell."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.manifold import TSNE

    ids = np.asarray(ids)
    n = len(ids)
    assert n % cols == 0, "number of images must be a multiple of cols"
    rows = n // cols
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(X[ids])
    emb = (emb - emb.min(0)) / (emb.max(0) - emb.min(0) + 1e-9)
    gy, gx = np.divmod(np.arange(n), cols)
    grid_xy = np.stack([gx / (cols - 1), gy / (rows - 1)], axis=1)
    cost = ((emb[:, None, :] - grid_xy[None, :, :]) ** 2).sum(-1)
    r, c = linear_sum_assignment(cost)
    order = np.empty(n, dtype=int)
    order[c] = ids[r]
    return order


def arrange(name, ids, X, query, cols, seed=0):
    """name: 'Raster', 'Random', 'Similarity' or 'Clustered'."""
    if name == "Raster":
        return arrange_raster(ids)
    if name == "Random":
        return arrange_random(ids, seed + 1)
    if name == "Similarity":
        return arrange_similarity(ids, X, query)
    if name == "Clustered":
        return arrange_clustered(ids, X, cols, seed)
    raise ValueError(name)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from visual_analysis import load_data

    ap = argparse.ArgumentParser()
    ap.add_argument("--feature", default="CLIP", choices=["CLIP", "Colour histogram"])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--cols", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query", type=int, default=None)
    args = ap.parse_args()

    df, feats = load_data()
    X = feats[args.feature]
    query = args.query if args.query is not None else int(df[df["label"] == "Highway"].index[0])
    ids = ensure_query(sample_ids(len(df), args.n, args.seed), query)

    names = ["Raster", "Random", "Similarity", "Clustered"]
    fig, axes = plt.subplots(1, 4, figsize=(24, 7))
    for ax, name in zip(axes, names):
        order = arrange(name, ids, X, query, args.cols, args.seed)
        ax.imshow(make_grid(df, order, args.cols, query=query))
        ax.set_title(name, fontsize=13)
        ax.axis("off")
    colors = class_colors(df)
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255) for c in colors.values()]
    fig.legend(handles, list(colors), loc="lower center", ncol=5)
    fig.suptitle(f"{args.feature} - query id {query} ({df.loc[query, 'label']}, gold border)")
    plt.tight_layout(rect=(0, 0.06, 1, 0.95))
    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / f"grids_{args.feature.split()[0].lower()}.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    print("Saved", out)


if __name__ == "__main__":
    main()
