"""Step 3: similarity, neighbours, and the colour vs CLIP comparison.

Similarity method: cosine similarity. Every feature vector is scaled to length 1,
so cosine similarity is just a dot product (X @ X[q]).

Usage:
    python visual_analysis.py
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from config import DATA_DIR, FEATURE_FILES, METADATA_CSV, BASE_DIR


def load_data():
    """Return the metadata table and a dict {method name: normalised feature matrix}."""
    df = pd.read_csv(METADATA_CSV)
    df["path"] = [str(DATA_DIR / r) for r in df["rel_path"]]   # full image path on this computer
    feats = {}
    for name, f in FEATURE_FILES.items():
        X = normalize(np.load(f).astype("float32"))
        if len(X) != len(df):
            raise ValueError(f"{f.name} has {len(X)} rows but metadata has {len(df)}")
        feats[name] = X
    return df, feats


def get_similar(X, q, k=8):
    """ids and cosine scores of the k images most similar to image q (q itself removed)."""
    sims = X @ X[q]
    sims[q] = -1
    top = np.argsort(-sims)[:k]
    return top, sims[top]


def class_index(df):
    classes = sorted(df["label"].unique())
    cls_idx = df["label"].map({c: i for i, c in enumerate(classes)}).values
    return classes, cls_idx


def all_neighbors(X, k=8, chunk=1000):
    """k nearest neighbours of every image. Returns an (n, k) array of ids."""
    n = len(X)
    out = np.empty((n, k), dtype=np.int32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sims = X[s:e] @ X.T
        sims[np.arange(e - s), np.arange(s, e)] = -np.inf
        part = np.argpartition(-sims, k, axis=1)[:, :k]
        row = np.arange(e - s)[:, None]
        out[s:e] = part[row, np.argsort(-sims[row, part], axis=1)]
    return out


def purity(nn, cls_idx):
    """Share of the neighbours that have the same label as the image (one value per image)."""
    return (cls_idx[nn] == cls_idx[:, None]).mean(1)


def precision_at_k(X, labels, k=8, n_per_class=200, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array(labels)
    out = {}
    for lab in sorted(set(labels)):
        idx = rng.choice(np.where(labels == lab)[0], n_per_class, replace=False)
        out[lab] = np.mean([(labels[get_similar(X, q, k)[0]] == lab).mean() for q in idx])
    return pd.Series(out)


def neighbor_confusion(nn, cls_idx, classes):
    """Row = class of the query, column = class of its neighbours (rows add up to 1)."""
    nb = cls_idx[nn]
    conf = np.zeros((len(classes), len(classes)))
    for c in range(len(classes)):
        counts = np.bincount(nb[cls_idx == c].ravel(), minlength=len(classes))
        conf[c] = counts / counts.sum()
    return pd.DataFrame(conf, index=classes, columns=classes)


def neighbor_overlap(nn_a, nn_b):
    return np.array([len(set(a) & set(b)) / len(a) for a, b in zip(nn_a, nn_b)])


def main():
    df, feats = load_data()
    classes, cls_idx = class_index(df)
    print(f"{len(df)} images, {len(classes)} classes, methods: {list(feats)}")

    table = pd.DataFrame({m: precision_at_k(X, df["label"]) for m, X in feats.items()})
    print("\nPrecision@8 (200 random images per class):")
    print(table.round(3).to_string())
    print("\nAverage:\n", table.mean().round(3).to_string())
    table.round(3).to_csv(BASE_DIR / "precision_comparison.csv")

    nn = {m: all_neighbors(X) for m, X in feats.items()}
    for m in feats:
        print(f"\n{m}: average purity over all images = {purity(nn[m], cls_idx).mean():.3f}")
        neighbor_confusion(nn[m], cls_idx, classes).round(3).to_csv(
            BASE_DIR / f"confusion_{m.split()[0].lower()}.csv")

    names = list(feats)
    if len(names) == 2:
        ov = neighbor_overlap(nn[names[0]], nn[names[1]])
        print(f"\nAverage overlap of top-8 neighbours: {ov.mean():.3f}")
        print(f"Images where the two methods share no neighbour: {(ov == 0).mean():.1%}")


if __name__ == "__main__":
    main()
