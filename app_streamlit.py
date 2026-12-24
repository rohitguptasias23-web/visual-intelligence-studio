"""Streamlit app: explore EuroSAT as a grid, select an image, see similar images.

Usage:
    streamlit run app_streamlit.py
"""
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from grid_generator import arrange, class_colors, make_grid, sample_ids
from visual_analysis import get_similar, load_data

st.set_page_config(page_title="EuroSAT Visual Intelligence Studio", layout="wide")

COLS, K = 20, 8
THUMB, BORDER = 48, 3
CELL = THUMB + 2 * BORDER
ARRANGEMENTS = ["Raster", "Random", "Similarity", "Clustered"]


@st.cache_resource
def get_data():
    return load_data()


df, FEATS = get_data()
CLASSES = sorted(df["label"].unique())
COLORS = class_colors(df)
METHODS = list(FEATS)


@st.cache_data(max_entries=32)
def clustered_order(feature, ids_tuple, seed):
    return arrange("Clustered", np.array(ids_tuple), FEATS[feature], None, COLS, seed)


def open_image(i, size):
    return Image.open(df.loc[i, "path"]).convert("RGB").resize((size, size), Image.BICUBIC)


def pick_random():
    ids = df.index[df["label"] == st.session_state["cls"]]
    st.session_state["query_id"] = int(np.random.default_rng().choice(ids))


# ---------- session state (set before the widgets are drawn) ----------
if "query_id" not in st.session_state:
    st.session_state["query_id"] = int(df.index[df["label"] == "Highway"][0])
if "clicked_id" in st.session_state:          # a tile was clicked in the last run
    st.session_state["query_id"] = st.session_state.pop("clicked_id")

# ---------- sidebar controls ----------
with st.sidebar:
    st.header("Controls")
    feature = st.radio("Feature type (used for similarity)", METHODS, index=METHODS.index("CLIP"))
    arrangement = st.radio("Arrangement", ARRANGEMENTS, index=ARRANGEMENTS.index("Similarity"))
    n = st.slider("Images in the grid", 100, 800, 400, step=20)
    seed = int(st.number_input("Sample seed", min_value=0, value=0, step=1))
    st.selectbox("Class", CLASSES, index=CLASSES.index("Highway"), key="cls")
    st.button("Pick a random image from this class", on_click=pick_random)
    q = int(st.number_input("Query image ID", min_value=0, max_value=len(df) - 1,
                            step=1, key="query_id"))

# ---------- build the grid ----------
X = FEATS[feature]
top, _ = get_similar(X, q, K)

# sample of n images that always contains the query and its 8 neighbours
forced = [q] + [int(i) for i in top]
pool = [int(i) for i in sample_ids(len(df), n + len(forced), seed) if int(i) not in forced]
ids = np.sort(np.array(pool[: n - len(forced)] + forced))

if arrangement == "Clustered":
    with st.spinner("Building clustered layout..."):
        order = clustered_order(feature, tuple(int(i) for i in ids), seed)
else:
    order = arrange(arrangement, ids, X, q, COLS, seed)

grid = make_grid(df, order, COLS, thumb=THUMB, border=BORDER, query=q, highlight=top)

# ---------- main page ----------
st.title("EuroSAT Visual Intelligence Studio")
st.write(f"{len(df):,} satellite tiles, {len(CLASSES)} land-use classes. "
         "Click a tile, type an ID, or pick a random image to see its most similar images.")

left, right = st.columns([3, 1])

with left:
    click = streamlit_image_coordinates(grid, key="grid", use_column_width="always")
    legend = " ".join(
        f"<span style='color:rgb{COLORS[c]}'>&#9632;</span> {c}" for c in CLASSES)
    st.markdown(legend + " <span style='color:rgb(255,215,0)'>&#9632;</span> query (gold)"
                " &#9632; 8 nearest neighbours (black)", unsafe_allow_html=True)

with right:
    st.subheader("Selected image")
    st.image(open_image(q, 256), width=256)
    st.write(f"**ID:** {q}")
    st.write(f"**Class:** {df.loc[q, 'label']}")
    st.write(f"**File:** {df.loc[q, 'rel_path']}")

# handle a new click on the grid (the component remembers the old click, so check it)
if click is not None and click != st.session_state.get("last_click"):
    st.session_state["last_click"] = click
    x = click["x"] * grid.width / click.get("width", grid.width)
    y = click["y"] * grid.height / click.get("height", grid.height)
    pos = int(y // CELL) * COLS + int(x // CELL)
    if 0 <= pos < len(order):
        st.session_state["clicked_id"] = int(order[pos])
        st.rerun()

# ---------- similar images for both methods ----------
for col, method in zip(st.columns(2), METHODS):
    with col:
        near, scores = get_similar(FEATS[method], q, K)
        same = int((df.loc[near, "label"] == df.loc[q, "label"]).sum())
        st.subheader(method)
        st.write(f"{same} of {K} neighbours have the label *{df.loc[q, 'label']}*")
        cells = st.columns(4)
        for j, (i, s) in enumerate(zip(near, scores)):
            cells[j % 4].image(open_image(i, 128), caption=f"id {i} | {df.loc[i, 'label']} | {s:.2f}")
