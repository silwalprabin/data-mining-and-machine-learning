"""Clustering lab. Run alone:  streamlit run interactive-labs/clustering/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from dmml import labs
from dmml.datasets import load
from dmml.scratch import KMeansScratch
from dmml.viz import PALETTE

labs.page(
    "Clustering lab",
    "Week 6",
    "learn which shapes each algorithm can find, and how to choose its settings without knowing the answer.",
)
labs.things_to_try(
    [
        "*Four round groups* with K-Means: use the elbow and silhouette charts to choose k before you look at the true groups.",
        "Move the *Round* slider to watch K-Means settle. Then use random starts and change the seed. Does it always end in the same place?",
        "*Two moons*: K-Means fails. Can DBSCAN or single linkage solve it?",
        "*Uneven density* with DBSCAN: is there one eps that works for all three groups?",
        "*Nepal retail shoppers*: name each group in words a shop manager would use.",
    ]
)
side = st.sidebar
side.header("Data")
source = side.selectbox(
    "Dataset", ["Four round groups", "Two moons", "Circles", "Uneven density", "Nepal retail shoppers (synthetic)"]
)
n = side.slider("Number of points", 60, 800, 300, 20)
seed = side.number_input("Random seed", 0, 999, 1)
raw, labels_x = None, ("x1", "x2")
if source == "Four round groups":
    X, truth = make_blobs(
        n,
        centers=[[-4, -3], [-3, 4], [3, 3.5], [4, -3]],
        cluster_std=side.slider("Spread", 0.3, 2.5, 1.0, 0.1),
        random_state=seed,
    )
elif source == "Two moons":
    X, truth = make_moons(n, noise=side.slider("Spread", 0.0, 0.25, 0.06, 0.01), random_state=seed)
elif source == "Circles":
    X, truth = make_circles(n, noise=side.slider("Spread", 0.0, 0.2, 0.05, 0.01), factor=0.4, random_state=seed)
elif source == "Uneven density":
    X, truth = make_blobs(
        [n // 2, n // 4, n - n // 2 - n // 4], centers=[[-3, 0], [2, 3], [3, -3]], cluster_std=[0.3, 0.8, 1.6], random_state=seed
    )
else:
    raw = load("nepal_retail_customers").sample(n, random_state=seed).reset_index(drop=True)
    X = np.log1p(raw[["visits_per_year", "avg_basket_npr"]].to_numpy(float))
    truth = raw["true_segment"].astype("category").cat.codes.to_numpy()
    labels_x = ("Visits per year (log, standardized)", "Average basket (log, standardized)")
X = StandardScaler().fit_transform(X)

side.header("Algorithm")
algorithm = side.selectbox("Algorithm", ["K-Means", "Agglomerative (hierarchical)", "DBSCAN"])
steps = None
if algorithm == "K-Means":
    k = side.slider("Number of clusters (k)", 2, 10, 4)
    init = side.radio("Starting centroids", ["k-means++", "random"], horizontal=True)
    model = KMeansScratch(k, init, seed=seed).fit(X)
    steps = model.steps_
    found = model.labels_
    side.caption("K-Means uses Euclidean distance. The mean is not the right centre for other distances.")
elif algorithm.startswith("Agglomerative"):
    k = side.slider("Number of clusters (k)", 2, 10, 4)
    linkage = side.selectbox("Linkage", ["ward", "average", "complete", "single"])
    metric = "euclidean" if linkage == "ward" else side.selectbox("Distance metric", ["euclidean", "manhattan"])
    if linkage == "ward":
        side.caption("Ward linkage works only with Euclidean distance. Choose another linkage to change it.")
    found = AgglomerativeClustering(k, linkage=linkage, metric=metric).fit_predict(X)
else:
    eps = side.slider("Epsilon (neighbourhood radius)", 0.05, 1.5, 0.3, 0.05)
    smallest = side.slider("Minimum samples", 2, 30, 5)
    metric = side.selectbox("Distance metric", ["euclidean", "manhattan"])
    found = DBSCAN(eps=eps, min_samples=smallest, metric=metric).fit_predict(X)


def silhouette(X, labels):
    """Silhouette over clustered points only, or None if it is not defined."""
    keep = labels != -1
    k = len(set(labels[keep]))
    return silhouette_score(X[keep], labels[keep]) if 1 < k < keep.sum() else None


clusters = len(set(found) - {-1})
s = silhouette(X, found)
cells = st.columns(4)
cells[0].metric("Clusters found", clusters)
cells[1].metric("Noise points", int((found == -1).sum()))
cells[2].metric(
    "Silhouette score",
    "n/a" if s is None else f"{s:.3f}",
    help="From -1 to 1. Higher means tighter, better separated clusters. Noise points are left out.",
)
cells[3].metric(
    "Match with the hidden groups (ARI)",
    f"{adjusted_rand_score(truth, found):.3f}",
    help="Adjusted Rand index. 1 is a perfect match and about 0 is random. Real projects do not have this number.",
)

shown, centres = found, model.cluster_centers_ if steps else None
if steps:
    step = st.slider("Round of K-Means to show", 1, len(steps), len(steps)) if len(steps) > 1 else 1
    centres, shown = steps[step - 1]
    st.caption(
        f"Round {step} of {len(steps)}. In each round, points join the nearest centroid, then centroids move to the mean of their points."
    )


def scatter(labels, title, regions=False):
    fig = go.Figure()
    if regions and centres is not None:
        gx = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 120)
        gy = np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 120)
        grid = np.column_stack([a.ravel() for a in np.meshgrid(gx, gy)])
        zone = ((grid[:, None] - centres[None]) ** 2).sum(axis=2).argmin(axis=1).reshape(120, 120)
        fig.add_contour(
            x=gx,
            y=gy,
            z=zone,
            showscale=False,
            hoverinfo="skip",
            contours=dict(coloring="none", start=0.5, end=len(centres), size=1),
            line=dict(color="grey", width=1),
        )
    for c in sorted(set(labels)):
        noise = c == -1
        fig.add_scatter(
            x=X[labels == c, 0],
            y=X[labels == c, 1],
            mode="markers",
            name="noise" if noise else f"cluster {c}",
            marker=dict(
                size=7,
                color="lightgrey" if noise else PALETTE[c % 8],
                symbol="x" if noise else ["circle", "diamond", "square", "triangle-up", "cross"][c // 8 % 5],
                line=dict(color="white", width=0.5),
            ),
        )
    if regions and centres is not None:
        fig.add_scatter(
            x=centres[:, 0],
            y=centres[:, 1],
            mode="markers",
            name="centroid",
            marker=dict(size=17, symbol="star", color="black", line=dict(color="white", width=1.5)),
        )
    return labs.layout(fig, title, *labels_x, height=450)


left, right = st.columns(2)
with left:
    fig = go.Figure(go.Scatter(x=X[:, 0], y=X[:, 1], mode="markers", marker=dict(color="grey", size=6)))
    labs.show(labs.layout(fig, "What the algorithm is given", *labels_x, height=450), "raw")
with right:
    labs.show(scatter(shown, f"{algorithm}: clusters", regions=True), "clusters")

if algorithm == "DBSCAN":
    distance = np.sort(NearestNeighbors(n_neighbors=min(smallest, n), metric=metric).fit(X).kneighbors(X)[0][:, -1])
    fig = labs.lines(
        {f"distance to neighbour number {smallest} (counting the point itself)": distance},
        "Choosing epsilon: look for the bend",
        "Points, sorted",
        "Distance",
        height=330,
    )
    fig.add_hline(y=eps, line_dash="dot", annotation_text="your epsilon")
    labs.show(fig, "kdistance")
else:
    ks = list(range(2, 11))
    inertia, sil = [], []
    for q in ks:
        lab = (
            KMeansScratch(q, init, seed=seed).fit(X).labels_
            if algorithm == "K-Means"
            else AgglomerativeClustering(q, linkage=linkage, metric=metric).fit_predict(X)
        )
        inertia.append(sum(((X[lab == j] - X[lab == j].mean(axis=0)) ** 2).sum() for j in set(lab)))
        sil.append(silhouette(X, lab) or 0)
    left, right = st.columns(2)
    for col, values, title, y in (
        (left, inertia, "Elbow curve: where does it bend?", "Total squared distance to cluster means"),
        (right, sil, "Silhouette score: where is the peak?", "Silhouette"),
    ):
        fig = labs.lines({"score": values}, title, "Number of clusters", y, xs=ks, height=330)
        fig.add_vline(x=k, line_dash="dot", annotation_text="your k")
        with col:
            labs.show(fig, title)

if raw is not None:
    st.subheader("Who is in each group?")
    profile = (
        raw.assign(cluster=np.where(found == -1, "noise", found.astype(str)))
        .groupby("cluster")[["visits_per_year", "avg_basket_npr", "recency_days", "online_share", "age"]]
        .median()
    )
    profile.insert(0, "shoppers", pd.Series(np.where(found == -1, "noise", found.astype(str))).value_counts())
    st.dataframe(profile.style.format("{:.1f}"), width="stretch")
    st.caption("Medians. Only visits and basket size were used to form the groups. This data is synthetic.")
with st.expander("Show the hidden groups"):
    labs.show(scatter(np.asarray(truth), "The groups that generated the data"), "truth")
