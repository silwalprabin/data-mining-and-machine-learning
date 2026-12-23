"""Dimensionality reduction lab. Run alone:  streamlit run interactive-labs/dimensionality-reduction/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dmml import labs
from dmml.synthetic import gene_expression
from dmml.viz import PALETTE

DIGITS = "Handwritten digits, 64 pixels (real)"
labs.page("Dimensionality reduction lab", "Week 9", "keep as few dimensions as you can without losing what matters.")
labs.things_to_try(
    [
        "*Digits*: how many components keep 90% of the variance? Can you still read the rebuilt digits?",
        "Compare that number with where classification accuracy stops improving. Are they the same?",
        "*Gene expression*: the first component explains most of the variance. Does it separate the tissue types?",
        "t-SNE: compare perplexity 5, 30 and 100, then change the seed. What stays the same, and what does not?",
    ]
)
side = st.sidebar
source = side.selectbox(
    "Dataset",
    [DIGITS, "Breast cancer, 30 features (real)", "Wine, 13 features (real)", "Gene expression, 1,000 genes (synthetic)"],
)
scale = side.toggle("Standardize the features", source != DIGITS, key=f"scale{source}")
seed = side.number_input("Random seed", 0, 999, 1)


@st.cache_data
def table(source):
    if source.startswith("Gene"):
        df = gene_expression()
        return (
            df.drop(columns="tissue").to_numpy(),
            df["tissue"].astype("category").cat.codes.to_numpy(),
            ["Type A", "Type B", "Type C"],
        )
    d = load_digits() if source == DIGITS else load_wine() if source.startswith("Wine") else load_breast_cancer()
    return d.data, d.target, [str(t) for t in d.target_names]


X, y, classes = table(source)
Z = StandardScaler().fit_transform(X) if scale else X - X.mean(axis=0)
limit = min(X.shape[1], X.shape[0] - 1, 60)
k = side.slider("PCA components to keep", 1, limit, min(10, limit), key=f"k{limit}")


@st.cache_data
def full_pca(source, scale):
    p = PCA(limit, random_state=0).fit(Z)
    return p.explained_variance_ratio_, p.components_, p.transform(Z)


ratio, components, scores = full_pca(source, scale)
total = np.cumsum(ratio)
cells = st.columns(4)
cells[0].metric("Original features", X.shape[1])
cells[1].metric("Components kept", k)
cells[2].metric("Variance kept", f"{total[k - 1]:.1%}")
cells[3].metric("Size after reduction", f"{k / X.shape[1]:.0%}", help="Numbers stored for each row, compared with the original")


def groups(P, title, axes):
    fig = go.Figure()
    for c, name in enumerate(classes):
        pts, style = (
            P[y == c],
            dict(color=PALETTE[c % 8], size=3 if P.shape[1] == 3 else 6, symbol="circle" if c < 8 else "diamond"),
        )
        if P.shape[1] == 3:
            fig.add_scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", name=name, marker=style)
        else:
            fig.add_scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", name=name, marker=style)
    return labs.layout(fig, title, *axes, height=500)


one, two, three, four = st.tabs(["Explained variance", "PCA map", "t-SNE map", "Effect on classification"])
with one:
    fig = go.Figure()
    fig.add_bar(x=np.arange(1, limit + 1), y=ratio, name="each component")
    fig.add_scatter(x=np.arange(1, limit + 1), y=total, name="running total", mode="lines+markers", line=dict(color=PALETTE[1]))
    fig.add_vline(x=k + 0.5, line_dash="dot", annotation_text="kept")
    labs.show(labs.layout(fig, "How much variance each component explains", "Component", "Share of variance"), "variance")
    if total[-1] >= 0.9:
        st.caption(f"{int(np.argmax(total >= 0.9)) + 1} components are enough for 90% of the variance.")
    if source == DIGITS:
        st.markdown("**Original digits (top) and digits rebuilt from the components you kept (bottom)**")
        pick = np.random.default_rng(seed).choice(len(X), 10, replace=False)
        rebuilt = scores[pick, :k] @ components[:k]
        if scale:
            rebuilt = rebuilt * np.where(X.std(axis=0) > 0, X.std(axis=0), 1)
        rebuilt = rebuilt + X.mean(axis=0)
        image = np.vstack([np.hstack([np.pad(a[i].reshape(8, 8), 1) for i in range(10)]) for a in (X[pick], rebuilt)])
        fig = go.Figure(go.Heatmap(z=image, colorscale="Greys", showscale=False, hoverinfo="skip"))
        fig.update_yaxes(autorange="reversed", visible=False, scaleanchor="x")
        fig.update_xaxes(visible=False)
        labs.show(labs.layout(fig, "", height=260), "digits")
with two:
    if limit >= 3 and st.toggle("Show three dimensions", False):
        labs.show(groups(scores[:, :3], "First three principal components", ()), "pca3")
    else:
        a = st.selectbox("Horizontal component", range(1, min(limit, 10) + 1), 0)
        b = st.selectbox("Vertical component", range(1, min(limit, 10) + 1), 1)
        labs.show(
            groups(
                scores[:, [a - 1, b - 1]],
                "Rows drawn on two principal components",
                (f"Component {a} ({ratio[a - 1]:.1%})", f"Component {b} ({ratio[b - 1]:.1%})"),
            ),
            "pca2",
        )
    st.caption("PCA never saw the colours. They are added afterwards.")
with three:
    perplexity = st.slider("Perplexity (roughly, how many neighbours matter)", 2, 100, 30)
    rows = st.slider("Rows to draw", 100, min(1200, len(X)), min(500, len(X)), 20)
    start = st.radio("Starting positions", ["pca", "random"], horizontal=True)

    @st.cache_data(show_spinner="Running t-SNE", max_entries=30)
    def tsne(source, scale, k, perplexity, rows, start, seed):
        pick = np.random.default_rng(seed).choice(len(X), rows, replace=False)
        base = scores[pick, : max(k, 2)]
        return pick, TSNE(
            2, perplexity=min(perplexity, (rows - 1) / 3), init=start, random_state=seed, max_iter=500
        ).fit_transform(base)

    pick, P = tsne(source, scale, k, perplexity, rows, start, seed)
    keep, y = y, y[pick]
    labs.show(groups(P, "t-SNE of the PCA components you kept", ("", "")), "tsne")
    y = keep
    st.warning(
        "On a t-SNE map, the size of a group and the distance between groups mean little. Read only who sits next to whom."
    )
with four:
    name = st.radio("Classifier", ["K-nearest neighbours", "Logistic regression"], horizontal=True)

    @st.cache_data(show_spinner="Cross-validating", max_entries=60)
    def accuracy(source, scale, name, parts):
        clf = KNeighborsClassifier(5) if name.startswith("K") else LogisticRegression(max_iter=300)
        steps = ([StandardScaler()] if scale else []) + ([PCA(parts, random_state=0)] if parts else [])
        if name.startswith("L"):
            steps.append(StandardScaler())  # keeps the solver quick
        return cross_val_score(make_pipeline(*steps, clf), X, y, cv=3).mean()

    ks = sorted({v for v in (1, 2, 3, 5, 8, 12, 20, 30, 45) if v <= limit} | {k})
    curve = [accuracy(source, scale, name, q) for q in ks]
    everything = accuracy(source, scale, name, None)
    fig = labs.lines(
        {"after PCA": curve}, "Accuracy against components kept (3-fold cross-validation)", "Components", "Accuracy", xs=ks
    )
    fig.add_hline(y=everything, line_dash="dot", annotation_text=f"all {X.shape[1]} features")
    fig.add_vline(x=k, line_dash="dot", annotation_text="yours")
    labs.show(fig, "effect")
    a, b = st.columns(2)
    a.metric(
        f"Accuracy with {k} components",
        f"{curve[ks.index(k)]:.3f}",
        f"{curve[ks.index(k)] - everything:+.3f} against all features",
    )
    b.metric("Accuracy with all features", f"{everything:.3f}")
    st.caption("PCA is fitted inside each fold, so the test rows never influence it.")
