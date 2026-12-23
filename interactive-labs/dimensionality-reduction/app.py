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

DIGITS, CANCER = "Handwritten digits, 64 pixels (real)", "Breast cancer, 30 features (real)"
WINE, GENES = "Wine, 13 features (real)", "Gene expression, 1,000 genes (synthetic)"
SHORT = {DIGITS: "digits", CANCER: "cancer", WINE: "wine", GENES: "genes"}  # each has its own limits, so its own controls
TABS = ["Explained variance", "PCA map", "t-SNE map", "Effect on classification"]
labs.page("Dimensionality reduction lab", "Week 9", "keep as few dimensions as you can without losing what matters.")
DEFAULTS = dict(
    source=DIGITS, seed=1, tab=TABS[0], scale_digits=False, scale_cancer=True, scale_wine=True, scale_genes=True,
    k_digits=10, k_cancer=10, k_wine=10, k_genes=10, cube=False, across=1, up=2, perplexity=30, start="pca",
    rows_digits=500, rows_cancer=500, rows_wine=178, rows_genes=180, classifier="K-nearest neighbours",
)  # fmt: skip
CASES = [
    labs.Case(
        title="Start here: fewer numbers",
        idea="A photo can be made smaller and still be recognised. **Dimensionality reduction** does this with data: fewer columns, almost the same story.",
        data_in="1,797 small pictures of handwritten digits. Each has 64 pixels, so each row has **64 numbers**.",
        process="**PCA** finds the directions in which the pictures differ most, called **components**, and keeps only the first 10.",
        output="Each picture is now described by **10 numbers** instead of 64. That is 16% of the size, with about 74% of the variance (the differences) kept.",
        look="The two rows of digits below the chart: originals on top, rebuilt from 10 numbers underneath. They are blurred, but can you still read them?",
        practice="Use PCA to speed up a model, to remove noise or to draw data. Do not use it if you must explain every original column.",
        then="move **PCA components to keep** to 30. The digits become sharp again.",
        settings=dict(k_digits=10),
    ),
    labs.Case(
        title="How many components are enough?",
        idea="The first component carries the most information, the second a little less, and so on. After a while, each new one adds almost nothing.",
        data_in="The same digits, 64 numbers each.",
        process="Add up the variance of the components, one after another, until the total passes **90%**.",
        output="**21 components** are enough. Two thirds of the numbers can go.",
        look="The orange line (the running total). It climbs steeply and then flattens. The flat part is mostly small detail and noise.",
        practice="90% or 95% is a common rule of thumb, not a law. If you have a goal such as classification, let the final score decide.",
        then="open the tab **Effect on classification**. Accuracy with 21 components is almost the same as with all 64 pixels.",
        settings=dict(k_digits=21),
    ),
    labs.Case(
        title="Squeezed too hard",
        idea="You can also throw away too much. If the picture becomes too small, a 3 and an 8 look the same.",
        data_in="The same digits.",
        process="Keep only **2** components, then let a classifier guess the digit. Test it with cross-validation.",
        output="Accuracy falls to about 59%, compared with about 96% for all 64 pixels.",
        look="The blue curve climbs very fast at first and is nearly flat after about 20 components. The best trade-off is where it **starts to flatten**.",
        practice="Fit PCA on the training part only, inside each fold (this lab does). Otherwise the test data leaks into the model.",
        then="move **PCA components to keep** to 12 and compare the accuracy.",
        settings=dict(k_digits=2, tab=TABS[3]),
    ),
    labs.Case(
        title="Forgot to scale? PCA is fooled",
        idea="PCA looks for the biggest differences. A column measured in large units wins **just because its numbers are big**, not because it is important.",
        data_in="178 wines with 13 measurements. One of them, *proline*, runs into the hundreds and thousands. **Scaling is switched off.**",
        process="PCA on the raw numbers.",
        output="The first component has more than 99% of the variance. It looks like a perfect result.",
        look="One giant bar and nothing else. That component is almost only proline. The other 12 measurements are ignored.",
        practice="Standardize before PCA whenever the columns have different units. Leave it out only if all columns share one unit, like pixels.",
        then="switch **Standardize the features** on. The variance is now shared between many components, which is the honest picture.",
        settings=dict(source=WINE, scale_wine=False, k_wine=2),
    ),
    labs.Case(
        title="Draw 13 columns on flat paper",
        idea="Nobody can draw a chart with 13 axes. PCA gives you the **best flat view**, like choosing the best angle for a photo of a building.",
        data_in="178 wines from 3 grape types, 13 measurements each, standardized.",
        process="Keep the first 2 components and use them as the two axes.",
        output="A map with one dot for each wine. PCA never saw the grape types. The colours were added afterwards.",
        look="The three types form three groups, although PCA was never told about them. So the measurements really do describe the grape.",
        practice="Draw this map early in every project. It shows groups, outliers and mistakes. Write the % of variance on the axes: here only about 55% is shown.",
        then="set **Horizontal component** to 3. Two of the three groups now overlap. Later components usually make a poorer map.",
        settings=dict(source=WINE, k_wine=2, tab=TABS[1]),
    ),
    labs.Case(
        title="Biggest is not most useful",
        idea="PCA keeps what **varies** most. It does not know what you care about. The largest difference in your data may be something boring.",
        data_in="180 tissue samples (synthetic) with **1,000 genes** each, from 3 tissue types.",
        process="PCA. Then draw the samples on components 1 and 2.",
        output="Component 1 explains about 33% of all variance. Component 2 explains only about 1%.",
        look="From left to right (the big component 1), the colours are **mixed**: it only shows a difference between laboratory batches. From bottom to top (the tiny component 2), the tissue types **separate**.",
        practice="Do not keep component 1 and stop. Colour the map by things you know, such as date, machine or place, to find out what a component means.",
        then="set **Horizontal component** to 3. Two tiny components together separate the three types almost perfectly.",
        settings=dict(source=GENES, k_genes=3, tab=TABS[1]),
    ),
    labs.Case(
        title="Less can be more",
        idea="More columns are not always better. With 1,000 columns and 180 rows, most columns are just noise, and noise confuses the model. This is the **curse of dimensionality**.",
        data_in="The same 180 samples with 1,000 genes.",
        process="Keep 3 components, then classify with k-nearest neighbours. Compare with using all 1,000 genes.",
        output="About 89% right with **3 numbers**, and about 77% with all **1,000**.",
        look="The curve rises, has its best point at a few components, and then sinks **below** its best as useless components are added.",
        practice="If you have more columns than rows, reduce them before you use a model based on distance.",
        then="move **PCA components to keep** to 60. Most of the extra components carry noise, and accuracy drops.",
        settings=dict(source=GENES, k_genes=3, tab=TABS[3]),
    ),
    labs.Case(
        title="A map of neighbours: t-SNE",
        idea="PCA is like a photo: one fixed angle. **t-SNE** redraws the data so that **neighbours stay neighbours**. It can unfold shapes that PCA leaves on top of each other.",
        data_in="500 of the handwritten digits, each described by 30 components.",
        process="Move the dots around until points that were close in the original data are also close on the map. **Perplexity** (30) is roughly how many neighbours count.",
        output="A flat map on which most digits have their own island.",
        look="Compare it with the tab *PCA map*, where the digits overlap much more. Which islands still touch? Do those digits also look alike on paper?",
        practice="Use t-SNE to **look** at data, not to prepare it for a model. It has no formula for placing new points.",
        then="change **Starting positions** to *random*. The islands move to other places, but the same digits stay together.",
        settings=dict(k_digits=30, tab=TABS[2]),
    ),
    labs.Case(
        title="Do not believe every island",
        idea="t-SNE always draws something nice, **even when it is wrong**. With a bad setting, it invents groups that do not exist.",
        data_in="The same 500 digits.",
        process="The same t-SNE, but with a perplexity of **2**: each dot looks at only about two neighbours.",
        output="Many tiny crumbs in place of about ten islands.",
        look="One digit is broken into many pieces. The gaps between them mean **nothing**, and neither do the sizes.",
        practice="Try several perplexities (5 to 50) and several seeds. Believe only what appears in every map.",
        then="move **Perplexity** to 30. The crumbs join into real groups.",
        settings=dict(k_digits=30, tab=TABS[2], perplexity=2),
    ),
]
labs.things_to_try("reduction", DEFAULTS, CASES)
side = st.sidebar
source = side.selectbox("Dataset", list(SHORT), key="reduction_source")
short = SHORT[source]
scale = side.toggle("Standardize the features", key=f"reduction_scale_{short}")
seed = side.number_input("Random seed", 0, 999, key="reduction_seed")


@st.cache_data
def table(source):
    if source == GENES:
        df = gene_expression()
        return (
            df.drop(columns="tissue").to_numpy(),
            df["tissue"].astype("category").cat.codes.to_numpy(),
            ["Type A", "Type B", "Type C"],
        )
    d = load_digits() if source == DIGITS else load_wine() if source == WINE else load_breast_cancer()
    return d.data, d.target, [str(t) for t in d.target_names]


X, y, classes = table(source)
Z = StandardScaler().fit_transform(X) if scale else X - X.mean(axis=0)
limit = min(X.shape[1], X.shape[0] - 1, 60)
k = side.slider("PCA components to keep", 1, limit, key=f"reduction_k_{short}")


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


one, two, three, four = labs.tabs("reduction", TABS)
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
    if limit >= 3 and st.toggle("Show three dimensions", key="reduction_cube"):
        labs.show(groups(scores[:, :3], "First three principal components", ()), "pca3")
    else:
        a = st.selectbox("Horizontal component", range(1, min(limit, 10) + 1), key="reduction_across")
        b = st.selectbox("Vertical component", range(1, min(limit, 10) + 1), key="reduction_up")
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
    perplexity = st.slider("Perplexity (roughly, how many neighbours matter)", 2, 100, key="reduction_perplexity")
    rows = st.slider("Rows to draw", 100, min(1200, len(X)), step=20, key=f"reduction_rows_{short}")
    start = st.radio("Starting positions", ["pca", "random"], horizontal=True, key="reduction_start")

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
    name = st.radio("Classifier", ["K-nearest neighbours", "Logistic regression"], horizontal=True, key="reduction_classifier")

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
