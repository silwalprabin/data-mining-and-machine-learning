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
DEFAULTS = dict(
    source="Four round groups", n=300, seed=1, spread_groups=1.0, spread_moons=0.06, spread_circles=0.05,
    algorithm="K-Means", k=4, init="k-means++", linkage="ward", metric="euclidean", eps=0.3, smallest=5, round="last",
)  # fmt: skip
CASES = [
    labs.Case(
        title="Start here: groups, no answers",
        idea="**Clustering** puts similar things together. Nobody tells the computer what the groups are or what they mean, so this is called **unsupervised learning**.",
        data_in="300 points with two features and **no labels**. The grey chart on the left is all that the algorithm sees.",
        process="**K-Means** with k = 4: place 4 centres, give each point to its nearest centre, move each centre to the middle of its points, and repeat.",
        output="A cluster number for each point, and 4 centres (the big stars). The numbers are only names. Cluster 3 is not *better* than cluster 1.",
        look="The **silhouette score** is about 0.7. It runs from -1 to 1, and higher means tight groups that are far apart.",
        practice="Standardize the features first, because clustering is based on distance. Then ask someone who knows the subject if the groups make sense.",
        then="raise **Spread** to 2.5. The groups overlap and the silhouette falls. Clustering works well only when there really are groups.",
        settings={},
    ),
    labs.Case(
        title="Watch K-Means, round by round",
        idea="K-Means starts with a poor guess and improves it. Each round has two simple steps: **join** the nearest centre, then **move** the centre to the middle.",
        data_in="300 points in 4 loose groups. The 4 starting centres are points picked at random.",
        process="Repeat *join* and *move* until the centres stop moving. Here that takes about 14 rounds.",
        output="You are looking at **round 1**. The centres are still in poor places, and so are the borders.",
        look="Drag the slider **Round of K-Means to show** slowly to the right. The stars walk towards the middle of the groups and then stop.",
        practice="Set a maximum number of rounds, but check that the algorithm really settled before it reached the maximum.",
        then="change **Starting centroids** to *k-means++*, which spreads out the first centres. Are fewer rounds needed?",
        settings=dict(init="random", spread_groups=1.5, seed=12, round="first"),
    ),
    labs.Case(
        title="How many groups? Choosing k",
        idea="K-Means always gives you the number of groups you ask for, **even if it is wrong**. You have to find a sensible k yourself.",
        data_in="The 300 points of case 1, which really come from 4 groups.",
        process="Ask for **8** groups. The lab also tries every k from 2 to 10 and draws two charts to help you.",
        output="8 clusters. Real groups have been cut in half.",
        look="The two charts at the bottom. The **elbow curve** bends at 4 and the **silhouette** has its peak at 4. Both say that 8 is too many.",
        practice="Use both charts, and then common sense: can you describe each group and do something different for it? If not, use fewer groups.",
        then="move **Number of clusters (k)** to 4 and compare the silhouette score.",
        settings=dict(k=8),
    ),
    labs.Case(
        title="An unlucky start",
        idea="K-Means only improves its first guess. If the first centres are badly placed, it can get **stuck** in a poor answer and never notice.",
        data_in="300 points in 4 clear groups.",
        process="Pick 4 random points as the first centres. Here, two of them fall in the same group.",
        output="One real group is cut in two, and two other groups are joined into one.",
        look="K-Means has finished, yet the answer is plainly wrong. The silhouette is about 0.5, but about 0.7 is possible.",
        practice="Use **k-means++** and run K-Means several times (*n_init* in scikit-learn). Keep the run with the smallest total distance.",
        then="change **Starting centroids** to *k-means++*. The same data is now grouped correctly.",
        settings=dict(init="random", seed=7),
    ),
    labs.Case(
        title="The wrong tool: K-Means on moons",
        idea="K-Means thinks that every group is a **round ball** around a centre. If the groups have another shape, it cuts them in the wrong place.",
        data_in="300 points in two moon shapes. Your eye sees the two groups at once.",
        process="K-Means with k = 2. Each point joins the nearest centre, so the border is always a straight line.",
        output="Two clusters, each with a piece of both moons.",
        look="The *match with the hidden groups* is only about 0.4 (1 is perfect). But the silhouette (about 0.5) does not look bad, so **a score can fool you**.",
        practice="Always plot the clusters. No single number can replace looking at them.",
        then="raise **Number of clusters (k)** to 8. The moons are cut into more pieces, but never into two whole moons.",
        settings=dict(source="Two moons", k=2),
    ),
    labs.Case(
        title="Follow the crowd: DBSCAN",
        idea="**DBSCAN** has no centres. It walks from neighbour to neighbour, like a rumour in a crowd. A group is any place where points are **close together**, whatever its shape.",
        data_in="The two moons. You do **not** say how many groups you expect.",
        process="Two settings. **Epsilon** is how far a neighbour may be (0.30). **Minimum samples** is how many neighbours make a crowd (5).",
        output="2 clusters that follow the moons, and one lonely point marked as noise.",
        look="The match is now about 0.99. K-Means could not do this in case 5.",
        practice="Find epsilon with the *look for the bend* chart: choose the distance where the curve starts to rise steeply.",
        then="lower **Epsilon** to 0.10. The crowd breaks into many tiny groups, and over 100 points become noise.",
        settings=dict(source="Two moons", algorithm="DBSCAN", eps=0.3),
    ),
    labs.Case(
        title="Find the odd ones out",
        idea="Points that belong to no group are often the **most interesting** ones: a strange payment, a broken sensor, a typing mistake. These are called **outliers**.",
        data_in="300 points in 4 groups. A few points lie far from the rest.",
        process="DBSCAN marks a point as **noise** if it is not near any crowd.",
        output="4 clusters, and about 7 noise points drawn as grey crosses.",
        look="The grey crosses at the edges. K-Means has no such answer: it forces every point into a group.",
        practice="Do not delete outliers without checking them. Find out if each one is an error or an important rare case.",
        then="raise **Minimum samples** to 15. DBSCAN becomes stricter, and more points at the edges count as noise.",
        settings=dict(algorithm="DBSCAN", eps=0.3),
    ),
    labs.Case(
        title="One setting does not fit all",
        idea="DBSCAN uses the same epsilon everywhere. If one group is packed tightly and another is thinly spread, **no single value suits both**.",
        data_in="300 points: one tight group, one medium group and one loose group.",
        process="DBSCAN with a small epsilon (0.10), which is right for the tight group.",
        output="The tight group is found. The loose groups fall apart into bits and noise.",
        look="More than 100 points are called noise, although they belong to real groups.",
        practice="Every algorithm has a weak spot. Try two different kinds and compare. *HDBSCAN* is made for groups of uneven density.",
        then="raise **Epsilon** to 0.50. Now the noise is gone, but two different groups have melted into one.",
        settings=dict(source="Uneven density", algorithm="DBSCAN", eps=0.1),
    ),
    labs.Case(
        title="A family tree: hierarchical",
        idea="**Hierarchical clustering** starts with every point alone and keeps joining the two closest groups, like building a family tree from the bottom up.",
        data_in="300 points: a small ring inside a big ring.",
        process="Join the two closest groups again and again until 2 are left. **Single linkage** measures the distance between the two nearest members.",
        output="2 clusters: the inner ring and the outer ring.",
        look="A perfect match of 1.0. Single linkage follows chains of points, so it can find rings.",
        practice="Linkage matters more than anything else here. *Ward* suits round groups. *Single* suits chains, but a few stray points can join two groups by accident.",
        then="change **Linkage** to *ward*. It looks for round groups and cuts both rings in half.",
        settings=dict(source="Circles", algorithm="Agglomerative (hierarchical)", k=2, linkage="single"),
    ),
    labs.Case(
        title="Real use: know your shoppers",
        idea="Shops use clustering for **customer segmentation**. You cannot talk to 600 people one by one, but you can plan for 4 kinds of people.",
        data_in="600 shoppers (synthetic): visits per year and average basket. We take the **log** first, so that a few very big spenders do not decide everything.",
        process="Standardize both features and run K-Means with k = 4.",
        output="4 groups, and the table *Who is in each group?* with the middle value of each feature.",
        look="Read the table and give each group a name. For example, about 94 visits a year and small baskets could be the *daily neighbourhood shopper*.",
        practice="A cluster is useful only if somebody can act on it. Describe groups with features that were **not** used to build them, such as age.",
        then="lower **Number of clusters (k)** to 3. Which two groups were joined? Would the shop manager mind?",
        settings=dict(source="Nepal retail shoppers (synthetic)", n=600, k=4),
    ),
]
labs.things_to_try("clustering", DEFAULTS, CASES)
side = st.sidebar
side.header("Data")
source = side.selectbox(
    "Dataset",
    ["Four round groups", "Two moons", "Circles", "Uneven density", "Nepal retail shoppers (synthetic)"],
    key="clustering_source",
)
n = side.slider("Number of points", 60, 800, step=20, key="clustering_n")
seed = side.number_input("Random seed", 0, 999, key="clustering_seed")
raw, labels_x = None, ("x1", "x2")
if source == "Four round groups":
    X, truth = make_blobs(
        n,
        centers=[[-4, -3], [-3, 4], [3, 3.5], [4, -3]],
        cluster_std=side.slider("Spread", 0.3, 2.5, step=0.1, key="clustering_spread_groups"),
        random_state=seed,
    )
elif source == "Two moons":
    X, truth = make_moons(n, noise=side.slider("Spread", 0.0, 0.25, step=0.01, key="clustering_spread_moons"), random_state=seed)
elif source == "Circles":
    X, truth = make_circles(
        n, noise=side.slider("Spread", 0.0, 0.2, step=0.01, key="clustering_spread_circles"), factor=0.4, random_state=seed
    )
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
algorithm = side.selectbox("Algorithm", ["K-Means", "Agglomerative (hierarchical)", "DBSCAN"], key="clustering_algorithm")
steps = None
if algorithm == "K-Means":
    k = side.slider("Number of clusters (k)", 2, 10, key="clustering_k")
    init = side.radio("Starting centroids", ["k-means++", "random"], horizontal=True, key="clustering_init")
    model = KMeansScratch(k, init, seed=seed).fit(X)
    steps = model.steps_
    found = model.labels_
    side.caption("K-Means uses Euclidean distance. The mean is not the right centre for other distances.")
elif algorithm.startswith("Agglomerative"):
    k = side.slider("Number of clusters (k)", 2, 10, key="clustering_k")
    linkage = side.selectbox("Linkage", ["ward", "average", "complete", "single"], key="clustering_linkage")
    metric = (
        "euclidean"
        if linkage == "ward"
        else side.selectbox("Distance metric", ["euclidean", "manhattan"], key="clustering_metric")
    )
    if linkage == "ward":
        side.caption("Ward linkage works only with Euclidean distance. Choose another linkage to change it.")
    found = AgglomerativeClustering(k, linkage=linkage, metric=metric).fit_predict(X)
else:
    eps = side.slider("Epsilon (neighbourhood radius)", 0.05, 1.5, step=0.05, key="clustering_eps")
    smallest = side.slider("Minimum samples", 2, 30, key="clustering_smallest")
    metric = side.selectbox("Distance metric", ["euclidean", "manhattan"], key="clustering_metric")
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
    step = 1
    if len(steps) > 1:
        # The number of rounds is known only now, so a case can ask for the first or the last one.
        # A new key after every case makes the slider start from there again.
        start = 1 if st.session_state["clustering_round"] == "first" else len(steps)
        clicks = st.session_state.get("clustering_clicks", 0)
        step = st.slider("Round of K-Means to show", 1, len(steps), start, key=f"clustering_step{clicks}")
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
