"""Association rules lab. Run alone:  streamlit run interactive-labs/association-rules/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import time

import networkx as nx
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dmml import labs
from dmml.datasets import baskets
from dmml.scratch import apriori, association_rules, fp_growth
from dmml.viz import PALETTE

TINY = [
    ["Rice", "Lentils", "Oil"],
    ["Rice", "Lentils"],
    ["Rice", "Tea"],
    ["Tea", "Sugar", "Milk"],
    ["Tea", "Sugar"],
    ["Rice", "Lentils", "Oil", "Tea"],
]
NEPAL, REAL, SMALL = "Nepal supermarket (synthetic)", "Groceries, Germany (real, downloads once)", "Six receipts (check by hand)"

labs.page(
    "Association rules lab",
    "Week 7",
    "find rules that are frequent enough to matter, reliable enough to use, and not just coincidence.",
)
labs.things_to_try(
    [
        "Open *Six receipts* and work out the support, confidence and lift of one rule by hand. Check it in the table.",
        "*Nepal supermarket*: seven shopping habits were planted in this data. How many can you find?",
        "Set minimum lift to 0 and look for rules with high confidence but lift near 1. Why are they useless?",
        "Lower the support step by step. Watch the number of itemsets and the time for Apriori and FP-Growth.",
    ]
)
side = st.sidebar
source = side.selectbox("Transactions", [NEPAL, REAL, SMALL])


@st.cache_data(show_spinner="Loading receipts")
def receipts(source):
    return TINY if source == SMALL else baskets("nepal_baskets" if source == NEPAL else "groceries")


try:
    data = receipts(source)
except RuntimeError as err:
    st.error(str(err))
    st.stop()
if source != SMALL:
    data = data[: side.slider("Number of receipts to use", 200, len(data), min(3000, len(data)), 100)]
algorithm = side.radio("Algorithm", ["Apriori", "FP-Growth"], horizontal=True)
low, start = (0.15, 0.3) if source == SMALL else (0.01, 0.05 if source == NEPAL else 0.02)
support = side.slider(
    "Minimum support", low, 0.6 if source == SMALL else 0.2, start, 0.05 if source == SMALL else 0.005, format="%.3f"
)
confidence = side.slider("Minimum confidence", 0.05, 1.0, 0.5 if source != REAL else 0.3, 0.05)
lift = side.slider("Minimum lift", 0.0, 6.0, 1.1, 0.1)


@st.cache_data(show_spinner="Mining", max_entries=60)
def mine(source, rows, algorithm, support):
    trace = [] if algorithm == "Apriori" else None
    start = time.perf_counter()
    found = apriori(data, support, trace) if algorithm == "Apriori" else fp_growth(data, support)
    return found, time.perf_counter() - start, trace


frequent, seconds, trace = mine(source, len(data), algorithm, support)
rules = association_rules(frequent, confidence, lift)
cells = st.columns(4)
cells[0].metric("Receipts", len(data))
cells[1].metric("Frequent itemsets", len(frequent))
cells[2].metric("Rules", len(rules))
cells[3].metric(
    f"{algorithm} time", f"{seconds * 1000:.0f} ms", help="Both algorithms always find the same itemsets. Only the work differs."
)
st.caption(f"An itemset must appear on at least {int(np.ceil(support * len(data) - 1e-9))} receipts.")

rows = [
    {"itemset": ", ".join(sorted(s)), "size": len(s), "support": v, "receipts": round(v * len(data))} for s, v in frequent.items()
]
rows.sort(key=lambda r: (-r["support"], r["itemset"]))
left, right = st.columns([2, 3])
with left:
    st.subheader("Frequent itemsets")
    st.dataframe(rows, width="stretch", height=380, column_config={"support": st.column_config.NumberColumn(format="%.3f")})
with right:
    st.subheader("Rules, strongest lift first")
    if len(rules):
        st.dataframe(
            rules.style.format("{:.3f}", subset=["support", "confidence", "lift", "leverage"]), width="stretch", height=380
        )
    else:
        st.info("No rule passes these limits. Lower the confidence, the lift or the support.")
if trace:
    st.markdown("**How Apriori worked:** candidates counted and kept at each size. Pruning is what keeps these numbers small.")
    st.dataframe(trace, width="stretch")
else:
    st.caption("FP-Growth counts no candidates. It packs the receipts into a tree and mines the tree.")

if len(rules):
    left, right = st.columns(2)
    fig = go.Figure(
        go.Scatter(
            x=rules["support"], y=rules["confidence"], mode="markers", hovertext=rules["if"] + " → " + rules["then"],
            marker=dict(size=11, color=rules["lift"], colorscale="Viridis", colorbar=dict(title="Lift", thickness=12), line=dict(color="white", width=0.5)),
        )
    )  # fmt: skip
    with left:
        labs.show(labs.layout(fig, "Every dot is a rule. Point at it to read it", "Support", "Confidence", height=480), "scatter")
    g = nx.Graph()
    for r in rules.itertuples(index=False):
        for a in r[0].split(", "):
            for b in r[1].split(", "):
                g.add_edge(a, b, lift=max(r.lift, g.get_edge_data(a, b, {"lift": 0})["lift"]))
    pos = nx.spring_layout(g, seed=3, k=1.4 / np.sqrt(len(g)), iterations=80)
    single = {next(iter(s)): v for s, v in frequent.items() if len(s) == 1}
    fig = go.Figure()
    top = max(d["lift"] for _, _, d in g.edges(data=True))
    for a, b, d in g.edges(data=True):
        fig.add_scatter(
            x=[pos[a][0], pos[b][0]],
            y=[pos[a][1], pos[b][1]],
            mode="lines",
            hoverinfo="skip",
            showlegend=False,
            line=dict(color="grey", width=0.5 + 4 * d["lift"] / top),
        )
    fig.add_scatter(
        x=[pos[i][0] for i in g],
        y=[pos[i][1] for i in g],
        mode="markers+text",
        text=list(g),
        textposition="top center",
        showlegend=False,
        marker=dict(color=PALETTE[0], size=[10 + 80 * single[i] for i in g], line=dict(color="white", width=1)),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    with right:
        labs.show(labs.layout(fig, "Products joined by a rule. Thicker line, higher lift", height=480), "network")
st.caption("A rule says that items sell together. It does not say that promoting one will sell the other.")
