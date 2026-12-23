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
SHORT = {NEPAL: "nepal", REAL: "real", SMALL: "small"}  # each source has its own limits, so its own controls

labs.page(
    "Association rules lab",
    "Week 7",
    "find rules that are frequent enough to matter, reliable enough to use, and not just coincidence.",
)
DEFAULTS = dict(
    source=NEPAL, rows_nepal=3000, rows_real=3000, algorithm="Apriori",
    support_nepal=0.05, support_real=0.02, support_small=0.3,
    confidence_nepal=0.5, confidence_real=0.3, confidence_small=0.5, lift=1.1,
)  # fmt: skip
CASES = [
    labs.Case(
        title="Start here: a rule by hand",
        idea="**Association rules** find things that are bought together: *if lentils, then rice*. Nobody tells the computer what to look for, so this is unsupervised learning.",
        data_in="Only 6 receipts: (Rice, Lentils, Oil), (Rice, Lentils), (Rice, Tea), (Tea, Sugar, Milk), (Tea, Sugar) and (Rice, Lentils, Oil, Tea).",
        process="Count. Lentils and rice are together on 3 of 6 receipts. Lentils are on 3 receipts, and all 3 also have rice. Rice is on 4 of 6.",
        output="**Support** = 3/6 = 0.50. **Confidence** = 3/3 = 1.00. **Lift** = 1.00 ÷ (4/6) = 1.50.",
        look="Find *Lentils → Rice* in the rules table and check the three numbers. Lift 1.5 means: with lentils in the basket, rice is 1.5 times as likely as usual.",
        practice="Do one small example by hand before you trust a tool on thousands of rows.",
        then="raise **Minimum support** to 0.50. Only items and pairs on at least 3 receipts survive. Which ones are they?",
        settings=dict(source=SMALL),
    ),
    labs.Case(
        title="The confidence trap: use lift",
        idea="Half of the people who buy rice also buy tea. Is that a link? No! Tea is on 4 of 6 receipts anyway. Rice buyers buy tea **less** often than others do.",
        data_in="The same 6 receipts. We removed the lift limit, so weak rules are shown too.",
        process="**Lift** compares the confidence with how common the item is anyway: 0.50 ÷ 0.67 = 0.75.",
        output="A longer list of rules. The bad ones are at the bottom.",
        look="*Rice → Tea* at the end of the table: confidence 0.50, but lift **0.75**. Above 1 they attract each other, near 1 there is no link, and below 1 they avoid each other.",
        practice="Never report confidence alone. Popular items look connected to everything.",
        then="raise **Minimum lift** to 1.1. The misleading rules disappear.",
        settings=dict(source=SMALL, lift=0.0),
    ),
    labs.Case(
        title="Discover the shopping habits",
        idea="With thousands of receipts, nobody can see the habits by eye. A rule miner finds them in less than a second.",
        data_in="3,000 supermarket receipts (synthetic). We hid **7 shopping habits** in this data. Can the computer find them?",
        process="Keep items that appear together on at least 2% of the receipts, then keep rules with confidence of at least 0.35 and lift of at least 2.",
        output="About 146 rules. The network chart on the right joins the products that belong together.",
        look="Count the islands in the network (drag over one to zoom in and read the names): rice with lentils, vegetables, soap with shampoo, and more. One big island holds three habits, because Milk and Eggs belong to several.",
        practice="A chart of the rules is easier to read than a long table. Use it to choose the few rules worth discussing.",
        then="raise **Minimum confidence** to 0.50. Two of the smaller islands disappear, because those habits are weaker.",
        settings=dict(support_nepal=0.02, confidence_nepal=0.35, lift=2.0),
    ),
    labs.Case(
        title="Support too high: nothing to see",
        idea="**Support** is how often something appears. If you accept only very common things, you will find only what everybody already knows.",
        data_in="The same 3,000 supermarket receipts.",
        process="Keep only what appears on at least **20%** of receipts. That is 600 receipts.",
        output="3 single items (milk, rice and sugar) and **no rules at all**.",
        look="No *pair* of products is on 600 receipts. A rule needs at least two items, so there is nothing to build.",
        practice="Start high and lower the support step by step, until you have a list that a person can read.",
        then="lower **Minimum support** to 0.10, then to 0.05, and watch the first rules appear.",
        settings=dict(support_nepal=0.2),
    ),
    labs.Case(
        title="Support too low: too many rules",
        idea="If you accept rare things too, the number of combinations **explodes**. The useful rules are in there, but who will read them all?",
        data_in="The same 3,000 receipts.",
        process="Keep everything that appears on at least **1%** of receipts (30 receipts).",
        output="Nearly 200 itemsets and more than 130 rules.",
        look="The table *How Apriori worked*. There are only 24 products, but 276 pairs and 431 triples had to be counted. Real shops have thousands of products.",
        practice="A low support costs time and attention. Use it only when rare combinations matter, for example with expensive products.",
        then="raise **Minimum support** to 0.05. Fewer than 50 rules remain. Did you lose anything important?",
        settings=dict(support_nepal=0.01),
    ),
    labs.Case(
        title="Too few receipts: pure luck",
        idea="With little data, pure **chance** looks like a pattern. If two people happen to buy the same odd mix, the computer calls it a rule.",
        data_in="Only **200** receipts instead of 3,000.",
        process="Minimum support is 1%, which now means just **2 receipts**.",
        output="About 180 rules. Many have a confidence of 1.00 and a huge lift.",
        look="The first rule has a lift above 60. It looks amazing, but it comes from 2 receipts. Would you change your shop because of 2 customers?",
        practice="Look at the **number of receipts** behind a rule, not only the percentages. Then check the rule on new receipts from another month.",
        then="raise **Number of receipts to use** to 3000. Most of the amazing rules vanish. The ones that stay are real.",
        settings=dict(rows_nepal=200, support_nepal=0.01, confidence_nepal=0.8, lift=2.0),
    ),
    labs.Case(
        title="Real use: a list for the manager",
        idea="A manager can act on 10 rules, not on 100. Set all three limits together to keep only rules that are **frequent, reliable and surprising**.",
        data_in="All 3,000 receipts.",
        process="Support at least 5% (frequent), confidence at least 0.70 (reliable) and lift at least 2 (surprising).",
        output="About 15 strong rules.",
        look="*Potatoes, Tomatoes → Onions* is at the top. Ideas: put them side by side, or make sure onions never run out when potatoes are on sale.",
        practice="A rule says that things sell **together**. It does not say that one causes the other. Test an idea in one shop before you change them all.",
        then="raise **Minimum confidence** to 0.80. Only about 5 rules are left. Is that too strict?",
        settings=dict(support_nepal=0.05, confidence_nepal=0.7, lift=2.0),
    ),
    labs.Case(
        title="Same answer, faster: FP-Growth",
        idea="**Apriori** guesses combinations and checks each guess against all receipts. **FP-Growth** first folds the receipts into a compact tree and reads the answers from it.",
        data_in="The same 3,000 receipts and the same 1% support as in case 5.",
        process="FP-Growth reads the receipts only twice: once to count the items and once to build the tree. It guesses nothing.",
        output="**Exactly** the same itemsets and rules as Apriori.",
        look="Compare the *time* box with case 5. The itemsets and rules are identical, and only the work differs.",
        practice="Both are correct. Choose FP-Growth for big data or low support, and Apriori when you want to explain every step.",
        then="switch **Algorithm** back to *Apriori*. The numbers stay the same, but it usually needs longer.",
        settings=dict(support_nepal=0.01, algorithm="FP-Growth"),
    ),
]
labs.things_to_try("rules", DEFAULTS, CASES)
side = st.sidebar
source = side.selectbox("Transactions", [NEPAL, REAL, SMALL], key="rules_source")
short = SHORT[source]


@st.cache_data(show_spinner="Loading receipts")
def receipts(source):
    return TINY if source == SMALL else baskets("nepal_baskets" if source == NEPAL else "groceries")


try:
    data = receipts(source)
except RuntimeError as err:
    st.error(str(err))
    st.stop()
if source != SMALL:
    data = data[: side.slider("Number of receipts to use", 200, len(data), step=100, key=f"rules_rows_{short}")]
algorithm = side.radio("Algorithm", ["Apriori", "FP-Growth"], horizontal=True, key="rules_algorithm")
low, high, step = (0.15, 0.6, 0.05) if source == SMALL else (0.01, 0.2, 0.005)
support = side.slider("Minimum support", low, high, step=step, format="%.3f", key=f"rules_support_{short}")
confidence = side.slider("Minimum confidence", 0.05, 1.0, step=0.05, key=f"rules_confidence_{short}")
lift = side.slider("Minimum lift", 0.0, 6.0, step=0.1, key="rules_lift")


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
