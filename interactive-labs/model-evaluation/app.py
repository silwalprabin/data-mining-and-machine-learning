"""Model evaluation lab. Run alone:  streamlit run interactive-labs/model-evaluation/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from dmml import labs
from dmml.datasets import load
from dmml.evaluate import classification_scores, confusion_counts
from dmml.viz import PALETTE

MODELS = ["Logistic regression", "Naive Bayes", "Decision tree", "Random forest", "Gradient boosting"]
labs.page(
    "Model evaluation lab", "Weeks 8 and 11", "choose a model **and** a threshold, and defend the choice with the right measure."
)
labs.things_to_try(
    [
        "Generated data: lower the share of class 1 from 50% to 2%. Which measures stay high even when the model is poor?",
        "Set a missed case to cost 20 times a false alarm. Where does the cheapest threshold move?",
        "Compare the ROC and precision-recall curves on the wallet data. Which one shows the difficulty?",
        "Set 3 folds, then 10. Is the gap between two models larger than the spread between folds?",
        "Rare class with 10 folds: switch stratification off. What happens to the spread?",
    ]
)
side = st.sidebar
side.header("Data")
source = side.selectbox(
    "Dataset", ["Generated", "Nepal loans (synthetic)", "Mobile-wallet fraud (synthetic)", "Breast cancer (real)"]
)
seed = side.number_input("Random seed", 0, 999, 1)
if source == "Generated":
    rows = side.slider("Rows", 300, 4000, 1500, 100)
    share = side.slider("Share of class 1", 0.02, 0.5, 0.2, 0.01)
    hard = side.slider("Difficulty (overlap)", 0.3, 2.0, 1.0, 0.1)
    X, y = make_classification(
        rows, 8, n_informative=4, weights=[1 - share], class_sep=1.3 / hard, flip_y=0.02, random_state=seed
    )
elif source.startswith("Breast"):
    d = load_breast_cancer()
    X, y = d.data, 1 - d.target
else:
    df = load("nepal_loans" if "loans" in source else "wallet_transactions").sample(4000, random_state=seed)
    y = df.pop("default" if "loans" in source else "is_fraud").to_numpy()
    X = pd.get_dummies(df, dtype=float).to_numpy()
side.header("Models")
chosen = side.multiselect("Classifiers to compare", MODELS, ["Logistic regression", "Decision tree", "Random forest"])
balance = side.toggle(
    "Give the rare class more weight",
    False,
    help="Uses class_weight='balanced'. It does not apply to Naive Bayes or gradient boosting.",
)
if not chosen:
    st.info("Choose at least one classifier.")
    st.stop()
weight = "balanced" if balance else None


def build(name):
    model = {
        "Logistic regression": lambda: LogisticRegression(max_iter=1000, class_weight=weight),
        "Naive Bayes": GaussianNB,
        "Decision tree": lambda: DecisionTreeClassifier(max_depth=6, class_weight=weight, random_state=0),
        "Random forest": lambda: RandomForestClassifier(60, min_samples_leaf=3, class_weight=weight, random_state=0),
        "Gradient boosting": lambda: GradientBoostingClassifier(n_estimators=60, random_state=0),
    }[name]()
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)


@st.cache_data(show_spinner="Training", max_entries=80)
def probabilities(name, balance, X_train, y_train, X_test):
    return build(name).fit(X_train, y_train).predict_proba(X_test)[:, 1]


P = {name: probabilities(name, balance, X_train, y_train, X_test) for name in chosen}
st.caption(f"{len(y_train)} training rows, {len(y_test)} test rows, {y_test.mean():.1%} of the test rows are class 1.")
one, two, three = st.tabs(["Threshold and costs", "ROC and precision-recall", "Cross-validation"])
with one:
    a, b, c = st.columns(3)
    focus = a.selectbox("Model to examine", chosen)
    fn = b.number_input("Cost of a missed case (false negative)", 1, 1000, 10)
    fp = c.number_input("Cost of a false alarm (false positive)", 1, 1000, 1)
    t = st.slider("Decision threshold", 0.01, 0.99, 0.5, 0.01)
    grid = np.arange(0.01, 1.0, 0.01)
    p = P[focus]
    counts = [confusion_counts(y_test, p >= q) for q in grid]
    cost = np.array([k["FN"] * fn + k["FP"] * fp for k in counts])
    scores = [classification_scores(y_test, p >= q) for q in grid]
    now, s = confusion_counts(y_test, p >= t), classification_scores(y_test, p >= t)
    cells = st.columns(6)
    for cell, key in zip(cells, ["accuracy", "precision", "recall", "specificity", "f1"]):
        cell.metric(key.capitalize(), f"{s[key]:.3f}")
    cells[5].metric("Total cost", f"{now['FN'] * fn + now['FP'] * fp:,}")
    st.caption(f"Always answering 0 would score {1 - y_test.mean():.3f} accuracy and cost {int(y_test.sum()) * fn:,}.")
    left, right = st.columns(2)
    with left:
        labs.show(labs.confusion(now), "confusion")
    with right:
        fig = labs.lines(
            {k: [r[k] for r in scores] for k in ("precision", "recall", "f1")},
            "Measures at every threshold",
            "Threshold",
            "Score",
            xs=grid,
            height=340,
        )
        fig.add_vline(x=t, line_dash="dot")
        labs.show(fig, "measures")
    fig = labs.lines(
        {"total cost": cost},
        f"Cost at every threshold. Cheapest near {grid[cost.argmin()]:.2f}",
        "Threshold",
        "Cost",
        xs=grid,
        height=320,
    )
    fig.add_vline(x=t, line_dash="dot", annotation_text="yours")
    labs.show(fig, "cost")
    st.caption("In a real project, choose the threshold on validation data, not on the test set as this lab does for simplicity.")
with two:
    roc, pr, table = {}, {}, {}
    for name, p in P.items():
        roc[name] = roc_curve(y_test, p)[:2]
        precision, recall, _ = precision_recall_curve(y_test, p)
        pr[name] = (recall, precision)
        table[name] = {
            "ROC AUC": roc_auc_score(y_test, p),
            "Average precision": average_precision_score(y_test, p),
            **{k.capitalize(): v for k, v in classification_scores(y_test, p >= 0.5).items()},
        }
    roc["guessing"] = ([0, 1], [0, 1])
    pr["guessing"] = ([0, 1], [y_test.mean()] * 2)
    left, right = st.columns(2)
    with left:
        labs.show(labs.lines(roc, "ROC curves", "False positive rate", "Recall"), "roc")
    with right:
        labs.show(labs.lines(pr, "Precision-recall curves", "Recall", "Precision"), "pr")
    st.dataframe(pd.DataFrame(table).T.style.format("{:.3f}"), width="stretch")
    st.caption("The last five columns use a threshold of 0.5. ROC AUC and average precision look at every threshold.")
with three:
    a, b, c = st.columns(3)
    folds = a.slider("Number of folds", 2, 10, 5)
    measure = b.selectbox("Measure", ["roc_auc", "average_precision", "accuracy", "f1", "recall", "precision"])
    strat = c.toggle("Keep class shares equal in every fold (stratified)", True)

    @st.cache_data(show_spinner="Cross-validating", max_entries=80)
    def cross_validate(name, balance, folds, measure, strat, seed, X, y):
        splitter = (StratifiedKFold if strat else KFold)(folds, shuffle=True, random_state=seed)
        return cross_val_score(build(name), X, y, cv=splitter, scoring=measure)

    result = {name: cross_validate(name, balance, folds, measure, strat, seed, X, y) for name in chosen}
    fig = go.Figure()
    for i, (name, v) in enumerate(result.items()):
        fig.add_scatter(
            x=v,
            y=[name] * folds,
            mode="markers",
            name="folds",
            showlegend=i == 0,
            marker=dict(color=PALETTE[0], size=9, opacity=0.6),
        )
        fig.add_scatter(
            x=[v.mean()],
            y=[name],
            mode="markers",
            name="mean",
            showlegend=i == 0,
            marker=dict(color=PALETTE[1], symbol="diamond", size=13),
        )
    labs.show(labs.layout(fig, f"{measure} in each of {folds} folds", measure, "", height=140 + 60 * len(chosen)), "folds")
    st.dataframe(
        pd.DataFrame(
            {
                k: {"Mean": v.mean(), "Standard deviation": v.std(ddof=1), "Lowest": v.min(), "Highest": v.max()}
                for k, v in result.items()
            }
        ).T.style.format("{:.3f}"),
        width="stretch",
    )
