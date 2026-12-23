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
TABS = ["Threshold and costs", "ROC and precision-recall", "Cross-validation"]
DEFAULTS = dict(
    source="Generated", seed=1, rows=1500, share=0.2, hard=1.0,
    models=["Logistic regression", "Decision tree", "Random forest"], balance=False, tab=TABS[0],
    focus="Logistic regression", fn=10, fp=1, threshold=0.5, folds=5, measure="roc_auc", strat=True,
)  # fmt: skip
CASES = [
    labs.Case(
        title="Start here: four outcomes",
        idea="A yes/no model can be right in two ways and wrong in two ways. The **confusion matrix** counts all four. Every score on this page is made from those four numbers.",
        data_in="1,500 rows with 8 features each. Half are class 1 and half are class 0. 900 rows train the model and 600 test it.",
        process="The model gives each test row a probability. At **0.5** or more we say *yes*. Then we compare its answers with the truth.",
        output="**Precision**: when it says yes, how often is it right? **Recall**: of all the real yes cases, how many did it find? **F1** combines the two.",
        look="The blue square. Top left and bottom right are correct answers. The other two are a false alarm and a missed case.",
        practice="Say aloud what a false alarm and a missed case **mean** in your project before you look at any score.",
        then="move **Decision threshold** to 0.20. Missed cases go down and false alarms go up. You cannot have everything.",
        settings=dict(share=0.5),
    ),
    labs.Case(
        title="The accuracy trap",
        idea='If only 3 in 100 people are ill, a doctor who tells **everybody** "you are healthy" is right 97% of the time, and completely useless.',
        data_in="4,000 rows, of which only about 3% are class 1. This is called **imbalanced data**.",
        process="Train the same models as in case 1. The model sees very few examples of the rare class.",
        output="Accuracy of about 97%, which sounds excellent.",
        look="Recall is only about 0.09, so **9 of every 10 rare cases are missed**. The line under the boxes shows that always answering 0 scores just as well.",
        practice="With a rare class, ignore accuracy. Use recall, precision, F1 or the precision-recall curve.",
        then="raise **Share of class 1** to 0.50. Accuracy falls, but recall becomes good. Which model would you rather have?",
        settings=dict(rows=4000, share=0.02),
    ),
    labs.Case(
        title="When a missed case is expensive",
        idea="Mistakes do not all cost the same. A bad loan costs a bank far more than an extra check on a good customer. So the bank should **worry early**.",
        data_in="Loans (synthetic). About 1 in 4 is not repaid. We say that a missed bad loan costs **10** and a false alarm costs **1**.",
        process="Add up the cost of all mistakes at every possible threshold, and pick the cheapest one.",
        output="A cost curve with its lowest point near a threshold of **0.11**, far below the usual 0.5.",
        look="At 0.12 the total cost is about 1,000. Accuracy is poor, but recall is about 0.9, and that is what saves the money.",
        practice="0.5 is only a habit. Ask the business what each mistake costs, then choose the threshold on **validation** data.",
        then="move **Decision threshold** to 0.50. Accuracy improves and the cost more than doubles.",
        settings=dict(source="Nepal loans (synthetic)", fn=10, fp=1, threshold=0.12),
    ),
    labs.Case(
        title="When a false alarm is expensive",
        idea="Now think of a spam filter. If it hides an important email, that is much worse than letting one advert through. This filter should be **very sure** before it acts.",
        data_in="1,500 rows, about 20% class 1. A false alarm costs **10** and a missed case costs **1**.",
        process="Say *yes* only when the model is at least **80%** sure.",
        output="Precision of about 0.99: when it says yes, it is almost always right. Recall drops to about 0.66.",
        look="The cheapest threshold is now **high** (near 0.8). In case 3 it was low. Same method, opposite answer, because the costs are different.",
        practice="High threshold = careful, few false alarms. Low threshold = alert, few missed cases. Choose on purpose.",
        then="move **Decision threshold** to 0.50. The model finds more, but the total cost goes up.",
        settings=dict(focus="Random forest", fn=1, fp=10, threshold=0.8),
    ),
    labs.Case(
        title="ROC can look too good",
        idea="Both curves test **every** threshold at once. The **ROC curve** can look fine even when the rare class is found badly. The **precision-recall curve** is more honest about rare things.",
        data_in="4,000 mobile-wallet payments (synthetic). Only about 1 in 100 is fraud.",
        process="Move the threshold from 1 to 0 and draw one point for each value. Then measure the area under each curve.",
        output="**ROC AUC** (0.5 is guessing) and **average precision** (here guessing is about 0.01).",
        look="The decision tree has a decent ROC AUC, but its average precision is clearly the lowest. When it raises an alarm, it is often wrong.",
        practice="For a rare class, show the precision-recall curve. Remember that there are only about 19 frauds in this test set, so the scores are rough.",
        then="change **Dataset** to *Breast cancer (real)*. The classes are more balanced, and now both charts look good.",
        settings=dict(source="Mobile-wallet fraud (synthetic)", tab=TABS[1]),
    ),
    labs.Case(
        title="Many exams: cross-validation",
        idea="One test can be lucky or unlucky. **Cross-validation** gives the model several exams, each with different questions, and takes the average.",
        data_in="4,000 loans (synthetic), cut into 5 equal parts called **folds**.",
        process="Train on 4 parts and test on the fifth. Do this 5 times, so that every row is used for testing exactly once.",
        output="5 scores for each model, with their **mean** and their **spread** (standard deviation).",
        look="Logistic regression is ahead of the decision tree by much more than the dots are spread. That is a **real** difference.",
        practice="Report the mean *and* the spread, such as 0.80 ± 0.01. Do all preparation, like scaling, inside each fold.",
        then="raise **Number of folds** to 10. The means hardly change, but smaller test parts make the dots spread wider.",
        settings=dict(source="Nepal loans (synthetic)", tab=TABS[2], folds=5),
    ),
    labs.Case(
        title="Is the winner really better?",
        idea="Model A scores 0.91 and model B 0.89. Is A better, or just lucky? Compare the **gap** between them with the **spread** of the folds.",
        data_in="1,500 rows, 10 folds and two models.",
        process="Run the same 10 exams for both models. This is fair because both get exactly the same questions.",
        output="10 blue dots and one orange mean for each model.",
        look="The two clouds of dots **overlap** almost completely. The gap (0.02) is smaller than the spread (about 0.04), so there is no clear winner.",
        practice="If two models are nearly equal, take the one that is simpler, faster or easier to explain.",
        then="add *Random forest* under **Classifiers to compare**. Its dots lie further to the right. Now that is a winner.",
        settings=dict(models=["Logistic regression", "Decision tree"], tab=TABS[2], folds=10),
    ),
    labs.Case(
        title="Rare class: cut the folds fairly",
        idea="If you deal cards to 10 players and there are only 15 red ones, some players may get none. **Stratified** folds make sure that everyone gets a fair share.",
        data_in="500 rows with only about 15 of class 1, cut into 10 folds **at random**.",
        process="Test on each fold in turn. But some folds contain no class 1 at all.",
        output="**nan**, which means *not a number*. Finding rare cases cannot be scored where there are none.",
        look="The table shows nan, and some dots are missing from the chart. The models are not broken. The **exam** is.",
        practice="Always use stratified folds for classification. If you have fewer rare cases than folds, use fewer folds.",
        then="switch **Keep class shares equal** on. Every fold can be scored again.",
        settings=dict(rows=500, share=0.02, tab=TABS[2], folds=10, strat=False),
    ),
    labs.Case(
        title="Help the rare class: weights",
        idea="A model that sees 5 yes and 95 no learns to say *no*. **Class weights** tell it that a mistake on a rare case counts more, like an exam question worth more marks.",
        data_in="4,000 rows, about 6% class 1.",
        process="Train logistic regression again, but make each rare example count about 16 times as much as a common one.",
        output="A model that says *yes* much more often.",
        look="Recall is about 0.90 (only about 0.29 without weights). The price is precision: only about 1 alarm in 5 is right.",
        practice="Weights are easier than copying or inventing rows. Moving the threshold often has a similar effect, so compare the two.",
        then="switch **Give the rare class more weight** off, and compare recall and precision.",
        settings=dict(rows=4000, share=0.05, balance=True),
    ),
]
labs.things_to_try("evaluation", DEFAULTS, CASES)
side = st.sidebar
side.header("Data")
source = side.selectbox(
    "Dataset",
    ["Generated", "Nepal loans (synthetic)", "Mobile-wallet fraud (synthetic)", "Breast cancer (real)"],
    key="evaluation_source",
)
seed = side.number_input("Random seed", 0, 999, key="evaluation_seed")
if source == "Generated":
    rows = side.slider("Rows", 300, 4000, step=100, key="evaluation_rows")
    share = side.slider("Share of class 1", 0.02, 0.5, step=0.01, key="evaluation_share")
    hard = side.slider("Difficulty (overlap)", 0.3, 2.0, step=0.1, key="evaluation_hard")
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
chosen = side.multiselect("Classifiers to compare", MODELS, key="evaluation_models")
balance = side.toggle(
    "Give the rare class more weight",
    key="evaluation_balance",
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
one, two, three = labs.tabs("evaluation", TABS)
with one:
    a, b, c = st.columns(3)
    if st.session_state["evaluation_focus"] not in chosen:
        st.session_state["evaluation_focus"] = chosen[0]
    focus = a.selectbox("Model to examine", chosen, key="evaluation_focus")
    fn = b.number_input("Cost of a missed case (false negative)", 1, 1000, key="evaluation_fn")
    fp = c.number_input("Cost of a false alarm (false positive)", 1, 1000, key="evaluation_fp")
    t = st.slider("Decision threshold", 0.01, 0.99, step=0.01, key="evaluation_threshold")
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
    folds = a.slider("Number of folds", 2, 10, key="evaluation_folds")
    measure = b.selectbox(
        "Measure", ["roc_auc", "average_precision", "accuracy", "f1", "recall", "precision"], key="evaluation_measure"
    )
    strat = c.toggle("Keep class shares equal in every fold (stratified)", key="evaluation_strat")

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
