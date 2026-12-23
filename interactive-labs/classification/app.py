"""Classification lab. Run alone:  streamlit run interactive-labs/classification/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from dmml import labs
from dmml.evaluate import classification_scores, confusion_counts

TABLES = ["Nepal loans (synthetic)", "Nepal students (synthetic)", "Breast cancer (real)"]
MODELS = ["Logistic regression", "K-nearest neighbours", "Decision tree", "Random forest", "Gradient boosting", "SVM"]

labs.page(
    "Classification lab",
    "Weeks 1, 2, 3, 5 and 8",
    "see how each model draws its boundary, and how the threshold trades precision against recall.",
)
labs.things_to_try(
    [
        "K-nearest neighbours on *Two moons*: compare k = 1 with k = 50. Which one overfits?",
        "Compare a decision tree with a random forest. Why are the tree's edges straight?",
        "Logistic regression on *XOR*: why can it not do better than guessing?",
        "K-nearest neighbours on *Nepal students*: switch scaling off. What changes, and why?",
        "Move the threshold from 0.5 to 0.2. Who benefits if class 1 is a disease?",
    ]
)

side = st.sidebar
side.header("Data")
source = side.selectbox("Dataset", [*labs.SHAPES, *TABLES])
n = side.slider("Number of samples", 60, 800, 300, 20)
noise = side.slider("Noise level", 0.0, 0.6, 0.25, 0.05) if source in labs.SHAPES else None
seed = side.number_input("Random seed", 0, 999, 1)
test_share = side.slider("Share kept for testing", 0.1, 0.5, 0.3, 0.05)
scale = side.toggle("Standardize the features", True)


def choose(label, default, key):
    """Model picker with that model's own settings."""
    kind = side.selectbox(label, MODELS, MODELS.index(default), key=key)
    if kind == "Logistic regression":
        model = LogisticRegression()
    elif kind == "K-nearest neighbours":
        model = KNeighborsClassifier(side.slider("Neighbours (k)", 1, 50, 5, key=key + "k"))
    elif kind == "Decision tree":
        model = DecisionTreeClassifier(
            max_depth=side.slider("Maximum depth", 1, 15, 4, key=key + "d"),
            min_samples_leaf=side.slider("Smallest leaf", 1, 30, 1, key=key + "l"),
            random_state=0,
        )
    elif kind == "Random forest":
        model = RandomForestClassifier(
            side.slider("Number of trees", 1, 150, 60, key=key + "n"),
            max_depth=side.slider("Maximum depth", 1, 15, 6, key=key + "d"),
            random_state=0,
        )
    elif kind == "Gradient boosting":
        model = GradientBoostingClassifier(
            n_estimators=side.slider("Number of trees", 1, 150, 60, key=key + "n"),
            learning_rate=side.select_slider("Learning rate", [0.01, 0.03, 0.1, 0.3, 1.0], 0.1, key=key + "r"),
            max_depth=side.slider("Maximum depth", 1, 6, 2, key=key + "d"),
            random_state=0,
        )
    else:
        kernel = side.radio("Kernel", ["rbf", "linear"], horizontal=True, key=key + "kernel")
        model = SVC(
            C=side.select_slider("C (cost of mistakes)", [0.01, 0.1, 1.0, 10.0, 100.0], 1.0, key=key + "c"),
            gamma=side.select_slider("Gamma (reach of a point)", [0.1, 0.5, 1.0, 3.0, 10.0], 1.0, key=key + "g")
            if kernel == "rbf"
            else "scale",
            kernel=kernel,
        )
    return kind, make_pipeline(StandardScaler() if scale else FunctionTransformer(), model)


side.header("Model A")
name_a, model_a = choose("Model A", "Decision tree", "a")
side.header("Model B")
name_b, model_b = choose("Model B", "Logistic regression", "b")

if source in labs.SHAPES:
    X, y = labs.make_shape(source, n, noise, seed)
    names = ("x1", "x2")
else:
    X, y, names = labs.two_feature_table(source, n, seed)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_share, stratify=y, random_state=seed)


def score_of(model):
    """Probability of class 1. An SVM margin is squashed to the range 0 to 1."""
    if hasattr(model, "predict_proba"):
        return lambda q: model.predict_proba(q)[:, 1]
    from dmml.scratch import sigmoid

    return lambda q: sigmoid(model.decision_function(q))


threshold = st.slider("Decision threshold: predict class 1 when the score is at least", 0.05, 0.95, 0.5, 0.05)
summary, curves, columns = {}, {}, st.columns(2)
for col, label, name, model in zip(columns, "AB", [name_a, name_b], [model_a, model_b]):
    model.fit(X_train, y_train)
    score = score_of(model)
    p = score(X_test)
    predicted = (p >= threshold).astype(int)
    s = classification_scores(y_test, predicted)
    train_acc = classification_scores(y_train, (score(X_train) >= threshold).astype(int))["accuracy"]
    title = f"Model {label}: {name}"
    summary[title] = {
        "Training accuracy": train_acc,
        "Test accuracy": s["accuracy"],
        "Precision": s["precision"],
        "Recall": s["recall"],
        "F1": s["f1"],
        "ROC AUC": roc_auc_score(y_test, p),
    }
    fpr, tpr, _ = roc_curve(y_test, p)
    curves[title] = (fpr, tpr)
    with col:
        labs.show(labs.boundary(score, X_train, y_train, X_test, y_test, title, names, threshold), f"boundary{label}")
        cells = st.columns(4)
        for cell, key in zip(cells, ["accuracy", "precision", "recall", "f1"]):
            cell.metric(key.capitalize(), f"{s[key]:.2f}")
        labs.show(
            labs.confusion(confusion_counts(y_test, predicted), f"Confusion matrix, model {label} (test data)"),
            f"confusion{label}",
        )

st.subheader("Side by side")
st.dataframe(pd.DataFrame(summary).T.style.format("{:.3f}"), width="stretch")
st.caption(
    f"The test set has {len(y_test)} points, so one point is worth {1 / len(y_test):.3f} of accuracy. Small gaps mean little."
)
curves["guessing"] = ([0, 1], [0, 1])
labs.show(labs.lines(curves, "ROC curves on test data", "False positive rate", "True positive rate (recall)"), "roc")
if "SVM" in (name_a, name_b):
    st.caption(
        "An SVM gives a distance from the boundary, not a probability. The lab squashes it to 0 to 1, so 0.5 is the SVM's own boundary."
    )
