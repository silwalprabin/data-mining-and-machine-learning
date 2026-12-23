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
MODEL_DEFAULTS = dict(
    knn_k=5, tree_depth=4, tree_leaf=1, forest_trees=60, forest_depth=6,
    boost_trees=60, boost_rate=0.1, boost_depth=2, svm_kernel="rbf", svm_c=1.0, svm_gamma=1.0,
)  # fmt: skip
DEFAULTS = dict(
    source="Two moons", n=300, noise=0.25, seed=1, test_share=0.3, scale=True,
    a="Decision tree", b="Logistic regression", threshold=0.5,
    **{f"{model}_{name}": value for model in "ab" for name, value in MODEL_DEFAULTS.items()},
)  # fmt: skip
CASES = [
    labs.Case(
        title="Start here: two groups",
        idea="**Classification predicts a label**, such as *spam* or *not spam*. The model cuts the map into two areas. A new point gets the label of the area it falls in.",
        data_in="300 points. Each has two **features** (x1, x2) and a known **label**: class 0 (blue) or class 1 (orange). 70% are used for training.",
        process="Two models learn from the same points. **A** (logistic regression) looks for the best straight border. **B** (k-nearest neighbours) asks the 5 closest points to vote.",
        output="For every point, a **score** from 0 to 1. At 0.5 or more the answer is class 1. The black line is where the answer changes.",
        look="Both models are right for about 97% of the test points (the diamonds), and their borders are nearly the same.",
        practice="Start with a simple model. A complex one has to earn its place by doing better on test data.",
        then="raise **Noise level** to 0.50. The groups now overlap, and both models drop to about 80%.",
        settings=dict(source="Two groups", noise=0.1, a="Logistic regression", b="K-nearest neighbours"),
    ),
    labs.Case(
        title="Straight line, curved groups",
        idea="Every model has a **shape it can draw**. Logistic regression can draw only a straight border. If the real border is curved, it will always make mistakes.",
        data_in="300 points in the shape of two moons that hook into each other.",
        process="**A** (logistic regression) draws one straight line. **B** (SVM with an *rbf* kernel) can bend its border around the points.",
        output="Two maps. Blue areas mean class 0 and orange areas mean class 1.",
        look="The straight line cuts off the tips of both moons: about 84% right, against about 94% for the curved border.",
        practice="Draw your data before you choose a model. The shape of the groups tells you what kind of border you need.",
        then="change **Model A** to *Decision tree*. Its border is made of steps, because a tree asks about one feature at a time.",
        settings=dict(a="Logistic regression", b="SVM"),
    ),
    labs.Case(
        title="Useful only together (XOR)",
        idea="Here x1 alone tells you nothing, and neither does x2. Only the **combination** gives the answer: same sign is class 1, different sign is class 0. This famous puzzle is called **XOR**.",
        data_in="300 points in four corners. Opposite corners have the same label.",
        process="**A** (logistic regression) adds up x1 and x2 with weights. **B** (SVM) looks at how close a point is to known points.",
        output="A gets about 2 out of 3 right by cutting off one corner. B finds all four corners.",
        look="No straight line can put opposite corners on the same side. Move the ruler in your mind and check.",
        practice="If features work together, use a model that can combine them, or create a new feature yourself, such as x1 × x2.",
        then="change **Model A** to *Random forest*. It solves the puzzle too, with square borders.",
        settings=dict(source="XOR (corners)", noise=0.1, a="Logistic regression", b="SVM"),
    ),
    labs.Case(
        title="One voter or many? Choosing k",
        idea="**K-nearest neighbours** lets the closest examples vote. Ask only one and you trust its mistakes. Ask several and single mistakes are outvoted.",
        data_in="300 noisy moon points. The two groups overlap in the middle.",
        process="**A** copies the single nearest point (k = 1). **B** takes a vote among the 15 nearest (k = 15).",
        output="A map full of small islands for A and a smooth border for B.",
        look="Model A scores **100% in training** but does worse than B on test data. The islands are memorised noise: that is **overfitting**.",
        practice="Try several values of k and compare them with cross-validation. An odd k avoids ties when there are two classes.",
        then="raise **Neighbours (k)** of Model A step by step from 1 to 15 and watch the islands disappear.",
        settings=dict(noise=0.45, a="K-nearest neighbours", a_knn_k=1, b="K-nearest neighbours", b_knn_k=15),
    ),
    labs.Case(
        title="A tree with too many questions",
        idea="A **decision tree** works like a game of yes/no questions: *is x1 less than 0.4?* A few good questions find the pattern. Too many questions describe each single point.",
        data_in="The same 300 noisy moon points as in case 4.",
        process="**A** may ask up to 15 questions in a row. **B** may ask only 3. Each question splits the map with a straight cut.",
        output="Rectangles. Every rectangle gets the label that most of its training points have.",
        look="The deep tree is 100% right in training and clearly worse on test data. The small tree makes more training mistakes and **wins** where it counts.",
        practice="Limit the depth or the smallest leaf size. A small tree has another advantage: you can print it and explain it to anyone.",
        then="raise **Smallest leaf** of Model A to 20. It must now keep at least 20 points in each rectangle, which stops it memorising.",
        settings=dict(noise=0.45, a="Decision tree", a_tree_depth=15, b="Decision tree", b_tree_depth=3),
    ),
    labs.Case(
        title="Many trees are wiser than one",
        idea="Ask one person and you may get a strange answer. Ask 60 people and take the average. A **random forest** does this with trees. Joining many models is called an **ensemble**.",
        data_in="The same noisy points. Each tree in the forest gets its own random sample of them.",
        process="**A** is one deep tree. **B** grows 60 different trees and averages their answers.",
        output="B gives a softer map. Pale areas mean that the trees disagree, so the forest is **less sure** there.",
        look="Test accuracy rises from about 72% to about 81%. The mistakes of single trees cancel out.",
        practice="A random forest is a strong first choice for tables of data. You pay for it with a model that is harder to explain.",
        then="lower **Number of trees** of Model B to 1. A forest of one tree is no better than Model A.",
        settings=dict(noise=0.45, a="Decision tree", a_tree_depth=15, b="Random forest"),
    ),
    labs.Case(
        title="Learn from mistakes: boosting",
        idea="A forest grows its trees side by side. **Boosting** grows them one after another, and each new small tree tries to fix what the earlier ones got wrong.",
        data_in="300 moon points with moderate noise.",
        process="**A** is one small tree (depth 2). **B** adds up 60 small trees of the same depth. The **learning rate** (0.1) keeps each correction small.",
        output="A has a few large blocks. B has a detailed border built from many small corrections.",
        look="Same kind of small tree, better result: about 87% for one tree and about 90% for the team of 60.",
        practice="Use small trees and a small learning rate. Watch the test score as you add trees, because too many can overfit.",
        then="lower **Number of trees** of Model B to 1. The two maps become the same.",
        settings=dict(a="Decision tree", a_tree_depth=2, b="Gradient boosting"),
    ),
    labs.Case(
        title="The reach of a point (SVM)",
        idea="In an **SVM** with an *rbf* kernel, each training point influences the area around it. **Gamma** sets how far. High gamma means a very short reach. **C** sets how strictly mistakes are punished.",
        data_in="The same noisy moon points as in case 4.",
        process="**A** uses gamma 10 and C 100: short reach and very strict. **B** uses gamma 0.5 and C 1: long reach and relaxed.",
        output="A wraps tight islands around single points. B draws one smooth curve.",
        look="A is almost perfect in training and about 71% right on test data. B reaches about 82%. Overfitting again, in a new costume.",
        practice="Gamma and C work together, so tune them together with a grid search. Always standardize the features first.",
        then="lower **Gamma** of Model A one step at a time. The islands grow and join up.",
        settings=dict(noise=0.45, a="SVM", a_svm_gamma=10.0, a_svm_c=100.0, b="SVM", b_svm_gamma=0.5),
    ),
    labs.Case(
        title="Put features on the same scale",
        idea="Some models measure **distance** between points. Marks run from 0 to 100, so two students can look far apart just because the numbers are big. **Standardizing** gives every feature the same scale.",
        data_in="800 students (synthetic): attendance in % and internal marks. Label: dropped out or not. **Scaling is switched off.**",
        process="**A** (SVM) depends on distances. **B** (logistic regression) gives each feature its own weight, so it can adjust by itself.",
        output="A finds many tiny islands around single students. B draws a sensible straight border.",
        look="Model A has high training accuracy (about 90%) but is worse than B on test data. It looks clever and is not.",
        practice="Standardize before using SVM, k-nearest neighbours, K-Means, PCA or neural networks. Trees do not need it. Learn the scale from training data only.",
        then="switch **Standardize the features** on. Model A improves a lot and Model B hardly moves.",
        settings=dict(source="Nepal students (synthetic)", n=800, scale=False, a="SVM", b="Logistic regression"),
    ),
    labs.Case(
        title="The threshold: miss nobody",
        idea="The model gives a score, but **you** decide how high it must be to raise an alarm. A lower **threshold** finds more patients and also gives more false alarms.",
        data_in="560 real breast tumours with two measurements, radius and texture. Class 1 means cancer.",
        process="Both models give each tumour a score. We say *cancer* at a score of only **0.2**, not the usual 0.5.",
        output="**Recall**: how many of the real cancers we found. **Precision**: how many of our alarms were right.",
        look="Recall is about 0.9 and precision about 0.7. We miss few patients, and some healthy people need a second test.",
        practice="Decide which mistake is worse *before* you choose the threshold. For a disease, missing a patient is usually worse than a false alarm.",
        then="move **Decision threshold** to 0.80. Nearly every alarm is now right, but about 4 in 10 cancers are missed.",
        settings=dict(source="Breast cancer (real)", n=560, a="Logistic regression", b="Random forest", threshold=0.2),
    ),
    labs.Case(
        title="Is 79% good? Ask the lazy guess",
        idea="A score means nothing alone. Compare it with a **baseline**: the score of someone who gives the same answer every time.",
        data_in="800 loans (synthetic): monthly payment compared with income, and years in work. Class 1 means the loan was not repaid.",
        process="Two models learn who is likely to stop paying. Only about 1 loan in 4 is a bad one.",
        output="About 79% accuracy for both models, which sounds good.",
        look="Always saying *will repay* already gives 75%. And recall is only about 0.25, so **3 of every 4 bad loans are missed**.",
        practice="Report the lazy baseline next to your model, and never accuracy alone when one class is rarer.",
        then="lower **Decision threshold** to 0.25. More bad loans are caught, although accuracy goes down.",
        settings=dict(source="Nepal loans (synthetic)", n=800, a="Logistic regression", b="Random forest"),
    ),
]
labs.things_to_try("classification", DEFAULTS, CASES)

side = st.sidebar
side.header("Data")
source = side.selectbox("Dataset", [*labs.SHAPES, *TABLES], key="classification_source")
n = side.slider("Number of samples", 60, 800, step=20, key="classification_n")
noise = side.slider("Noise level", 0.0, 0.6, step=0.05, key="classification_noise") if source in labs.SHAPES else None
seed = side.number_input("Random seed", 0, 999, key="classification_seed")
test_share = side.slider("Share kept for testing", 0.1, 0.5, step=0.05, key="classification_test_share")
scale = side.toggle("Standardize the features", key="classification_scale")


def choose(label, key):
    """Model picker with that model's own settings."""
    key = f"classification_{key}"
    kind = side.selectbox(label, MODELS, key=key)
    if kind == "Logistic regression":
        model = LogisticRegression()
    elif kind == "K-nearest neighbours":
        model = KNeighborsClassifier(side.slider("Neighbours (k)", 1, 50, key=f"{key}_knn_k"))
    elif kind == "Decision tree":
        model = DecisionTreeClassifier(
            max_depth=side.slider("Maximum depth", 1, 15, key=f"{key}_tree_depth"),
            min_samples_leaf=side.slider("Smallest leaf", 1, 30, key=f"{key}_tree_leaf"),
            random_state=0,
        )
    elif kind == "Random forest":
        model = RandomForestClassifier(
            side.slider("Number of trees", 1, 150, key=f"{key}_forest_trees"),
            max_depth=side.slider("Maximum depth", 1, 15, key=f"{key}_forest_depth"),
            random_state=0,
        )
    elif kind == "Gradient boosting":
        model = GradientBoostingClassifier(
            n_estimators=side.slider("Number of trees", 1, 150, key=f"{key}_boost_trees"),
            learning_rate=side.select_slider("Learning rate", [0.01, 0.03, 0.1, 0.3, 1.0], key=f"{key}_boost_rate"),
            max_depth=side.slider("Maximum depth", 1, 6, key=f"{key}_boost_depth"),
            random_state=0,
        )
    else:
        kernel = side.radio("Kernel", ["rbf", "linear"], horizontal=True, key=f"{key}_svm_kernel")
        model = SVC(
            C=side.select_slider("C (cost of mistakes)", [0.01, 0.1, 1.0, 10.0, 100.0], key=f"{key}_svm_c"),
            gamma=side.select_slider("Gamma (reach of a point)", [0.1, 0.5, 1.0, 3.0, 10.0], key=f"{key}_svm_gamma")
            if kernel == "rbf"
            else "scale",
            kernel=kernel,
        )
    return kind, make_pipeline(StandardScaler() if scale else FunctionTransformer(), model)


side.header("Model A")
name_a, model_a = choose("Model A", "a")
side.header("Model B")
name_b, model_b = choose("Model B", "b")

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


threshold = st.slider(
    "Decision threshold: predict class 1 when the score is at least", 0.05, 0.95, step=0.05, key="classification_threshold"
)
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
