"""Regression lab. Run alone:  streamlit run interactive-labs/regression/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from dmml import labs
from dmml.datasets import load
from dmml.evaluate import regression_scores
from dmml.scratch import LinearRegressionGD
from dmml.viz import PALETTE


class GradientDescent(RegressorMixin, BaseEstimator, LinearRegressionGD):
    """The from-scratch model, with what scikit-learn needs to use it in a pipeline."""


GENERATED = {
    "Wave (generated)": lambda x: 3 * np.sin(1.1 * x) + 0.4 * x,
    "Straight line (generated)": lambda x: 2 * x + 1,
    "U-shape (generated)": lambda x: 0.6 * (x - 3) ** 2 - 2,
}
TABLES = {
    "Kathmandu house prices (synthetic)": ("kathmandu_property", "land_aana", "price_lakh", "Land (aana)", "Price (Rs lakh)"),
    "Maize yield and nitrogen (synthetic)": ("maize_yield", "nitrogen_kg_ha", "yield_t_ha", "Nitrogen (kg/ha)", "Yield (t/ha)"),
}
GD, EXACT = "Polynomial, gradient descent", "Polynomial, exact solution"
MODELS = [EXACT, GD, "Polynomial with ridge penalty", "Decision tree", "K-nearest neighbours"]

labs.page(
    "Regression lab",
    "Week 3",
    "find the settings that predict **unseen** points best, not the ones that hug the training points.",
)
DEFAULTS = dict(
    source="Wave (generated)", n=60, noise=1.0, seed=1, test_share=0.3,
    kind=EXACT, degree=3, rate=0.1, epochs=300, alpha=0.1, depth=3, k=5,
)  # fmt: skip
CASES = [
    labs.Case(
        title="Start here: learn from examples",
        idea="**Regression predicts a number**, such as a price or a temperature. The computer is shown examples with known answers and finds a rule that fits them. It then uses the rule on new cases. Because the answers are given, this is called **supervised learning**.",
        data_in="60 examples. Each has one **feature** (x, what we know) and one **target** (y, what we want to predict). 42 are used for training and 18 are kept hidden for testing.",
        process="Try straight lines, y = w·x + b. Choose the **w** (slope) and **b** (height) that make the squared errors on the training points as small as possible.",
        output="A line. Give it any x and it returns a predicted y. **RMSE** says how big a typical mistake is, in the units of y.",
        look="Test RMSE is about 0.9. We added random noise of size 1.0 to this data, so no model could do much better.",
        practice="Always hide some data from the model and score it on that. A good score on examples it has already seen proves very little.",
        then="raise **Noise level** to 3.0 and press **Train model**. The mistakes grow, because noise is the part nobody can predict.",
        settings=dict(source="Straight line (generated)", degree=1),
    ),
    labs.Case(
        title="Too simple: underfitting",
        idea="The data bends but a straight line cannot. A model that is **too simple** is wrong everywhere, even on the points it was trained on. This is **underfitting**. It is like studying only the chapter titles before an exam.",
        data_in="60 points that follow a wave (the grey dotted curve), plus some noise.",
        process="Fit a polynomial of **degree 1**, which is a straight line. A higher degree allows more bends.",
        output="A line that misses both the hill and the valley. Test R² is below 0, which is worse than always answering with the average.",
        look="Training RMSE (about 1.4) and test RMSE (about 1.8) are **both high**. That is the sign of underfitting.",
        practice="If even the training error is high, more data will not help. Use a more flexible model or better features.",
        then="raise **Polynomial degree** to 3 and press **Train model**. Both errors fall.",
        settings=dict(degree=1),
    ),
    labs.Case(
        title="About right: a good fit",
        idea="A good model is as simple as possible, but not simpler. It learns the **pattern** and ignores the **noise**.",
        data_in="The same 60 wave points as in case 2.",
        process="Fit a polynomial of **degree 4**, a smooth curve that can turn up to three times.",
        output="A curve close to the true one. Test R² is about 0.76, so the model explains about three quarters of the ups and downs in y.",
        look="The green curve stays near the grey true curve. Training RMSE (0.7) and test RMSE (0.8) are low **and** close to each other.",
        practice="Try several degrees and compare them on data the model has not seen. If two do equally well, take the simpler one.",
        then="try degree 5, then 6. Is the test RMSE really better? If not, the extra bends are not worth it.",
        settings=dict(degree=4),
    ),
    labs.Case(
        title="Too complex: overfitting",
        idea="With degree 15 and only 21 training points, the curve is free enough to chase every point, noise included. It **memorises instead of learning**. This is **overfitting**, like learning past answers by heart and then failing a new question.",
        data_in="Only 30 wave points: 21 for training and 9 for testing.",
        process="Fit a polynomial of **degree 15**. It has 16 numbers to adjust, almost as many as there are training points.",
        output="A wild curve that passes near the training points and swings away between them.",
        look="Training RMSE is low (about 0.6) but test RMSE is several times higher. A **big gap** between the two is the sign of overfitting.",
        practice="Never judge a model by its training score. The cures are a simpler model, more data (case 5) or a penalty (case 6).",
        then="lower **Polynomial degree** to 4 and press **Train model**. The gap closes.",
        settings=dict(n=30, degree=15, seed=2),
    ),
    labs.Case(
        title="More data calms a complex model",
        idea="Noise pushes some points up and others down. With many points these pushes cancel out, so even a very flexible curve cannot chase them all.",
        data_in="400 wave points instead of 30. That is the **only** change from case 4.",
        process="Fit the same polynomial of **degree 15**.",
        output="A smooth curve that follows the true one closely, except perhaps at the far ends.",
        look="The gap from case 4 is gone. Training and test RMSE are now both close to 1.0, which is the size of the noise.",
        practice="If a model overfits, more good data is often the best cure. If it underfits, more data is wasted effort.",
        then="lower **Number of samples** to 20 and press **Train model**. With so few points, the test RMSE shoots up again.",
        settings=dict(n=400, degree=15, seed=2),
    ),
    labs.Case(
        title="A penalty for wild curves (ridge)",
        idea="What if you cannot get more data? Then make wild curves expensive. **Regularization** adds a price for large weights, so the curve bends only when it is really worth it.",
        data_in="The same 30 difficult points as in case 4.",
        process="Still degree 15, but now make this small: squared errors **plus** penalty strength × squared weights. This method is called **ridge**.",
        output="A calm curve, even though the degree is still 15.",
        look="Test RMSE falls from about 2.7 to about 0.9. Training RMSE goes **up** a little. We accept that, because new data is what matters.",
        practice="Standardize the features first (this lab does), so that the penalty treats them all fairly. Choose the strength with validation data, not by eye.",
        then="set **Penalty strength** to 100 and press **Train model**. Now the penalty is too strong and the curve goes flat: underfitting again.",
        settings=dict(n=30, degree=15, seed=2, kind="Polynomial with ridge penalty", alpha=0.1),
    ),
    labs.Case(
        title="Small steps: gradient descent",
        idea="Many models, including neural networks, learn by **gradient descent**. It is like walking down a hill in fog. Feel which way is down, take a step, and repeat until the ground is flat.",
        data_in="The straight-line data, plus two choices you make: the **learning rate** (step size, 0.1) and the **epochs** (number of steps, 50).",
        process="Start with w = 0 and b = 0. Measure the error, work out which way lowers it, and move w and b a small step that way. Repeat 50 times.",
        output="The same line as the exact formula in case 1, plus a record of the error (the **cost**) after every step.",
        look="The chart *Cost at each step* drops fast and then goes flat. Flat means the model has **converged**: more steps change nothing.",
        practice="Always look at the cost curve. A healthy one falls smoothly and then levels off.",
        then="set **Learning rate** to 0.01 and press **Train model**. After 50 steps the curve is still falling, so the line is not ready yet.",
        settings=dict(source="Straight line (generated)", kind=GD, degree=1, rate=0.1, epochs=50),
    ),
    labs.Case(
        title="Steps too small: slow learning",
        idea="A very small **learning rate** is safe but slow. Training stops long before the bottom of the hill is reached.",
        data_in="The straight-line data, with a learning rate of **0.001** and 300 epochs.",
        process="The same gradient descent as in case 7, but each step is 100 times smaller.",
        output="A line that is only about halfway to where it should be.",
        look="The cost curve is **still going down** at the last epoch. The model has not failed. It has not finished.",
        practice="If the cost is still falling when training ends, train for longer or raise the learning rate about three times.",
        then="raise **Epochs** to 3000 and press **Train model**. It gets there in the end, with ten times the work.",
        settings=dict(source="Straight line (generated)", kind=GD, degree=1, rate=0.001, epochs=300),
    ),
    labs.Case(
        title="Steps too big: learning explodes",
        idea="If the steps are too big, each one jumps over the valley and lands **higher** on the other side. The error grows instead of shrinking. This is called **divergence**.",
        data_in="The straight-line data, with a learning rate of **1.2**.",
        process="The same gradient descent. Every step overshoots, so the next step is even bigger, and so on.",
        output="No useful model. The numbers grow until the lab stops the training.",
        look="The red message below. There is no chart, because there is no sensible line to draw.",
        practice="If the cost rises or turns into *nan*, divide the learning rate by 10 and try again. 0.1, 0.01 and 0.001 are common first tries.",
        then="set **Learning rate** to 0.9 and press **Train model**. It works again, but only just below the limit.",
        settings=dict(source="Straight line (generated)", kind=GD, degree=1, rate=1.2, epochs=50),
    ),
    labs.Case(
        title="Memory is not learning (k = 1)",
        idea="**K-nearest neighbours** draws no formula. It keeps all the examples and copies the answer of the closest ones. With k = 1 it copies a single point, mistakes included.",
        data_in="200 wave points with stronger noise (1.5).",
        process="For a new x, find the **one** closest training point and return its y.",
        output="A jagged line that visits every training point.",
        look="Training RMSE is exactly **0.00**, which looks perfect. Test RMSE is about 1.9. The training score told us nothing.",
        practice="Be suspicious of a perfect training score. Average several neighbours so that their noise cancels out.",
        then="raise **Neighbours (k)** to 10 and press **Train model**. Training gets worse, but the test RMSE improves to about 1.5.",
        settings=dict(n=200, noise=1.5, kind="K-nearest neighbours", k=1),
    ),
    labs.Case(
        title="Real life: missing information",
        idea="Land size matters for a house price, but so do the road, the location and the age of the house. This model cannot see those, so it **cannot** be exact, however clever it is.",
        data_in="400 houses (synthetic). Feature: land in aana. Target: price in lakh rupees.",
        process="Fit a straight line on 280 houses and test it on the other 120.",
        output="A price estimate. Test R² is about 0.7: land size alone explains about 70% of the differences in price.",
        look="A typical error is about Rs 55 lakh. Training and test errors are nearly equal, so this is not overfitting. **Information is missing.**",
        practice='Report errors in units people understand ("usually within Rs 55 lakh"). To improve, look for better features before a fancier model.',
        then="change **Regression model** to *Decision tree* and press **Train model**. A different model does not bring back the missing information.",
        settings=dict(source="Kathmandu house prices (synthetic)", n=400, degree=1),
    ),
]
labs.things_to_try("regression", DEFAULTS, CASES)

side = st.sidebar
side.header("Data")
source = side.selectbox("Dataset", [*GENERATED, *TABLES], key="regression_source")
n = side.slider("Number of samples", 20, 400, step=10, key="regression_n")
noise = side.slider("Noise level", 0.0, 3.0, step=0.1, key="regression_noise") if source in GENERATED else None
seed = side.number_input("Random seed", 0, 999, key="regression_seed")
test_share = side.slider("Share kept for testing", 0.1, 0.5, step=0.05, key="regression_test_share")
side.header("Model")
kind = side.selectbox("Regression model", MODELS, key="regression_kind")
cfg = dict(source=source, n=n, noise=noise, seed=seed, test_share=test_share, kind=kind)
if kind.startswith("Polynomial"):
    cfg["degree"] = side.slider("Polynomial degree", 1, 15, key="regression_degree")
if kind == GD:
    cfg["rate"] = side.select_slider("Learning rate", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9, 1.2], key="regression_rate")
    cfg["epochs"] = side.slider("Epochs", 10, 3000, step=10, key="regression_epochs")
if kind == "Polynomial with ridge penalty":
    cfg["alpha"] = side.select_slider("Penalty strength", [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0], key="regression_alpha")
if kind == "Decision tree":
    cfg["depth"] = side.slider("Maximum depth", 1, 12, key="regression_depth")
if kind == "K-nearest neighbours":
    cfg["k"] = side.slider("Neighbours (k)", 1, 30, key="regression_k")
c = labs.trained("regression", cfg)

# ---- data
rng = np.random.default_rng(c["seed"])
if c["source"] in GENERATED:
    x = rng.uniform(0, 6, c["n"])
    y = GENERATED[c["source"]](x) + rng.normal(0, 1, c["n"]) * c["noise"]
    names = ("x", "y")
else:
    file, xc, yc, *names = TABLES[c["source"]]
    part = load(file).sample(c["n"], random_state=c["seed"])
    x, y = part[xc].to_numpy(float), part[yc].to_numpy(float)
x_train, x_test, y_train, y_test = train_test_split(x[:, None], y, test_size=c["test_share"], random_state=c["seed"])


def build(kind, c):
    def poly(final):
        return make_pipeline(
            StandardScaler(), PolynomialFeatures(c.get("degree", 3), include_bias=False), StandardScaler(), final
        )

    return {
        EXACT: lambda: poly(LinearRegression()),
        GD: lambda: poly(GradientDescent(c.get("rate", 0.1), c.get("epochs", 300))),
        "Polynomial with ridge penalty": lambda: poly(Ridge(c.get("alpha", 0.1))),
        "Decision tree": lambda: DecisionTreeRegressor(max_depth=c.get("depth", 3), random_state=0),
        "K-nearest neighbours": lambda: KNeighborsRegressor(min(c.get("k", 5), len(x_train))),
    }[kind]()


with st.spinner("Training"):
    model = build(c["kind"], c).fit(x_train, y_train)
gd = model[-1] if c["kind"] == GD else None
if gd is not None and gd.diverged_:
    st.error("The cost grew without limit. The learning rate is too high for these features. Lower it, or lower the degree.")
    st.stop()

train, test = regression_scores(y_train, model.predict(x_train)), regression_scores(y_test, model.predict(x_test))
for col, (label, key) in zip(st.columns(4), [("Test RMSE", "rmse"), ("Test MSE", "mse"), ("Test MAE", "mae"), ("Test R²", "r2")]):
    col.metric(label, f"{test[key]:.3f}", help=f"On training data: {train[key]:.3f}")
if test["rmse"] > 1.35 * train["rmse"]:
    st.warning(
        f"Test RMSE ({test['rmse']:.2f}) is well above training RMSE ({train['rmse']:.2f}). This looks like **overfitting**."
    )
elif train["r2"] < 0.4:
    st.warning(
        f"The model explains only {max(train['r2'], 0):.0%} of the variation even in training. It may be **underfitting**, or the data may be very noisy."
    )
else:
    st.success(f"Training RMSE {train['rmse']:.2f} and test RMSE {test['rmse']:.2f} are close.")

left, right = st.columns([3, 2])
grid = np.linspace(x.min(), x.max(), 400)
fig = go.Figure()
fig.add_scatter(x=x_train[:, 0], y=y_train, mode="markers", name="training", marker=dict(color=PALETTE[0]))
fig.add_scatter(x=x_test[:, 0], y=y_test, mode="markers", name="test", marker=dict(color=PALETTE[1], symbol="diamond", size=8))
fig.add_scatter(x=grid, y=model.predict(grid[:, None]), mode="lines", name="model", line=dict(color=PALETTE[2], width=3))
if c["source"] in GENERATED:
    fig.add_scatter(x=grid, y=GENERATED[c["source"]](grid), mode="lines", name="true curve", line=dict(color="grey", dash="dot"))
span = y.max() - y.min()
fig.update_yaxes(range=[y.min() - 0.3 * span, y.max() + 0.3 * span])
with left:
    labs.show(labs.layout(fig, "Fitted model", *names, height=460), "fit")
pred = model.predict(x_test)
lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
fig = go.Figure()
fig.add_scatter(x=lims, y=lims, mode="lines", name="perfect prediction", line=dict(color="grey", dash="dash"))
fig.add_scatter(x=y_test, y=pred, mode="markers", name="test points", marker=dict(color=PALETTE[1], symbol="diamond"))
with right:
    labs.show(labs.layout(fig, "Actual and predicted", "Actual", "Predicted", height=460), "actual")

if gd is not None:
    fig = labs.lines({"training cost": gd.history_}, "Cost at each step", "Epoch", "Mean squared error", height=320)
    fig.update_yaxes(type="log")
    labs.show(fig, "cost")
    exact = build(EXACT, c).fit(x_train, y_train)
    gap = train["mse"] / max(regression_scores(y_train, exact.predict(x_train))["mse"], 1e-12) - 1
    st.caption(
        f"Training error is {gap:.1%} above the exact least-squares solution. More epochs or a better learning rate close this gap."
    )

st.subheader("All five models on the same split")
rows = {}
for name in MODELS:
    m = build(name, c).fit(x_train, y_train)
    if name == GD and m[-1].diverged_:
        continue
    a, b = regression_scores(y_train, m.predict(x_train)), regression_scores(y_test, m.predict(x_test))
    rows[name] = {"Training RMSE": a["rmse"], "Test RMSE": b["rmse"], "Test R²": b["r2"]}
st.dataframe(pd.DataFrame(rows).T.sort_values("Test RMSE").style.format("{:.3f}"), width="stretch")
st.caption(
    "The model you chose uses your settings. The others use the same degree where it applies, and default settings elsewhere."
)
