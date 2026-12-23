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
labs.things_to_try(
    [
        "Choose *Wave* and the exact solution. Raise the degree from 1 to 15 and compare training and test RMSE.",
        "Switch to gradient descent with degree 1. Try learning rates 0.001, 0.1 and 1.2. Read the cost curve each time.",
        "With degree 15, switch to the ridge penalty and raise its strength. What happens to the wiggles?",
        "Halve the number of samples. Does the best degree change?",
    ]
)

side = st.sidebar
side.header("Data")
source = side.selectbox("Dataset", [*GENERATED, *TABLES])
n = side.slider("Number of samples", 20, 400, 60, 10)
noise = side.slider("Noise level", 0.0, 3.0, 1.0, 0.1) if source in GENERATED else None
seed = side.number_input("Random seed", 0, 999, 1)
test_share = side.slider("Share kept for testing", 0.1, 0.5, 0.3, 0.05)
side.header("Model")
kind = side.selectbox("Regression model", MODELS)
cfg = dict(source=source, n=n, noise=noise, seed=seed, test_share=test_share, kind=kind)
if kind.startswith("Polynomial"):
    cfg["degree"] = side.slider("Polynomial degree", 1, 15, 3)
if kind == GD:
    cfg["rate"] = side.select_slider("Learning rate", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9, 1.2], 0.1)
    cfg["epochs"] = side.slider("Epochs", 10, 3000, 300, 10)
if kind == "Polynomial with ridge penalty":
    cfg["alpha"] = side.select_slider("Penalty strength", [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0], 0.1)
if kind == "Decision tree":
    cfg["depth"] = side.slider("Maximum depth", 1, 12, 3)
if kind == "K-nearest neighbours":
    cfg["k"] = side.slider("Neighbours (k)", 1, 30, 5)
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
fig.add_scatter(x=grid, y=model.predict(grid[:, None]), mode="lines", name="model", line=dict(color="black", width=3))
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
