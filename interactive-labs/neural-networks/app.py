"""Neural network lab. Run alone:  streamlit run interactive-labs/neural-networks/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from dmml import labs
from dmml.scratch import MLP
from dmml.viz import PALETTE

TABLES = ["Nepal students (synthetic)", "Breast cancer (real)"]

labs.page(
    "Neural network lab",
    "Weeks 4 and 10",
    "find the **smallest** network that separates the classes well on validation data.",
)
labs.things_to_try(
    [
        "*XOR* with 1 layer and 1 neuron, then 2, then 8. How many neurons does it need?",
        "Set the activation to *linear* and add layers. Why does the boundary stay straight?",
        "Use 4 layers of 32 neurons on 100 noisy samples for 300 epochs. Watch validation loss turn upwards.",
        "Keep that network and add dropout. Does the gap shrink?",
        "Compare SGD and Adam at learning rate 0.01. Then try SGD at 1.0.",
    ]
)

side = st.sidebar
side.header("Data")
source = side.selectbox("Dataset", [*labs.SHAPES, *TABLES])
n = side.slider("Number of samples", 60, 600, 250, 10)
noise = side.slider("Noise level", 0.0, 0.6, 0.2, 0.05) if source in labs.SHAPES else None
seed = side.number_input("Random seed", 0, 999, 1)
side.header("Network")
cfg = dict(
    source=source, n=n, noise=noise, seed=seed,
    layers=side.slider("Hidden layers", 1, 4, 2),
    neurons=side.slider("Neurons in each layer", 1, 32, 8),
    activation=side.selectbox("Activation function", ["relu", "tanh", "sigmoid", "linear"]),
    dropout=side.slider("Dropout", 0.0, 0.6, 0.0, 0.1),
)  # fmt: skip
side.header("Training")
cfg |= dict(
    optimizer=side.selectbox("Optimizer", ["adam", "sgd", "momentum"]),
    rate=side.select_slider("Learning rate", [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], 0.01),
    batch=side.select_slider("Batch size", [4, 8, 16, 32, 64, 128], 32),
    epochs=side.slider("Epochs", 10, 300, 100, 10),
)
c = labs.trained("network", cfg)

if c["source"] in labs.SHAPES:
    X, y = labs.make_shape(c["source"], c["n"], c["noise"], c["seed"])
    names = ("x1", "x2")
else:
    X, y, names = labs.two_feature_table(c["source"], c["n"], c["seed"])
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.35, stratify=y, random_state=c["seed"])
scaler = StandardScaler().fit(X_train)

bar = st.progress(0.0, "Training")
network = MLP(
    (c["neurons"],) * c["layers"],
    c["activation"],
    c["rate"],
    c["epochs"],
    c["batch"],
    c["optimizer"],
    c["dropout"],
    seed=c["seed"],
)
with np.errstate(all="ignore"):
    network.fit(
        scaler.transform(X_train), y_train, scaler.transform(X_val), y_val,
        on_epoch=lambda e, total: bar.progress(e / total, f"Epoch {e} of {total}") if e % 5 == 0 or e == total else None,
    )  # fmt: skip
bar.empty()
h = network.history_
if not np.isfinite(h["loss"][-1]):
    st.error("Training became unstable: the loss is no longer a number. Lower the learning rate.")
    st.stop()

weights = sum(w.size for w in network.W) + sum(b.size for b in network.b)
best = int(np.argmin(h["val_loss"])) + 1
for col, (label, value, note) in zip(
    st.columns(5),
    [
        ("Training accuracy", f"{h['accuracy'][-1]:.2f}", None),
        ("Validation accuracy", f"{h['val_accuracy'][-1]:.2f}", None),
        ("Training loss", f"{h['loss'][-1]:.3f}", None),
        ("Validation loss", f"{h['val_loss'][-1]:.3f}", f"Lowest at epoch {best}"),
        ("Weights and biases", weights, "Numbers the network has to learn"),
    ],
):
    col.metric(label, value, help=note)

baseline = max(np.mean(y_val), 1 - np.mean(y_val))
if h["val_loss"][-1] > 1.25 * min(h["val_loss"]) and best < 0.8 * c["epochs"]:
    st.warning(
        f"Validation loss was lowest at epoch {best} and has risen since. The network is **overfitting**. Try fewer epochs, fewer neurons or dropout."
    )
elif h["accuracy"][-1] < baseline + 0.1:
    st.warning(
        f"Training accuracy is close to always guessing one class ({baseline:.2f}). The network is **underfitting**. Try more neurons, more epochs or another learning rate."
    )
else:
    st.success("No strong sign of overfitting or underfitting. Could a smaller network do as well?")

left, right = st.columns(2)
with left:
    labs.show(
        labs.boundary(
            lambda q: network.predict_proba(scaler.transform(q))[:, 1],
            X_train,
            y_train,
            X_val,
            y_val,
            "What the network learned",
            names,
        ),
        "boundary",
    )

# ---- network drawing: thicker lines are stronger weights
sizes = [2, *network.hidden, 2]
fig = go.Figure()
place = [np.linspace(-(s - 1) / 2, (s - 1) / 2, s) / max(sizes) for s in sizes]
for i, w in enumerate(network.W):
    scale = np.abs(w).max() or 1
    strongest = np.argsort(-np.abs(w), axis=None)[:200]  # keep the drawing readable
    for a, b in zip(*np.unravel_index(strongest, w.shape)):
        fig.add_scatter(
            x=[i, i + 1],
            y=[place[i][a], place[i + 1][b]],
            mode="lines",
            hoverinfo="skip",
            showlegend=False,
            opacity=0.55,
            line=dict(width=0.2 + 3 * abs(w[a, b]) / scale, color=PALETTE[0] if w[a, b] > 0 else PALETTE[1]),
        )
for i, p in enumerate(place):
    label = "input" if i == 0 else "output" if i == len(place) - 1 else f"hidden {i}"
    fig.add_scatter(
        x=[i] * len(p),
        y=p,
        mode="markers",
        name=label,
        showlegend=False,
        marker=dict(size=14, color="white", line=dict(color="black", width=1.5)),
    )
fig.update_xaxes(
    tickvals=list(range(len(sizes))),
    ticktext=["Input", *[f"Hidden {i + 1}" for i in range(c["layers"])], "Output"],
    showgrid=False,
)
fig.update_yaxes(visible=False)
with right:
    labs.show(labs.layout(fig, "Network. Blue weights are positive, orange negative", height=480), "network")

left, right = st.columns(2)
with left:
    labs.show(
        labs.lines({"training": h["loss"], "validation": h["val_loss"]}, "Loss", "Epoch", "Cross-entropy", height=330), "loss"
    )
with right:
    labs.show(
        labs.lines({"training": h["accuracy"], "validation": h["val_accuracy"]}, "Accuracy", "Epoch", "Accuracy", height=330),
        "accuracy",
    )
st.caption(
    "This lab trains the from-scratch network in `src/dmml/scratch/neural.py`, the same one that Week 4 builds. Sizes and epochs are limited so that it stays quick."
)
