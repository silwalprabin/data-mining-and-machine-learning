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
DEFAULTS = dict(
    source="Two moons", n=250, noise=0.2, seed=1, layers=2, neurons=8, activation="relu", dropout=0.0,
    optimizer="adam", rate=0.01, batch=32, epochs=100,
)  # fmt: skip
CASES = [
    labs.Case(
        title="Start here: how a network learns",
        idea="A **neural network** is a chain of small calculators called **neurons**. Each one takes numbers in, multiplies them by **weights**, adds them up and passes the result on. Learning means finding good weights.",
        data_in="250 points in two moon shapes. Two numbers (x1, x2) enter the network. Each point has a known label, 0 or 1.",
        process="1. **Guess** the labels. 2. Measure the error (the **loss**). 3. Work backwards to see which weights caused it (**backpropagation**). 4. Correct them a little. Repeat for 100 **epochs**.",
        output="The probability of class 1 for any point on the map. This network has 2 hidden layers of 8 neurons: 114 numbers to learn.",
        look="The **loss** falls quickly and then levels off, and the border bends around the moons. Validation accuracy is about 94%.",
        practice="Always plot training and validation loss together. That one picture shows most training problems.",
        then="lower **Neurons in each layer** to 2 and press **Train model**. With so few neurons, the border becomes stiff.",
        settings={},
    ),
    labs.Case(
        title="One neuron is not enough",
        idea="One neuron can draw **one straight line**. Some problems need more than that. This one, called **XOR**, is a famous puzzle that the first simple networks could not solve.",
        data_in="250 points in four corners. Opposite corners have the same label.",
        process="Train a network with one hidden layer and only **1 neuron** in it.",
        output="Two areas divided by a straight border.",
        look="About 63% right, and the loss gets stuck. More training would not help, because the network is **too small** for the problem (underfitting).",
        practice="If training accuracy is poor and the loss has gone flat, give the network more neurons before you give it more epochs.",
        then="raise **Neurons in each layer** to 2 and press **Train model**. Better, but still not solved.",
        settings=dict(source="XOR (corners)", noise=0.1, layers=1, neurons=1),
    ),
    labs.Case(
        title="A few neurons work as a team",
        idea="Each neuron in the hidden layer draws its own line. The output layer **combines** the lines into a shape. More neurons can make richer shapes.",
        data_in="The same four corners as in case 2.",
        process="Still one hidden layer, but now with **8 neurons**: 42 numbers to learn instead of 7.",
        output="A map with all four corners in the right colour.",
        look="Accuracy jumps from about 63% to about 97%. Only the number of neurons changed.",
        practice="Look for the **smallest** network that solves the problem. It trains faster and has less room to memorise.",
        then="lower **Neurons in each layer** to 4 and press **Train model**. Is that already enough?",
        settings=dict(source="XOR (corners)", noise=0.1, layers=1, neurons=8),
    ),
    labs.Case(
        title="Deep but straight: no activation",
        idea="An **activation function** is a small bend added after each neuron. Without it, a stack of layers can be rewritten as **one** layer, so it can draw only a straight line.",
        data_in="250 points: a small circle inside a big one.",
        process="Train a large network, 4 layers of 16 neurons, with the activation set to **linear**, which means no bend at all.",
        output="An almost colourless map. The network gives everyone about 50%.",
        look="898 weights and accuracy no better than a coin. Depth is useless without the bends.",
        practice="Use **relu** in the hidden layers as a first choice. Keep linear for the last layer when you predict a number.",
        then="change **Activation function** to *tanh* and press **Train model**. The same network now solves the problem.",
        settings=dict(source="Circles", noise=0.1, layers=4, neurons=16, activation="linear"),
    ),
    labs.Case(
        title="Learning rate too small",
        idea="The **learning rate** is the size of each correction. If it is tiny, the network learns in the right direction but far too slowly.",
        data_in="The two circles again.",
        process="Train a normal network (2 layers of 8), but with a learning rate of **0.0003**.",
        output="A half-finished border and an accuracy of about 60%.",
        look="Both loss lines slope down **slowly and have not levelled off**. The network is not bad. It is not finished.",
        practice="If the loss is still falling at the last epoch, train for longer or raise the learning rate three to ten times.",
        then="raise **Epochs** to 300 and press **Train model**. It gets there, with three times the work.",
        settings=dict(source="Circles", noise=0.1, rate=0.0003),
    ),
    labs.Case(
        title="Learning rate too big",
        idea="If each correction is huge, the network jumps past the good answer again and again. It can even break itself and stop learning.",
        data_in="The two circles again.",
        process="The same network as in case 5, but with a learning rate of **1.0**.",
        output="One answer for everybody. Accuracy is 50%, the same as guessing.",
        look="The loss jumps around or sits near 0.7. For two equal classes, 0.69 is the loss of a pure guess.",
        practice="The learning rate is the first thing to tune. With *adam*, start near 0.001 to 0.01. If the loss jumps, divide it by 10.",
        then="lower **Learning rate** to 0.1 and press **Train model**. The problem is solved at once.",
        settings=dict(source="Circles", noise=0.1, rate=1.0),
    ),
    labs.Case(
        title="Learning by heart: overfitting",
        idea="A big network with few examples can **memorise** every one of them, noise included. It then does badly on anything new.",
        data_in="Only 100 noisy points: 65 for training and 35 for validation.",
        process="A big network, 4 layers of 32 neurons (3,330 weights), trained for 300 epochs. That is about 50 weights for each training point.",
        output="A twisted border that makes room for single noisy points.",
        look="Training loss falls to almost 0 while **validation loss climbs**. When the two lines move apart, the network has stopped learning and started memorising.",
        practice="Watch the validation loss, not the training loss. When it turns upwards, act: get more data, use a smaller network, add dropout or stop earlier.",
        then="raise **Number of samples** to 600 and press **Train model**. The gap gets smaller.",
        settings=dict(n=100, noise=0.4, layers=4, neurons=32, epochs=300, seed=3),
    ),
    labs.Case(
        title="Cure 1: dropout",
        idea="**Dropout** switches off random neurons at every training step. No neuron can rely on its neighbours, so the network has to learn patterns that hold in general.",
        data_in="The same 100 noisy points as in case 7.",
        process="The same big network, but **60%** of the hidden neurons are switched off at random in each step. All of them work again when it predicts.",
        output="A smoother border.",
        look="Training accuracy is lower than in case 7, and validation loss stays far below what it was there. The two lines stay **close together**.",
        practice="Common values are 0.2 to 0.5. Use dropout only when you see overfitting. In a network that underfits, it makes things worse.",
        then="lower **Dropout** to 0.20 and press **Train model**. Is a smaller dose enough here?",
        settings=dict(n=100, noise=0.4, layers=4, neurons=32, epochs=300, seed=3, dropout=0.6),
    ),
    labs.Case(
        title="Cure 2: stop at the right time",
        idea="In case 7 the network was at its best early on and then got worse. **Early stopping** means ending the training when validation loss stops improving.",
        data_in="The same 100 noisy points.",
        process="The same big network without dropout, but only **10 epochs** instead of 300.",
        output="A simple, sensible border, in a fraction of the time.",
        look="Validation accuracy is about 10 points **better** than in case 7, although the network trained 30 times less.",
        practice="Set a high number of epochs, watch the validation loss, stop when it has not improved for a while, and keep the best version.",
        then="raise **Epochs** to 100 and press **Train model**. Find the epoch where validation loss is lowest.",
        settings=dict(n=100, noise=0.4, layers=4, neurons=32, epochs=10, seed=3),
    ),
    labs.Case(
        title="A better way to walk: optimizers",
        idea="The **optimizer** decides how each correction is made. **SGD** takes plain steps. **Momentum** builds up speed. **Adam** also chooses a step size for each weight.",
        data_in="The two moons of case 1.",
        process="The same network and learning rate as in case 1, but trained with plain **SGD** instead of Adam.",
        output="A border that has only started to bend after 100 epochs.",
        look="Validation accuracy is about 82%, and the loss is still falling. Adam reached about 94% in the same number of epochs.",
        practice="Start with *adam*. Never compare optimizers at one learning rate only, because each has its own best value.",
        then="change **Optimizer** to *momentum* and press **Train model**. It catches up with Adam.",
        settings=dict(optimizer="sgd"),
    ),
]
labs.things_to_try("network", DEFAULTS, CASES)

side = st.sidebar
side.header("Data")
source = side.selectbox("Dataset", [*labs.SHAPES, *TABLES], key="network_source")
n = side.slider("Number of samples", 60, 600, step=10, key="network_n")
noise = side.slider("Noise level", 0.0, 0.6, step=0.05, key="network_noise") if source in labs.SHAPES else None
seed = side.number_input("Random seed", 0, 999, key="network_seed")
side.header("Network")
cfg = dict(
    source=source, n=n, noise=noise, seed=seed,
    layers=side.slider("Hidden layers", 1, 4, key="network_layers"),
    neurons=side.slider("Neurons in each layer", 1, 32, key="network_neurons"),
    activation=side.selectbox("Activation function", ["relu", "tanh", "sigmoid", "linear"], key="network_activation"),
    dropout=side.slider("Dropout", 0.0, 0.6, step=0.1, key="network_dropout"),
)  # fmt: skip
side.header("Training")
cfg |= dict(
    optimizer=side.selectbox("Optimizer", ["adam", "sgd", "momentum"], key="network_optimizer"),
    rate=side.select_slider("Learning rate", [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], key="network_rate"),
    batch=side.select_slider("Batch size", [4, 8, 16, 32, 64, 128], key="network_batch"),
    epochs=side.slider("Epochs", 10, 300, step=10, key="network_epochs"),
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
if h["accuracy"][-1] < baseline + 0.1:  # first, because a network that learned nothing cannot have overfitted
    st.warning(
        f"Training accuracy is close to always guessing one class ({baseline:.2f}). The network is **underfitting**. Try more neurons, more epochs or another learning rate."
    )
elif h["val_loss"][-1] > 1.25 * min(h["val_loss"]) and best < 0.8 * c["epochs"]:
    st.warning(
        f"Validation loss was lowest at epoch {best} and has risen since. The network is **overfitting**. Try fewer epochs, fewer neurons or dropout."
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
