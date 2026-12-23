"""Matplotlib plots shared by the notebooks. One look, colour-blind safe."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .paths import week

# Okabe-Ito colours, readable with the common forms of colour blindness
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F7F7F", "#000000"]


def style() -> None:
    """Apply the workshop style. Call once at the top of a notebook."""
    plt.rcParams.update(
        {
            "figure.figsize": (7, 4.2),
            "figure.dpi": 90,
            "savefig.dpi": 110,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "font.size": 10,
            "image.cmap": "Blues",
        }
    )


def save(fig, week_number: int, name: str) -> None:
    """Save a figure to ``week-NN/visualizations/name.png`` for the notes."""
    folder = week(week_number) / "visualizations"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", bbox_inches="tight", facecolor="white", metadata={"Software": None})


def decision_boundary(model, X, y, ax=None, title="", names=("x1", "x2"), steps=200):
    """Colour the plane by what ``model`` predicts, with the data on top."""
    X, y = np.asarray(X, float), np.asarray(y)
    ax = ax or plt.gca()
    pad = 0.08 * (X.max(axis=0) - X.min(axis=0))
    (x0, y0), (x1, y1) = X.min(axis=0) - pad, X.max(axis=0) + pad
    gx, gy = np.meshgrid(np.linspace(x0, x1, steps), np.linspace(y0, y1, steps))
    z = np.asarray(model.predict(np.column_stack([gx.ravel(), gy.ravel()]))).reshape(gx.shape)
    k = int(y.max()) + 1
    ax.contourf(gx, gy, z, levels=np.arange(k + 1) - 0.5, colors=PALETTE[:k], alpha=0.18)
    for c in range(k):
        ax.scatter(*X[y == c].T, s=16, color=PALETTE[c], edgecolor="white", linewidth=0.4, label=f"class {c}")
    ax.set(title=title, xlabel=names[0], ylabel=names[1])
    ax.grid(False)
    return ax


def confusion(matrix, labels, ax=None, title="Confusion matrix"):
    """Draw a confusion matrix with counts and row percentages."""
    m = np.asarray(matrix)
    ax = ax or plt.gca()
    share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    small = len(m) > 5
    for i in range(len(m)):
        for j in range(len(m)):
            text = f"{m[i, j]}" if small else f"{m[i, j]}\n{share[i, j]:.0%}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if share[i, j] > 0.55 else "black",
                fontsize=8 if small else 10,
            )
    ax.set_xticks(range(len(m)), labels, rotation=45 if small else 0, ha="right" if small else "center")
    ax.set_yticks(range(len(m)), labels)
    ax.set(xlabel="Predicted", ylabel="Actual", title=title)
    ax.grid(False)
    return ax


def learning_curves(history: dict, title="Training history"):
    """Loss and accuracy per epoch, for Keras history dicts or :class:`MLP`."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key in zip(axes, ("loss", "accuracy")):
        epochs = np.arange(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], label="training")
        if history.get("val_" + key):
            ax.plot(epochs, history["val_" + key], label="validation", linestyle="--")
        ax.set(xlabel="Epoch", ylabel=key.capitalize(), title=f"{title}: {key}")
        ax.legend()
    fig.tight_layout()
    return fig


def bars(names, values, ax=None, title="", xlabel="", fmt="{:.2f}"):
    """Horizontal bars with the value written at the end of each."""
    ax = ax or plt.gca()
    pos = np.arange(len(names))[::-1]
    ax.barh(pos, values, color=PALETTE[0])
    for p, v in zip(pos, values):
        ax.annotate(
            fmt.format(v),
            (v, p),
            xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=9,
        )
    ax.set_yticks(pos, names)
    ax.margins(x=0.15)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="y", visible=False)
    return ax


CMAP = ListedColormap(PALETTE)
