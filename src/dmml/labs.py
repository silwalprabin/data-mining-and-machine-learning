"""Shared pieces for the Streamlit labs: page set-up, toy data and Plotly charts."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer, make_blobs, make_circles, make_moons

from .datasets import load
from .viz import PALETTE

HEIGHT = 420
CLASS_NAMES = ["Class 0", "Class 1"]


def page(title: str, week: str, goal: str) -> None:
    """Title, linked weeks and the question to answer in this lab."""
    try:
        st.set_page_config(page_title=title, layout="wide")
    except st.errors.StreamlitAPIException:
        pass  # already set by the main app
    st.title(title)
    st.caption(f"Goes with {week}")
    st.markdown(f"**Goal:** {goal}")


@dataclass(frozen=True)
class Case:
    """One guided experiment: what it teaches and the settings it fills in.

    ``settings`` uses the short control names from the lab's ``DEFAULTS``. Leave
    out a control and the case puts it back to its default, so a case always
    gives the same page whatever the student changed before.
    """

    title: str
    idea: str  # the concept, in plain words
    data_in: str  # input: what the algorithm is given
    process: str  # processing: what it does with it
    output: str  # output: what comes out
    look: str  # what to look at on the page, and why it happens
    practice: str  # what to do in a real project
    then: str  # one more change for the student to make alone
    settings: dict = field(default_factory=dict)


def _fill(lab: str, values: dict) -> None:
    for name, value in values.items():
        st.session_state[f"{lab}_{name}"] = value
    st.session_state.pop(lab, None)  # labs with a "Train model" button train again straight away


def _open_case(lab: str, defaults: dict, case: Case, number: int) -> None:
    _fill(lab, defaults | case.settings)
    st.session_state[f"{lab}_case"] = number
    st.session_state[f"{lab}_clicks"] = st.session_state.get(f"{lab}_clicks", 0) + 1


def things_to_try(lab: str, defaults: dict, cases: list[Case]) -> None:
    """List the cases. A click fills in every control and explains the idea.

    Call this before any control is drawn. Each control takes its value from
    ``defaults`` through its key, which is ``lab``, an underscore and the short
    name. The first name in ``defaults`` must belong to a control that is always
    on the page.
    """
    for case in cases:
        if unknown := set(case.settings) - set(defaults):
            raise KeyError(f"{case.title}: no control called {sorted(unknown)}")
    chosen = st.session_state.get(f"{lab}_case")
    if f"{lab}_{next(iter(defaults))}" not in st.session_state:
        # First visit, or back from another page, where Streamlit has cleared the controls
        _fill(lab, defaults | (cases[chosen - 1].settings if chosen else {}))
    for name, value in defaults.items():  # controls that were hidden until now
        st.session_state.setdefault(f"{lab}_{name}", value)

    with st.expander("Things to try", expanded=True, icon=":material/science:"):
        st.markdown("**Click a case.** It fills in every control for you, runs the model and explains one idea.")
        menu, lesson = st.columns([2, 5], gap="medium")
        with menu:
            for i, case in enumerate(cases, 1):
                st.button(
                    f"{i}\\. {case.title}",  # without the backslash, some versions read "1." as a list and hide it
                    key=f"{lab}_case{i}",
                    type="primary" if i == chosen else "secondary",
                    width="stretch",
                    on_click=_open_case,
                    args=(lab, defaults, case, i),
                )
        with lesson:
            if chosen:
                _explain(cases[chosen - 1])
            else:
                st.info("Nothing chosen yet. Start with case 1, then work down the list.")


def _explain(case: Case) -> None:
    st.markdown(f"#### {case.title}")
    st.markdown(case.idea)
    for column, name, text in zip(
        st.columns(3),
        ("1. Input", "2. Processing", "3. Output"),
        (case.data_in, case.process, case.output),
    ):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            st.markdown(text)
    st.markdown(f"**Look at:** {case.look}")
    st.success(f"**Best practice:** {case.practice}", icon=":material/check_circle:")
    st.markdown(f"**Now you change one thing:** {case.then}")
    st.caption("Lost? Click the case again to put all its settings back.")


def tabs(lab: str, names: list[str]):
    """Tabs that a case can open, through a setting called ``tab``.

    Streamlit reads the default tab only when it first draws the tabs, and it
    reuses tabs it finds in the same place. So after each click they move into
    a container, or back out of it, which makes Streamlit draw them afresh.
    """
    clicks = st.session_state.get(f"{lab}_clicks", 0)
    drawn, inside = st.session_state.get(f"{lab}_tabs_drawn", (0, False))
    if clicks != drawn:
        inside = not inside
        st.session_state[f"{lab}_tabs_drawn"] = (clicks, inside)
    place = st.container() if inside else st
    return place.tabs(names, default=st.session_state[f"{lab}_tab"])


def trained(key: str, settings: dict) -> dict:
    """Show a "Train model" button and return the settings to train with.

    The first visit trains straight away. After that, moving a control does
    nothing until the button is pressed, so students can change several first.
    """
    pressed = st.sidebar.button("Train model", type="primary", width="stretch", key=f"{key}_train")
    if pressed or key not in st.session_state:
        st.session_state[key] = settings
    elif st.session_state[key] != settings:
        st.info("You changed the settings. Press **Train model** to see the effect.")
    return st.session_state[key]


# ---------------------------------------------------------------- data

SHAPES = ["Two moons", "Circles", "Two groups", "XOR (corners)"]


def make_shape(name: str, n: int, noise: float, seed: int):
    """Two-feature toy data with labels 0 and 1."""
    rng = np.random.default_rng(seed)
    if name == "Two moons":
        return make_moons(n, noise=noise, random_state=seed)
    if name == "Circles":
        return make_circles(n, noise=noise / 2, factor=0.45, random_state=seed)
    if name == "Two groups":
        return make_blobs(n, centers=[[-1, -1], [1, 1]], cluster_std=0.4 + 2 * noise, random_state=seed)
    X = rng.uniform(-1, 1, (n, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    return X + rng.normal(0, noise / 2, X.shape), y


@st.cache_data
def two_feature_table(name: str, n: int, seed: int):
    """Two readable columns from a table, for drawing decision boundaries."""
    if name == "Nepal loans (synthetic)":
        df = load("nepal_loans")
        cols, y = ["emi_to_income", "years_in_work"], "default"
        df = df.dropna(subset=cols)
        names = ("Monthly payment / income", "Years in work")
    elif name == "Nepal students (synthetic)":
        df = load("nepal_students")
        cols, y = ["attendance_pct", "internal_marks"], "dropped_out"
        names = ("Attendance (%)", "Internal marks")
    else:  # breast cancer, real
        data = load_breast_cancer(as_frame=True)
        df = data.frame.assign(malignant=1 - data.target)
        cols, y = ["mean radius", "mean texture"], "malignant"
        names = ("Mean radius", "Mean texture")
    df = df.sample(min(n, len(df)), random_state=seed)
    return df[cols].to_numpy(float), df[y].to_numpy(int), names


# ---------------------------------------------------------------- charts


def layout(fig, title, x="", y="", height=HEIGHT):
    fig.update_layout(
        title=title, xaxis_title=x, yaxis_title=y, height=height, margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", y=-0.2), colorway=PALETTE,
    )  # fmt: skip
    return fig


def show(fig, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key)


def lines(series: dict, title, x, y, xs=None, height=HEIGHT, log_x=False):
    """One line per entry in ``series``; pass ``xs`` for the shared x values."""
    fig = go.Figure()
    for i, (name, values) in enumerate(series.items()):
        a, b = values if isinstance(values, tuple) else (xs if xs is not None else np.arange(1, len(values) + 1), values)
        fig.add_scatter(
            x=a,
            y=b,
            name=name,
            mode="lines+markers" if len(b) < 25 else "lines",
            line=dict(color=PALETTE[i % len(PALETTE)], dash="solid" if i % 2 == 0 else "dash"),
        )
    if log_x:
        fig.update_xaxes(type="log")
    return layout(fig, title, x, y, height)


def boundary(score, X_train, y_train, X_test, y_test, title, names=("x1", "x2"), threshold=0.5):
    """Shade the plane by predicted probability, with the threshold as a line.

    ``score`` maps an (n, 2) array to the probability of class 1.
    """
    X = np.vstack([X_train, X_test])
    pad = 0.06 * (X.max(axis=0) - X.min(axis=0))
    gx = np.linspace(X[:, 0].min() - pad[0], X[:, 0].max() + pad[0], 90)
    gy = np.linspace(X[:, 1].min() - pad[1], X[:, 1].max() + pad[1], 90)
    grid = np.column_stack([a.ravel() for a in np.meshgrid(gx, gy)])
    z = score(grid).reshape(90, 90)
    fig = go.Figure()
    fig.add_contour(
        x=gx, y=gy, z=z, zmin=0, zmax=1, opacity=0.55, contours=dict(start=0, end=1, size=0.1), line_width=0,
        colorscale=[[0, "#0072B2"], [0.5, "#FFFFFF"], [1, "#D55E00"]], colorbar=dict(title="P(class 1)", thickness=12),
    )  # fmt: skip
    if z.min() < threshold < z.max():
        fig.add_contour(
            x=gx,
            y=gy,
            z=z,
            contours=dict(type="constraint", operation="=", value=threshold),
            line=dict(color="black", width=2),
            showscale=False,
            showlegend=False,
        )
    for part, a, b, symbol in (("training", X_train, y_train, "circle"), ("test", X_test, y_test, "diamond")):
        for c in (0, 1):
            fig.add_scatter(
                x=a[b == c, 0],
                y=a[b == c, 1],
                mode="markers",
                name=f"{CLASS_NAMES[c]}, {part}",
                marker=dict(
                    color=PALETTE[c], symbol=symbol, size=6 if part == "training" else 8, line=dict(color="white", width=0.7)
                ),
            )
    return layout(fig, title, *names, height=480)


def confusion(counts: dict, title="Confusion matrix"):
    """Heatmap from the dictionary given by ``evaluate.confusion_counts``."""
    m = np.array([[counts["TN"], counts["FP"]], [counts["FN"], counts["TP"]]])
    share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    label = np.array([["True negative", "False positive"], ["False negative", "True positive"]])
    text = [[f"{label[i, j]}<br><b>{m[i, j]}</b><br>{share[i, j]:.0%} of row" for j in (0, 1)] for i in (0, 1)]
    fig = go.Figure(
        go.Heatmap(
            z=share,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            zmin=0,
            zmax=1,
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return layout(fig, title, height=340)
