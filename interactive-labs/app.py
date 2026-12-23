"""All seven labs in one app. Run:  streamlit run interactive-labs/app.py"""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

st.set_page_config(page_title="Data Mining and ML labs", layout="wide")

LABS = [
    ("regression", "Regression", "Week 3", "Fit lines and curves. See what the learning rate and the degree do."),
    ("neural-networks", "Neural networks", "Weeks 4 and 10", "Build a network, train it and watch the boundary bend."),
    ("classification", "Classification", "Weeks 1, 2, 3, 5 and 8", "Compare six classifiers and move the decision threshold."),
    ("clustering", "Clustering", "Week 6", "Run K-Means step by step, then try hierarchical clustering and DBSCAN."),
    ("association-rules", "Association rules", "Week 7", "Mine shopping receipts with your own limits."),
    ("model-evaluation", "Model evaluation", "Weeks 8 and 11", "ROC, precision-recall, cross-validation, imbalance and costs."),
    ("dimensionality-reduction", "Dimensionality reduction", "Week 9", "Compress data with PCA and draw it with t-SNE."),
]


def home():
    st.title("Data Mining and Machine Learning: interactive labs")
    st.markdown(
        "CC7184NI, MSc in Information Technology, Islington College. Change a control, watch what happens, and explain why."
    )
    st.markdown(
        "**How to use a lab:** guess first, change one thing at a time, and write down what you saw. "
        "**New here?** Open a lab and click case 1 in *Things to try*. It fills in every control and explains one idea in plain words."
    )
    columns = st.columns(2)
    for i, (page, lab) in enumerate(zip(pages, LABS)):
        with columns[i % 2].container(border=True):
            st.page_link(page, label=f"**{lab[1]}**")
            st.markdown(lab[3])
            st.caption(lab[2])
    st.caption("Datasets marked synthetic are invented for teaching. Their results say nothing about the real world.")


pages = [st.Page(HERE / folder / "app.py", title=title, url_path=folder) for folder, title, _, _ in LABS]
st.navigation({"Start": [st.Page(home, title="Home", default=True)], "Labs": pages}).run()
