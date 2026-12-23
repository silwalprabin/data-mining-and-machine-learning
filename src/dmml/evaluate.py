"""Metrics written out by hand, and side-by-side model comparison."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import cross_validate


def confusion_counts(y_true, y_pred) -> dict[str, int]:
    """TP, FP, FN and TN for labels 0 and 1."""
    t, p = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    return {"TP": int((t & p).sum()), "FP": int((~t & p).sum()), "FN": int((t & ~p).sum()), "TN": int((~t & ~p).sum())}


def classification_scores(y_true, y_pred) -> dict[str, float]:
    """Accuracy, precision, recall, specificity and F1 from the four counts."""
    c = confusion_counts(y_true, y_pred)
    precision = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else 0.0
    recall = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else 0.0
    return {
        "accuracy": (c["TP"] + c["TN"]) / sum(c.values()),
        "precision": precision,
        "recall": recall,
        "specificity": c["TN"] / (c["TN"] + c["FP"]) if c["TN"] + c["FP"] else 0.0,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def regression_scores(y_true, y_pred) -> dict[str, float]:
    """MAE, MSE, RMSE and R-squared."""
    y, e = np.asarray(y_true, float), np.asarray(y_true, float) - np.asarray(y_pred, float)
    mse = float(np.mean(e**2))
    return {
        "mae": float(np.mean(np.abs(e))),
        "mse": mse,
        "rmse": mse**0.5,
        "r2": 1 - float((e**2).sum() / ((y - y.mean()) ** 2).sum()),
    }


def _scores_for(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compare_classifiers(models: dict, X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Fit each model once and score it on the same held-out rows (labels 0/1)."""
    rows = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        rows[name] = {
            **classification_scores(y_test, model.predict(X_test)),
            "roc_auc": metrics.roc_auc_score(y_test, _scores_for(model, X_test)),
            "fit_seconds": seconds,
        }
    return pd.DataFrame(rows).T


def compare_regressors(models: dict, X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Fit each model once and score it on the same held-out rows."""
    rows = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        rows[name] = {**regression_scores(y_test, model.predict(X_test)), "fit_seconds": seconds}
    return pd.DataFrame(rows).T


def cv_table(models: dict, X, y, cv=5, scoring="roc_auc") -> pd.DataFrame:
    """Cross-validated mean, spread and training score for each model."""
    rows = {}
    for name, model in models.items():
        r = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=True)
        rows[name] = {
            "train": r["train_score"].mean(),
            "validation": r["test_score"].mean(),
            "std": r["test_score"].std(),
            "gap": r["train_score"].mean() - r["test_score"].mean(),
            "fit_seconds": r["fit_time"].mean(),
        }
    return pd.DataFrame(rows).T
