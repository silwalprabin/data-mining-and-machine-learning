"""Principal Component Analysis through the covariance matrix."""

from __future__ import annotations

import numpy as np


class PCAScratch:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)  # 1. centre
        cov = np.cov(X - self.mean_, rowvar=False)  # 2. covariance
        values, vectors = np.linalg.eigh(cov)  # 3. eigenvalues and eigenvectors
        order = values.argsort()[::-1]  # 4. largest first
        values, vectors = values[order], vectors[:, order]
        # an eigenvector may point either way; make its largest entry positive
        signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])])
        self.components_ = (vectors * signs).T[: self.n_components]
        self.explained_variance_ = values[: self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / values.sum()
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) @ self.components_.T  # 5. project

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return np.asarray(Z, float) @ self.components_ + self.mean_
