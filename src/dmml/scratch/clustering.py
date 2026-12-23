"""Distance measures, K-Means, agglomerative clustering and DBSCAN."""

from __future__ import annotations

import numpy as np


def euclidean(A, B):
    """Straight-line distance between every row of A and every row of B."""
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))


def manhattan(A, B):
    """City-block distance: add up the difference along each axis."""
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    return np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)


DISTANCES = {"euclidean": euclidean, "manhattan": manhattan}


class KMeansScratch:
    """Lloyd's algorithm. ``steps_`` keeps the centroids and labels of each round.

    ``init``: "k-means++" spreads the first centroids out, "random" picks any rows.
    """

    def __init__(self, n_clusters=3, init="k-means++", max_iter=100, seed=42):
        self.n_clusters, self.init, self.max_iter, self.seed = n_clusters, init, max_iter, seed

    def _start(self, X, rng):
        if self.init == "random":
            return X[rng.choice(len(X), self.n_clusters, replace=False)]
        centres = [X[rng.integers(len(X))]]
        while len(centres) < self.n_clusters:
            d2 = euclidean(X, np.array(centres)).min(axis=1) ** 2
            p = d2 / d2.sum() if d2.sum() > 0 else None
            centres.append(X[rng.choice(len(X), p=p)])
        return np.array(centres)

    def fit(self, X):
        X = np.asarray(X, float)
        centres = self._start(X, np.random.default_rng(self.seed)).copy()
        self.steps_ = []
        for _ in range(self.max_iter):
            labels = euclidean(X, centres).argmin(axis=1)  # assignment step
            self.steps_.append((centres.copy(), labels))
            new = np.array([  # update step; an empty cluster keeps its centre
                X[labels == k].mean(axis=0) if (labels == k).any() else centres[k] for k in range(self.n_clusters)
            ])  # fmt: skip
            if np.allclose(new, centres):
                break
            centres = new
        self.cluster_centers_, self.labels_ = centres, euclidean(X, centres).argmin(axis=1)
        self.inertia_ = float(((X - centres[self.labels_]) ** 2).sum())
        self.n_iter_ = len(self.steps_)
        return self

    def predict(self, X):
        return euclidean(X, self.cluster_centers_).argmin(axis=1)


def agglomerative(X, n_clusters=2, linkage="average", metric="euclidean"):
    """Join the two closest groups again and again.

    ``linkage``: "single" (closest pair), "complete" (furthest pair) or "average".
    Returns ``labels, merges``; each merge is (members A, members B, distance).
    """
    combine = {"single": np.min, "complete": np.max, "average": np.mean}[linkage]
    D = DISTANCES[metric](X, X)
    groups = [[i] for i in range(len(D))]
    merges = []
    while len(groups) > n_clusters:
        best = (np.inf, 0, 1)
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d = combine(D[np.ix_(groups[i], groups[j])])
                if d < best[0]:
                    best = (d, i, j)
        d, i, j = best
        merges.append((groups[i].copy(), groups[j].copy(), float(d)))
        groups[i] = groups[i] + groups.pop(j)
    labels = np.empty(len(D), int)
    for k, members in enumerate(groups):
        labels[members] = k
    return labels, merges


class DBSCANScratch:
    """Density clustering. Label -1 means noise."""

    def __init__(self, eps=0.5, min_samples=5, metric="euclidean"):
        self.eps, self.min_samples, self.metric = eps, min_samples, metric

    def fit(self, X):
        near = [np.flatnonzero(row <= self.eps) for row in DISTANCES[self.metric](X, X)]
        core = np.array([len(n) >= self.min_samples for n in near])
        labels = np.full(len(near), -1)
        cluster = 0
        for i in range(len(near)):
            if labels[i] != -1 or not core[i]:
                continue
            labels[i] = cluster
            queue = list(near[i])
            while queue:  # spread outwards through core points
                j = queue.pop()
                if labels[j] == -1:
                    labels[j] = cluster
                    if core[j]:
                        queue.extend(near[j])
            cluster += 1
        self.labels_, self.core_sample_indices_ = labels, np.flatnonzero(core)
        return self
