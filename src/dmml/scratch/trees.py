"""Decision trees, bagging, AdaBoost and gradient boosting."""

from __future__ import annotations

import numpy as np


def entropy(y) -> float:
    """Disorder of a set of labels in bits. 0 means all the same."""
    _, counts = np.unique(np.asarray(y), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum()) + 0.0


def gini(y) -> float:
    """Chance that two random picks from the set have different labels."""
    _, counts = np.unique(np.asarray(y), return_counts=True)
    p = counts / counts.sum()
    return float(1 - (p**2).sum())


def information_gain(parent, children, impurity=entropy) -> float:
    """How much splitting ``parent`` into ``children`` reduces impurity."""
    n = len(parent)
    return impurity(parent) - sum(len(c) / n * impurity(c) for c in children)


def _variance(y) -> float:
    return float(np.var(y))


class DecisionTreeScratch:
    """CART-style binary tree. ``criterion``: "gini", "entropy" or "variance"."""

    def __init__(self, max_depth=3, min_samples_leaf=1, criterion="gini"):
        self.max_depth, self.min_samples_leaf, self.criterion = max_depth, min_samples_leaf, criterion

    def _leaf(self, y):
        if self.criterion == "variance":
            return {"value": float(np.mean(y)), "n": len(y)}
        labels, counts = np.unique(y, return_counts=True)
        return {"value": labels[counts.argmax()], "n": len(y)}

    def best_split(self, X, y):
        """Try every feature and every midpoint. Return (gain, feature, threshold)."""
        impurity = {"gini": gini, "entropy": entropy, "variance": _variance}[self.criterion]
        best = (0.0, None, None)
        parent, n = impurity(y), len(y)
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            for t in (values[:-1] + values[1:]) / 2:
                left = X[:, j] <= t
                k = left.sum()
                if min(k, n - k) < self.min_samples_leaf:
                    continue
                gain = parent - k / n * impurity(y[left]) - (n - k) / n * impurity(y[~left])
                if gain > best[0] + 1e-12:
                    best = (gain, j, t)
        return best

    def _grow(self, X, y, depth):
        node = self._leaf(y)
        if depth >= self.max_depth or len(np.unique(y)) == 1:
            return node
        gain, j, t = self.best_split(X, y)
        if j is None:
            return node
        left = X[:, j] <= t
        node.update(gain=gain, feature=j, threshold=float(t),
                    left=self._grow(X[left], y[left], depth + 1),
                    right=self._grow(X[~left], y[~left], depth + 1))  # fmt: skip
        return node

    def fit(self, X, y):
        self.tree_ = self._grow(np.asarray(X, float), np.asarray(y), 0)
        return self

    def _one(self, x):
        node = self.tree_
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["value"]

    def predict(self, X):
        return np.array([self._one(x) for x in np.asarray(X, float)])

    def text(self, names=None, node=None, indent=""):
        """The tree as readable if/else rules."""
        node = node or self.tree_
        if "feature" not in node:
            return f"{indent}predict {node['value']}  (n={node['n']})\n"
        name = names[node["feature"]] if names is not None else f"x{node['feature']}"
        deeper = indent + "    "
        return (
            f"{indent}if {name} <= {node['threshold']:.2f}:\n{self.text(names, node['left'], deeper)}"
            f"{indent}else:\n{self.text(names, node['right'], deeper)}"
        )


class BaggingScratch:
    """Many trees, each trained on a random sample with replacement, then a vote."""

    def __init__(self, n_estimators=15, max_depth=5, seed=42):
        self.n_estimators, self.max_depth, self.seed = n_estimators, max_depth, seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, len(X), len(X))
            self.trees_.append(DecisionTreeScratch(self.max_depth).fit(X[rows], y[rows]))
        return self

    def predict(self, X):
        votes = np.array([t.predict(X) for t in self.trees_])
        return np.array([np.bincount(col).argmax() for col in votes.T])


class AdaBoostStumps:
    """AdaBoost with one-split trees. Labels must be 0 and 1."""

    def __init__(self, n_estimators=30):
        self.n_estimators = n_estimators

    @staticmethod
    def _best_stump(X, s, w):
        best = (np.inf, 0, 0.0, 1)
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            for t in np.concatenate([[values[0] - 1], (values[:-1] + values[1:]) / 2]):
                pred = np.where(X[:, j] > t, 1, -1)
                error = w[pred != s].sum()
                for sign, e in ((1, error), (-1, 1 - error)):
                    if e < best[0] - 1e-12:
                        best = (e, j, t, sign)
        return best

    def fit(self, X, y):
        X, s = np.asarray(X, float), np.where(np.asarray(y) == 1, 1, -1)
        w = np.full(len(X), 1 / len(X))
        self.stumps_, self.weights_history_ = [], [w.copy()]
        for _ in range(self.n_estimators):
            error, j, t, sign = self._best_stump(X, s, w)
            alpha = 0.5 * np.log((1 - error + 1e-10) / (error + 1e-10))
            pred = sign * np.where(X[:, j] > t, 1, -1)
            w = w * np.exp(-alpha * s * pred)  # mistakes get heavier
            w /= w.sum()
            self.stumps_.append((alpha, j, t, sign, error))
            self.weights_history_.append(w.copy())
        return self

    def decision_function(self, X):
        X = np.asarray(X, float)
        return sum(a * sign * np.where(X[:, j] > t, 1, -1) for a, j, t, sign, _ in self.stumps_)

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class GradientBoostingScratch:
    """Gradient boosting for regression: each tree fits what is still wrong."""

    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=2):
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.base_ = float(y.mean())
        self.trees_, self.history_ = [], []
        current = np.full(len(y), self.base_)
        for _ in range(self.n_estimators):
            self.history_.append(float(np.mean((y - current) ** 2)))
            tree = DecisionTreeScratch(self.max_depth, criterion="variance").fit(X, y - current)
            current = current + self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        self.history_.append(float(np.mean((y - current) ** 2)))
        return self

    def staged_predict(self, X):
        out = np.full(len(X), self.base_)
        for tree in self.trees_:
            out = out + self.learning_rate * tree.predict(X)
            yield out

    def predict(self, X):
        *_, last = self.staged_predict(X)
        return last
