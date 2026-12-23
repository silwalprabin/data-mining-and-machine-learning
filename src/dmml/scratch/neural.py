"""The perceptron and a small multilayer network with backpropagation."""

from __future__ import annotations

import numpy as np

from .linear import sigmoid, softmax


class Perceptron:
    """Rosenblatt's perceptron for labels 0 and 1."""

    def __init__(self, learning_rate=1.0, epochs=20):
        self.learning_rate, self.epochs = learning_rate, epochs

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        self.coef_, self.intercept_, self.errors_ = np.zeros(X.shape[1]), 0.0, []
        for _ in range(self.epochs):
            mistakes = 0
            for xi, yi in zip(X, y):
                step = self.learning_rate * (yi - int(xi @ self.coef_ + self.intercept_ >= 0))
                self.coef_ += step * xi
                self.intercept_ += step
                mistakes += step != 0
            self.errors_.append(mistakes)
            if mistakes == 0:
                break
        return self

    def predict(self, X):
        return (np.asarray(X, float) @ self.coef_ + self.intercept_ >= 0).astype(int)


# name: (function of z, slope written in terms of z)
ACTIVATIONS = {
    "relu": (lambda z: np.maximum(0, z), lambda z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "linear": (lambda z: z, np.ones_like),
}


class MLP:
    """A fully connected classifier with softmax output and mini-batch training.

    Parameters
    ----------
    hidden : sizes of the hidden layers, e.g. (16, 8)
    activation : "relu", "tanh", "sigmoid" or "linear"
    optimizer : "sgd", "momentum" or "adam"
    dropout : share of hidden units switched off at each training step
    """

    def __init__(self, hidden=(16,), activation="relu", learning_rate=0.05, epochs=100, batch_size=32,
                 optimizer="sgd", dropout=0.0, l2=0.0, seed=42):  # fmt: skip
        self.hidden, self.activation, self.learning_rate = tuple(hidden), activation, learning_rate
        self.epochs, self.batch_size, self.optimizer = epochs, batch_size, optimizer
        self.dropout, self.l2, self.seed = dropout, l2, seed

    def _forward(self, X, rng=None):
        """Return the inputs z, the outputs a and the dropout masks of every layer."""
        act = ACTIVATIONS[self.activation][0]
        zs, activations, masks = [], [X], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = activations[-1] @ W + b
            zs.append(z)
            if i == len(self.W) - 1:
                activations.append(softmax(z))
                continue
            a = act(z)
            mask = np.ones_like(a)
            if rng is not None and self.dropout > 0:
                mask = (rng.random(a.shape) >= self.dropout) / (1 - self.dropout)
            masks.append(mask)
            activations.append(a * mask)
        return zs, activations, masks

    def gradients(self, X, y, rng=None):
        """Backpropagation: slope of the mean loss for every weight and bias."""
        slope = ACTIVATIONS[self.activation][1]
        zs, acts, masks = self._forward(X, rng)
        delta = acts[-1].copy()  # for softmax with cross-entropy, delta = p - y
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        dW, db = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            dW[i] = acts[i].T @ delta + self.l2 * self.W[i]
            db[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * masks[i - 1] * slope(zs[i - 1])
        return dW, db

    def initialise(self, n_features, n_classes):
        rng = np.random.default_rng(self.seed)
        sizes = [n_features, *self.hidden, n_classes]
        gain = 2.0 if self.activation == "relu" else 1.0  # He or Xavier scaling
        self.W = [rng.normal(0, np.sqrt(gain / m), (m, k)) for m, k in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(k) for k in sizes[1:]]
        return rng

    def loss(self, X, y):
        p = self.predict_proba(X)
        return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))

    def fit(self, X, y, X_val=None, y_val=None, on_epoch=None):
        X, y = np.asarray(X, float), np.asarray(y, int)
        rng = self.initialise(X.shape[1], int(y.max()) + 1)
        self.history_ = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        for epoch in range(self.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                batch = order[start : start + self.batch_size]
                dW, db = self.gradients(X[batch], y[batch], rng)
                step += 1
                for j, (p, g) in enumerate(zip(params, dW + db)):
                    if self.optimizer == "sgd":
                        p -= self.learning_rate * g
                    elif self.optimizer == "momentum":
                        m[j] = 0.9 * m[j] + g
                        p -= self.learning_rate * m[j]
                    elif self.optimizer == "adam":
                        m[j] = 0.9 * m[j] + 0.1 * g
                        v[j] = 0.999 * v[j] + 0.001 * g**2
                        m_hat, v_hat = m[j] / (1 - 0.9**step), v[j] / (1 - 0.999**step)
                        p -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
                    else:
                        raise ValueError(f"Unknown optimizer {self.optimizer!r}")
            self.history_["loss"].append(self.loss(X, y))
            self.history_["accuracy"].append(float(np.mean(self.predict(X) == y)))
            if X_val is not None:
                self.history_["val_loss"].append(self.loss(X_val, y_val))
                self.history_["val_accuracy"].append(float(np.mean(self.predict(X_val) == y_val)))
            if on_epoch:
                on_epoch(epoch + 1, self.epochs)
        return self

    def predict_proba(self, X):
        return self._forward(np.asarray(X, float))[1][-1]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
