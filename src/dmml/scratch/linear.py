"""Linear, logistic and softmax regression trained with gradient descent."""

from __future__ import annotations

import numpy as np


def sigmoid(z):
    """Squash any number into the range 0 to 1."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def softmax(z):
    """Turn each row of scores into probabilities that add up to 1."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class LinearRegressionGD:
    """Least squares by batch gradient descent.

    Cost: J(w, b) = (1/n) * sum((y_hat - y)^2)
    ``history_`` keeps the cost after every step. Training stops early if the
    cost becomes infinite, which is what a learning rate that is too high does.
    """

    def __init__(self, learning_rate=0.1, epochs=500, l2=0.0):
        self.learning_rate, self.epochs, self.l2 = learning_rate, epochs, l2

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        self.coef_, self.intercept_ = np.zeros(d), 0.0
        self.history_, self.path_, self.diverged_ = [], [], False
        for _ in range(self.epochs):
            error = X @ self.coef_ + self.intercept_ - y
            cost = float(np.mean(error**2))
            if not np.isfinite(cost) or cost > 1e12:
                self.diverged_ = True
                break
            self.history_.append(cost)
            self.path_.append((self.intercept_, *self.coef_))
            self.coef_ = self.coef_ - self.learning_rate * (2 / n * X.T @ error + 2 * self.l2 * self.coef_)
            self.intercept_ -= self.learning_rate * 2 * error.mean()
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class LogisticRegressionGD:
    """Binary logistic regression. Labels must be 0 and 1."""

    def __init__(self, learning_rate=0.5, epochs=1000, l2=0.0):
        self.learning_rate, self.epochs, self.l2 = learning_rate, epochs, l2

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        self.coef_, self.intercept_, self.history_ = np.zeros(d), 0.0, []
        for _ in range(self.epochs):
            p = sigmoid(X @ self.coef_ + self.intercept_)
            q = np.clip(p, 1e-12, 1 - 1e-12)
            self.history_.append(float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))))
            error = p - y
            self.coef_ = self.coef_ - self.learning_rate * (X.T @ error / n + self.l2 * self.coef_)
            self.intercept_ -= self.learning_rate * error.mean()
        return self

    def predict_proba(self, X):
        p = sigmoid(np.asarray(X, float) @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


class SoftmaxRegressionGD:
    """Multiclass logistic regression. Labels must be 0, 1, 2, ..."""

    def __init__(self, learning_rate=0.5, epochs=1000):
        self.learning_rate, self.epochs = learning_rate, epochs

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        n, d = X.shape
        k = y.max() + 1
        self.coef_, self.intercept_, self.history_ = np.zeros((d, k)), np.zeros(k), []
        target = np.eye(k)[y]
        for _ in range(self.epochs):
            p = softmax(X @ self.coef_ + self.intercept_)
            self.history_.append(float(-np.mean(np.log(p[np.arange(n), y] + 1e-12))))
            error = p - target
            self.coef_ -= self.learning_rate * X.T @ error / n
            self.intercept_ -= self.learning_rate * error.mean(axis=0)
        return self

    def predict_proba(self, X):
        return softmax(np.asarray(X, float) @ self.coef_ + self.intercept_)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
