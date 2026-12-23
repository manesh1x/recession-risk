"""Logistic regression with an L2 penalty, fitted by Newton's method."""

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


class LogisticRegression:
    """Standardizes inputs, then solves for the weights. The intercept is not penalized."""

    def __init__(self, penalty: float = 1.0, max_iter: int = 50, tol: float = 1e-8):
        self.penalty = penalty
        self.max_iter = max_iter
        self.tol = tol

    def _design(self, X):
        Z = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        return np.column_stack([np.ones(len(Z)), Z])

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1
        A = self._design(X)
        ridge = self.penalty * np.eye(A.shape[1])
        ridge[0, 0] = 0
        w = np.zeros(A.shape[1])
        for _ in range(self.max_iter):
            p = sigmoid(A @ w)
            gradient = A.T @ (p - y) + ridge @ w
            hessian = (A * (p * (1 - p))[:, None]).T @ A + ridge
            step = np.linalg.solve(hessian, gradient)
            w -= step
            if np.abs(step).max() < self.tol:
                break
        self.weights_ = w
        return self

    def predict_proba(self, X):
        return sigmoid(self._design(X) @ self.weights_)
