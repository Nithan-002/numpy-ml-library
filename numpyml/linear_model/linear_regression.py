
import numpy as np


class LinearRegression:
    def __init__(self, learning_rate=0.01, n_iters=1000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2:
            raise ValueError("X must be a 1D or 2D array.")

        if y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have matching samples.")

        if X.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            y_predicted = X @ self.weights + self.bias

            dw = (2 / n_samples) * (X.T @ (y_predicted - y))
            db = (2 / n_samples) * np.sum(y_predicted - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict(self, X):
        if self.weights is None:
            raise ValueError("Train the model before making predictions.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[1] != len(self.weights):
            raise ValueError("Unexpected number of features.")

        return X @ self.weights + self.bias
