
import numpy as np
from .linear_regression import LinearRegression


class PolynomialRegression:

    def __init__(self, degree=2, learning_rate=0.0001, n_iters=10000):
        if degree < 1:
            raise ValueError("Degree must be at least 1.")

        self.degree = degree
        self.model = LinearRegression(
            learning_rate=learning_rate,
            n_iters=n_iters
        )

    def _transform(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        return np.concatenate(
            [X ** power for power in range(1, self.degree + 1)],
            axis=1
        )

    def fit(self, X, y):
        self.model.fit(self._transform(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self._transform(X))
