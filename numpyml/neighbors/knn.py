
import numpy as np


class KNNClassifier:

    def __init__(self, k=3):
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer.")

        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2:
            raise ValueError("X must be a 1D or 2D array.")

        if y.ndim != 1 or len(X) != len(y):
            raise ValueError("X and y must have matching samples.")

        if len(y) == 0:
            raise ValueError("Training data cannot be empty.")

        if self.k > len(y):
            raise ValueError("k cannot be greater than the training sample count.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        self.X_train = X
        self.y_train = y

        return self

    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X):
        if self.X_train is None:
            raise ValueError("Train the model before making predictions.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Unexpected number of features.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        predictions = []

        for sample in X:
            distances = np.array([
                self._euclidean_distance(sample, train_sample)
                for train_sample in self.X_train
            ])

            nearest_indices = np.argsort(distances)[:self.k]
            nearest_labels = self.y_train[nearest_indices]

            labels, counts = np.unique(
                nearest_labels,
                return_counts=True
            )

            predictions.append(labels[np.argmax(counts)])

        return np.asarray(predictions)
