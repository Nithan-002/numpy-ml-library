
import numpy as np


class KMeans:

    def __init__(self, n_clusters=3, max_iters=100, tol=1e-4, random_state=None):
        if not isinstance(n_clusters, (int, np.integer)) or isinstance(n_clusters, bool) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")

        if not isinstance(max_iters, (int, np.integer)) or isinstance(max_iters, bool) or max_iters < 1:
            raise ValueError("max_iters must be a positive integer.")

        if tol < 0:
            raise ValueError("tol cannot be negative.")

        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state

        self.centroids = None
        self.labels = None
        self.inertia = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] < self.n_clusters:
            raise ValueError("Number of samples must be at least n_clusters.")

        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        rng = np.random.default_rng(self.random_state)

        # Choose initial centroids randomly from the data
        indices = rng.choice(
            X.shape[0],
            size=self.n_clusters,
            replace=False
        )

        self.centroids = X[indices].copy()

        for _ in range(self.max_iters):

            # Calculate distances from points to centroids
            distances = np.linalg.norm(
                X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :],
                axis=2
            )

            # Assign each point to its nearest centroid
            labels = np.argmin(distances, axis=1)

            # Calculate updated centroids
            new_centroids = self.centroids.copy()

            for cluster in range(self.n_clusters):
                cluster_points = X[labels == cluster]

                if len(cluster_points) > 0:
                    new_centroids[cluster] = np.mean(
                        cluster_points,
                        axis=0
                    )

            # Check convergence
            shift = np.linalg.norm(new_centroids - self.centroids)

            self.centroids = new_centroids

            if shift <= self.tol:
                break

        # Store final assignments and inertia
        distances = np.linalg.norm(
            X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :],
            axis=2
        )

        self.labels = np.argmin(distances, axis=1)

        self.inertia = np.sum(
            (X - self.centroids[self.labels]) ** 2
        )

        return self

    def predict(self, X):
        if self.centroids is None:
            raise ValueError("Train the model before making predictions.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.centroids.shape[1]:
            raise ValueError("Unexpected number of features.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        distances = np.linalg.norm(
            X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :],
            axis=2
        )

        return np.argmin(distances, axis=1)

    def fit_predict(self, X):
        self.fit(X)
        return self.labels
