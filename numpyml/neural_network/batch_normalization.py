import numpy as np


class BatchNormalization:
    def __init__(self, n_features, momentum=0.9, epsilon=1e-8):
        if n_features < 1:
            raise ValueError("n_features must be positive.")
        if not 0 <= momentum < 1 or epsilon <= 0:
            raise ValueError("Invalid Batch Normalization parameters.")

        self.gamma = np.ones((1, n_features))
        self.beta = np.zeros((1, n_features))

        self.momentum = momentum
        self.epsilon = epsilon

        self.running_mean = np.zeros((1, n_features))
        self.running_var = np.ones((1, n_features))

        self.x_hat = None
        self.inverse_std = None
        self.batch_size = None

    def forward(self, X, training=True):
        if training:
            mean = np.mean(X, axis=0, keepdims=True)
            variance = np.var(X, axis=0, keepdims=True)

            self.inverse_std = 1 / np.sqrt(
                variance + self.epsilon
            )

            self.x_hat = (X - mean) * self.inverse_std
            self.batch_size = X.shape[0]

            self.running_mean = (
                self.momentum * self.running_mean
                + (1 - self.momentum) * mean
            )

            self.running_var = (
                self.momentum * self.running_var
                + (1 - self.momentum) * variance
            )

            return self.gamma * self.x_hat + self.beta

        x_hat = (
            (X - self.running_mean)
            / np.sqrt(self.running_var + self.epsilon)
        )

        return self.gamma * x_hat + self.beta

    def backward(self, gradient):
        if self.x_hat is None or self.batch_size is None:
            raise RuntimeError("Call forward(training=True) before backward.")

        dgamma = np.sum(
            gradient * self.x_hat,
            axis=0,
            keepdims=True
        )

        dbeta = np.sum(
            gradient,
            axis=0,
            keepdims=True
        )

        dx_hat = gradient * self.gamma

        dx = (
            self.inverse_std / self.batch_size
        ) * (
            self.batch_size * dx_hat
            - np.sum(dx_hat, axis=0, keepdims=True)
            - self.x_hat * np.sum(
                dx_hat * self.x_hat,
                axis=0,
                keepdims=True
            )
        )

        return dx, dgamma, dbeta
