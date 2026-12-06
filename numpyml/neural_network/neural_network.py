
import numpy as np


class NeuralNetwork:

    def __init__(
        self,
        layer_sizes,
        learning_rate=0.1,
        n_iters=10000,
        random_state=None
    ):
        if len(layer_sizes) < 2:
            raise ValueError("Network must have at least input and output layers.")

        if any(
            not isinstance(size, (int, np.integer))
            or isinstance(size, bool)
            or size < 1
            for size in layer_sizes
        ):
            raise ValueError("All layer sizes must be positive integers.")

        if layer_sizes[-1] != 1:
            raise ValueError("This implementation supports one output neuron.")

        if learning_rate <= 0 or n_iters < 1:
            raise ValueError("Invalid training parameters.")

        self.layer_sizes = list(layer_sizes)
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.random_state = random_state

        self.weights = []
        self.biases = []
        self.loss_history = []

        self._initialize_parameters()

    def _initialize_parameters(self):
        rng = np.random.default_rng(self.random_state)

        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]

            # Xavier initialization
            limit = np.sqrt(6 / (fan_in + fan_out))

            weight = rng.uniform(
                -limit,
                limit,
                size=(fan_in, fan_out)
            )

            bias = np.zeros((1, fan_out))

            self.weights.append(weight)
            self.biases.append(bias)

    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def _forward(self, X):
        activations = [X]

        current = X

        for i in range(len(self.weights)):
            z = current @ self.weights[i] + self.biases[i]

            if i == len(self.weights) - 1:
                current = self._sigmoid(z)
            else:
                current = np.tanh(z)

            activations.append(current)

        return activations

    def _binary_cross_entropy(self, y, predictions):
        epsilon = 1e-12

        predictions = np.clip(
            predictions,
            epsilon,
            1 - epsilon
        )

        loss = -np.mean(
            y * np.log(predictions)
            + (1 - y) * np.log(1 - predictions)
        )

        return loss

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError("Input feature count does not match the network.")

        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if y.shape != (X.shape[0], 1):
            raise ValueError("y must contain one binary label per sample.")

        if X.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data must contain finite values.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("y must contain only 0 and 1.")

        n_samples = X.shape[0]

        self.loss_history = []

        for iteration in range(self.n_iters):

            # Forward propagation
            activations = self._forward(X)

            predictions = activations[-1]

            # Calculate loss
            loss = self._binary_cross_entropy(y, predictions)
            self.loss_history.append(loss)

            # Backpropagation
            delta = (predictions - y) / n_samples

            gradients_w = [None] * len(self.weights)
            gradients_b = [None] * len(self.biases)

            for layer in reversed(range(len(self.weights))):

                gradients_w[layer] = (
                    activations[layer].T @ delta
                )

                gradients_b[layer] = np.sum(
                    delta,
                    axis=0,
                    keepdims=True
                )

                if layer > 0:
                    delta = (
                        delta @ self.weights[layer].T
                    ) * (
                        1 - activations[layer] ** 2
                    )

            # Update parameters
            for layer in range(len(self.weights)):
                self.weights[layer] -= (
                    self.learning_rate * gradients_w[layer]
                )

                self.biases[layer] -= (
                    self.learning_rate * gradients_b[layer]
                )

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError("Unexpected number of input features.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        return self._forward(X)[-1].ravel()

    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).astype(int)
