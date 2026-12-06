import numpy as np

from .optimizers import create_optimizer
from .dropout import Dropout
from .batch_normalization import BatchNormalization


class NeuralNetwork:

    def __init__(
        self,
        layer_sizes,
        learning_rate=0.1,
        n_iters=10000,
        random_state=None,
        optimizer="sgd",
        dropout_rate=0.0,
        batch_normalization=False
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

        if not 0 <= dropout_rate < 1:
            raise ValueError("Dropout rate must be in [0, 1).")

        self.layer_sizes = list(layer_sizes)
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.random_state = random_state
        self.optimizer_name = optimizer
        self.dropout_rate = dropout_rate
        self.use_batch_normalization = batch_normalization

        self.rng = np.random.default_rng(random_state)

        self.weights = []
        self.biases = []
        self.loss_history = []

        self._initialize_parameters()

        self.optimizer = create_optimizer(
            optimizer,
            learning_rate
        )

        hidden_sizes = self.layer_sizes[1:-1]

        self.dropouts = [
            Dropout(dropout_rate)
            for _ in hidden_sizes
        ]

        self.batch_norms = [
            BatchNormalization(size) if batch_normalization else None
            for size in hidden_sizes
        ]

    def _initialize_parameters(self):
        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]

            limit = np.sqrt(6 / (fan_in + fan_out))

            weight = self.rng.uniform(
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

    def _forward(self, X, training=False):
        activations = [X]
        hidden_raw = []

        current = X
        hidden_index = 0

        for i in range(len(self.weights)):
            z = current @ self.weights[i] + self.biases[i]

            if i == len(self.weights) - 1:
                current = self._sigmoid(z)
            else:
                batch_norm = self.batch_norms[hidden_index]

                if batch_norm is not None:
                    z = batch_norm.forward(z, training=training)

                raw_activation = np.tanh(z)
                hidden_raw.append(raw_activation)

                current = self.dropouts[hidden_index].forward(
                    raw_activation,
                    training=training
                )

                hidden_index += 1

            activations.append(current)

        return activations, hidden_raw

    def _binary_cross_entropy(self, y, predictions):
        epsilon = 1e-12

        predictions = np.clip(
            predictions,
            epsilon,
            1 - epsilon
        )

        return -np.mean(
            y * np.log(predictions)
            + (1 - y) * np.log(1 - predictions)
        )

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
        n_layers = len(self.weights)

        self.loss_history = []

        # Reset optimizer state at the beginning of a new fit.
        self.optimizer = create_optimizer(
            self.optimizer_name,
            self.learning_rate
        )

        for iteration in range(self.n_iters):

            activations, hidden_raw = self._forward(
                X,
                training=True
            )

            predictions = activations[-1]

            loss = self._binary_cross_entropy(y, predictions)
            self.loss_history.append(loss)

            # Sigmoid + binary cross-entropy derivative.
            delta = (predictions - y) / n_samples

            gradients_w = [None] * n_layers
            gradients_b = [None] * n_layers

            gradients_gamma = []
            gradients_beta = []

            for layer in reversed(range(n_layers)):

                # Convert gradient through hidden-layer operations.
                if layer < n_layers - 1:
                    hidden_index = layer

                    delta = self.dropouts[hidden_index].backward(delta)

                    delta = delta * (
                        1 - hidden_raw[hidden_index] ** 2
                    )

                    batch_norm = self.batch_norms[hidden_index]

                    if batch_norm is not None:
                        delta, dgamma, dbeta = batch_norm.backward(delta)
                        gradients_gamma.insert(0, dgamma)
                        gradients_beta.insert(0, dbeta)

                gradients_w[layer] = (
                    activations[layer].T @ delta
                )

                gradients_b[layer] = np.sum(
                    delta,
                    axis=0,
                    keepdims=True
                )

                if layer > 0:
                    delta = delta @ self.weights[layer].T

            parameters = self.weights + self.biases
            gradients = gradients_w + gradients_b

            for batch_norm in self.batch_norms:
                if batch_norm is not None:
                    parameters.extend([batch_norm.gamma, batch_norm.beta])

            for dgamma, dbeta in zip(gradients_gamma, gradients_beta):
                gradients.extend([dgamma, dbeta])

            self.optimizer.update(parameters, gradients)

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError("Unexpected number of input features.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        activations, _ = self._forward(X, training=False)
        return activations[-1].ravel()

    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
