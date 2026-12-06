import numpy as np


class Optimizer:
    def __init__(self, learning_rate=0.1):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        self.learning_rate = learning_rate

    def update(self, parameters, gradients):
        raise NotImplementedError


class SGD(Optimizer):
    def update(self, parameters, gradients):
        for parameter, gradient in zip(parameters, gradients):
            parameter -= self.learning_rate * gradient


class Momentum(Optimizer):
    def __init__(self, learning_rate=0.1, momentum=0.9):
        super().__init__(learning_rate)
        if not 0 <= momentum < 1:
            raise ValueError("Momentum must be between 0 and 1.")
        self.momentum = momentum
        self.velocity = None

    def update(self, parameters, gradients):
        if self.velocity is None:
            self.velocity = [np.zeros_like(p) for p in parameters]

        for i, (parameter, gradient) in enumerate(zip(parameters, gradients)):
            self.velocity[i] = (
                self.momentum * self.velocity[i] + gradient
            )
            parameter -= self.learning_rate * self.velocity[i]


class RMSProp(Optimizer):
    def __init__(self, learning_rate=0.001, rho=0.9, epsilon=1e-8):
        super().__init__(learning_rate)
        if not 0 <= rho < 1 or epsilon <= 0:
            raise ValueError("Invalid RMSProp parameters.")
        self.rho = rho
        self.epsilon = epsilon
        self.cache = None

    def update(self, parameters, gradients):
        if self.cache is None:
            self.cache = [np.zeros_like(p) for p in parameters]

        for i, (parameter, gradient) in enumerate(zip(parameters, gradients)):
            self.cache[i] = (
                self.rho * self.cache[i]
                + (1 - self.rho) * gradient ** 2
            )
            parameter -= (
                self.learning_rate * gradient
                / (np.sqrt(self.cache[i]) + self.epsilon)
            )


class Adam(Optimizer):
    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):
        super().__init__(learning_rate)

        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1 or epsilon <= 0:
            raise ValueError("Invalid Adam parameters.")

        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0

    def update(self, parameters, gradients):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in parameters]
            self.v = [np.zeros_like(p) for p in parameters]

        self.t += 1

        for i, (parameter, gradient) in enumerate(zip(parameters, gradients)):
            self.m[i] = (
                self.beta1 * self.m[i]
                + (1 - self.beta1) * gradient
            )
            self.v[i] = (
                self.beta2 * self.v[i]
                + (1 - self.beta2) * gradient ** 2
            )

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            parameter -= (
                self.learning_rate * m_hat
                / (np.sqrt(v_hat) + self.epsilon)
            )


def create_optimizer(name, learning_rate):
    optimizers = {
        "sgd": SGD,
        "momentum": Momentum,
        "rmsprop": RMSProp,
        "adam": Adam,
    }

    if not isinstance(name, str) or name.lower() not in optimizers:
        raise ValueError(
            "Optimizer must be 'sgd', 'momentum', 'rmsprop' or 'adam'."
        )

    return optimizers[name.lower()](learning_rate=learning_rate)
