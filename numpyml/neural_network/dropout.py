import numpy as np


class Dropout:
    def __init__(self, rate=0.0, random_state=None):
        if not 0 <= rate < 1:
            raise ValueError("Dropout rate must be in [0, 1).")

        self.rate = rate
        self.rng = np.random.default_rng(random_state)
        self.mask = None

    def forward(self, X, training=True):
        if not training or self.rate == 0:
            self.mask = None
            return X

        keep_probability = 1 - self.rate

        self.mask = (
            self.rng.random(X.shape) < keep_probability
        ).astype(float) / keep_probability

        return X * self.mask

    def backward(self, gradient):
        if self.mask is None:
            return gradient

        return gradient * self.mask
