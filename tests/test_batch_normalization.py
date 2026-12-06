import numpy as np

from numpyml.neural_network import BatchNormalization


def main():
    rng = np.random.default_rng(42)
    X = rng.normal(loc=5, scale=3, size=(100, 4))

    batch_norm = BatchNormalization(n_features=4)

    output = batch_norm.forward(X, training=True)

    assert output.shape == X.shape
    assert np.allclose(np.mean(output, axis=0), 0, atol=1e-6)
    assert np.allclose(np.var(output, axis=0), 1, atol=1e-5)

    gradient = np.ones_like(output)
    dx, dgamma, dbeta = batch_norm.backward(gradient)

    assert dx.shape == X.shape
    assert dgamma.shape == (1, 4)
    assert dbeta.shape == (1, 4)

    inference = batch_norm.forward(X, training=False)
    assert inference.shape == X.shape
    assert np.all(np.isfinite(inference))

    print("Batch Normalization test passed!")


if __name__ == "__main__":
    main()
