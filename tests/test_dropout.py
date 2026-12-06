import numpy as np

from numpyml.neural_network import Dropout


def main():
    X = np.ones((100, 5))

    dropout = Dropout(rate=0.5, random_state=42)

    output = dropout.forward(X, training=True)

    assert output.shape == X.shape
    assert np.all(np.isfinite(output))
    assert np.any(output == 0)
    assert np.any(output == 2)

    gradient = np.ones_like(X)
    backward = dropout.backward(gradient)

    assert backward.shape == X.shape
    assert np.all(np.isfinite(backward))

    inference = dropout.forward(X, training=False)
    assert np.allclose(inference, X)

    print("Dropout test passed!")


if __name__ == "__main__":
    main()
