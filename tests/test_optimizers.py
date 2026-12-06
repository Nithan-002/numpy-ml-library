import numpy as np

from numpyml.neural_network import SGD, Momentum, RMSProp, Adam


def test_optimizer(optimizer):
    parameter = np.array([1.0, 2.0])
    gradient = np.array([0.5, -0.5])

    original = parameter.copy()

    optimizer.update([parameter], [gradient])

    assert not np.allclose(parameter, original)
    assert np.all(np.isfinite(parameter))


def main():
    test_optimizer(SGD(learning_rate=0.1))
    test_optimizer(Momentum(learning_rate=0.1))
    test_optimizer(RMSProp(learning_rate=0.01))
    test_optimizer(Adam(learning_rate=0.01))

    print("All optimizer tests passed!")


if __name__ == "__main__":
    main()
