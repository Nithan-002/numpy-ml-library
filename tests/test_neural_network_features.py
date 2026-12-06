import numpy as np

from numpyml.neural_network import NeuralNetwork


def main():
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([0, 1, 1, 0])

    configurations = [
        {"optimizer": "momentum"},
        {"optimizer": "rmsprop", "learning_rate": 0.01},
        {"optimizer": "adam", "learning_rate": 0.01},
        {
            "optimizer": "adam",
            "learning_rate": 0.01,
            "dropout_rate": 0.2
        },
        {
            "optimizer": "adam",
            "learning_rate": 0.01,
            "batch_normalization": True
        },
        {
            "optimizer": "adam",
            "learning_rate": 0.01,
            "dropout_rate": 0.2,
            "batch_normalization": True
        },
    ]

    for configuration in configurations:
        network = NeuralNetwork(
            [2, 8, 8, 1],
            n_iters=3000,
            random_state=42,
            **configuration
        )

        network.fit(X, y)

        probabilities = network.predict_proba(X)

        assert probabilities.shape == (4,)
        assert np.all(np.isfinite(probabilities))
        assert np.all((probabilities >= 0) & (probabilities <= 1))

        print(
            configuration,
            "Final loss:",
            network.loss_history[-1]
        )

    print("Neural network enhancement tests passed!")


if __name__ == "__main__":
    main()
