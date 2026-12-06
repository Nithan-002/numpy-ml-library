
import numpy as np
from numpyml.neural_network import NeuralNetwork

# XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 0])

# Create a dynamic neural network:
# 2 input neurons -> 4 hidden neurons -> 3 hidden neurons -> 1 output neuron
model = NeuralNetwork(
    layer_sizes=[2, 4, 3, 1],
    learning_rate=0.1,
    n_iters=20000,
    random_state=42
)

# Train
model.fit(X, y)

# Predict
probabilities = model.predict_proba(X)
predictions = model.predict(X)

print("Probabilities:", probabilities)
print("Predictions:", predictions)
print("Actual labels:", y)
print("Final loss:", model.loss_history[-1])

# Verify learning
assert np.array_equal(predictions, y), "Neural network failed to learn XOR."
assert len(model.weights) == 3
assert model.weights[0].shape == (2, 4)
assert model.weights[1].shape == (4, 3)
assert model.weights[2].shape == (3, 1)

print("Dynamic Neural Network test passed!")
