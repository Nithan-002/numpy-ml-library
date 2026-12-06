import numpy as np
from numpyml.linear_model import LogisticRegression

# Training data
X = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([0, 0, 0, 1, 1, 1])

# Create and train model
model = LogisticRegression(
    learning_rate=0.1,
    n_iters=5000
)

model.fit(X, y)

# Check probabilities
probabilities = model.predict_proba(np.array([1, 6]))
print("Probabilities:", probabilities)

# Check predictions
predictions = model.predict(X)
print("Predictions:", predictions)

# Calculate accuracy
accuracy = np.mean(predictions == y)
print("Accuracy:", accuracy)

# Assertions
assert probabilities[0] < 0.5
assert probabilities[1] > 0.5
assert np.array_equal(predictions, y)
assert accuracy == 1.0

print("Logistic Regression test passed!")
