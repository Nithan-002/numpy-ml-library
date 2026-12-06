
import numpy as np
from numpyml.neighbors.knn import KNNClassifier

# Training data
X = np.array([
    [1, 2],
    [2, 3],
    [3, 2],
    [6, 7],
    [7, 8],
    [8, 7]
])

y = np.array([0, 0, 0, 1, 1, 1])

# Create and train KNN
model = KNNClassifier(k=3)
model.fit(X, y)

# Predict training examples
predictions = model.predict(X)

print("Actual labels:   ", y)
print("Predicted labels:", predictions)

# Calculate accuracy
accuracy = np.mean(predictions == y)
print("Accuracy:", accuracy)

# Test a new point
new_prediction = model.predict(np.array([[2, 2]]))
print("Prediction for [2, 2]:", new_prediction[0])

assert np.array_equal(predictions, y)
assert new_prediction[0] == 0
assert accuracy == 1.0

print("KNN test passed!")
