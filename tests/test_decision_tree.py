
import numpy as np
from numpyml.tree.decision_tree import DecisionTreeClassifier

# Training data
X = np.array([
    [1, 2],
    [2, 3],
    [3, 1],
    [6, 5],
    [7, 7],
    [8, 6]
])

y = np.array([0, 0, 0, 1, 1, 1])

# Create and train the model
model = DecisionTreeClassifier(max_depth=3)
model.fit(X, y)

# Make predictions
predictions = model.predict(X)

print("Actual labels:    ", y)
print("Predicted labels: ", predictions)

# Calculate accuracy
accuracy = np.mean(predictions == y)
print("Accuracy:", accuracy)

# Test predictions
assert np.array_equal(predictions, y)
assert accuracy == 1.0

print("Decision Tree test passed!")
