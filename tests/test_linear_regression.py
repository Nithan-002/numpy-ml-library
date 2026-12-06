import numpy as np
from numpyml.linear_model import LinearRegression

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([20, 40, 60, 80, 100], dtype=float)

model = LinearRegression(learning_rate=0.01, n_iters=5000)
model.fit(X, y)

predictions = model.predict(np.array([6]))

print("Weights:", model.weights)
print("Bias:", model.bias)
print("Prediction for 6 hours:", predictions[0])

assert abs(predictions[0] - 120) < 1.0

print("Linear Regression test passed!")
