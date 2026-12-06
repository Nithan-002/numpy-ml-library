
import numpy as np
from numpyml.linear_model import PolynomialRegression

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = X ** 2

model = PolynomialRegression(
    degree=2,
    learning_rate=0.0001,
    n_iters=10000
)

model.fit(X, y)

predictions = model.predict(np.array([6]))

print("Prediction for x=6:", predictions[0])

assert abs(predictions[0] - 36) < 1.0

print("Polynomial Regression test passed!")
