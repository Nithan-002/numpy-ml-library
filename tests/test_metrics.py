
import numpy as np

from numpyml.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)


# Regression metrics
y_true_reg = np.array([3, -0.5, 2, 7])
y_pred_reg = np.array([2.5, 0.0, 2, 8])

mae = mean_absolute_error(y_true_reg, y_pred_reg)
mse = mean_squared_error(y_true_reg, y_pred_reg)
r2 = r2_score(y_true_reg, y_pred_reg)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

assert np.isclose(mae, 0.5)
assert np.isclose(mse, 0.375)
assert np.isclose(r2, 0.948608137)


# Classification metrics
y_true_cls = np.array([0, 0, 0, 1, 1, 1])
y_pred_cls = np.array([0, 0, 1, 1, 1, 0])

accuracy = accuracy_score(y_true_cls, y_pred_cls)
balanced_accuracy = balanced_accuracy_score(y_true_cls, y_pred_cls)
f1 = f1_score(y_true_cls, y_pred_cls)

print("\nAccuracy:", accuracy)
print("Balanced Accuracy:", balanced_accuracy)
print("F1 Score:", f1)

assert np.isclose(accuracy, 4 / 6)
assert np.isclose(balanced_accuracy, 2 / 3)
assert np.isclose(f1, 2 / 3)

print("\nAll six metrics tests passed!")
