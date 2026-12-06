
import numpy as np


def _validate_inputs(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Inputs must be 1D arrays.")

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Inputs must have equal, non-zero lengths.")

    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("Inputs must contain only finite values.")

    return y_true, y_pred


def mean_absolute_error(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return np.mean(np.abs(y_true - y_pred))


def mean_squared_error(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return np.mean((y_true - y_pred) ** 2)


def r2_score(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_total == 0:
        return 1.0 if ss_res == 0 else 0.0

    return 1 - (ss_res / ss_total)
