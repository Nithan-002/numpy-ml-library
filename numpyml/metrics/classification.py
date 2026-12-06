
import numpy as np


def _validate_inputs(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Inputs must be 1D arrays.")

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Inputs must have equal, non-zero lengths.")

    return y_true, y_pred


def accuracy_score(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    return np.mean(y_true == y_pred)


def balanced_accuracy_score(y_true, y_pred):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    classes = np.unique(y_true)
    recalls = []

    for label in classes:
        mask = y_true == label
        recalls.append(np.mean(y_pred[mask] == label))

    return np.mean(recalls)


def f1_score(y_true, y_pred, average="binary", pos_label=1):
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    if average == "binary":
        tp = np.sum((y_true == pos_label) & (y_pred == pos_label))
        fp = np.sum((y_true != pos_label) & (y_pred == pos_label))
        fn = np.sum((y_true == pos_label) & (y_pred != pos_label))

        denominator = 2 * tp + fp + fn

        if denominator == 0:
            return 0.0

        return (2 * tp) / denominator

    if average == "macro":
        classes = np.unique(y_true)
        scores = []

        for label in classes:
            scores.append(
                f1_score(y_true, y_pred, average="binary", pos_label=label)
            )

        return np.mean(scores)

    raise ValueError("average must be 'binary' or 'macro'.")
