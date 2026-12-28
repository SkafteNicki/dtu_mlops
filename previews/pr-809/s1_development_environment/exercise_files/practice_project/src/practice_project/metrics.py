"""Classification metrics for binary labels."""

from collections.abc import Sequence


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute the fraction of predictions that match the true labels.

    Args:
        y_true: True labels, each 0 or 1.
        y_pred: Predicted labels, each 0 or 1.

    Returns:
        The accuracy as a number between 0 and 1.

    Raises:
        ValueError: If the inputs are empty or have different lengths.
    """
    if len(y_true) != len(y_pred):
        msg = "y_true and y_pred must have the same length"
        raise ValueError(msg)
    if len(y_true) == 0:
        msg = "y_true and y_pred must not be empty"
        raise ValueError(msg)
    correct = sum(t == p for t, p in zip(y_true, y_pred, strict=True))
    return correct / len(y_true)
