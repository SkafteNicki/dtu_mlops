"""Feature scaling."""


def min_max_scale(values: list[float]) -> list[float]:
    """Scale values linearly so that the smallest becomes 0 and the largest becomes 1.

    Args:
        values: The values to scale.

    Returns:
        The scaled values, in the same order.

    Raises:
        ValueError: If `values` is empty.
    """
    if not values:
        raise ValueError("values must not be empty")
    low, high = min(values), max(values)
    return [(value - low) / (high - low) for value in values]
