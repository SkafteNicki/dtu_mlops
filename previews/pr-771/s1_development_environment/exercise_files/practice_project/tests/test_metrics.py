import pytest

from practice_project.metrics import accuracy


def test_accuracy_perfect():
    assert accuracy([0, 1, 1, 0], [0, 1, 1, 0]) == 1.0


def test_accuracy_half():
    assert accuracy([0, 1, 1, 0], [1, 1, 0, 0]) == 0.5


def test_accuracy_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        accuracy([0, 1], [0])


def test_accuracy_empty():
    with pytest.raises(ValueError, match="empty"):
        accuracy([], [])
