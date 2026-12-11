import pytest

from agent_safety.scaling import min_max_scale


def test_scale_range():
    assert min_max_scale([2.0, 4.0, 6.0]) == [0.0, 0.5, 1.0]


def test_scale_keeps_order():
    assert min_max_scale([3.0, 1.0, 2.0]) == [1.0, 0.0, 0.5]


def test_scale_empty():
    with pytest.raises(ValueError, match="empty"):
        min_max_scale([])
