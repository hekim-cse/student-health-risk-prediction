import numpy as np

from student_health.weights import inverse_frequency_class_weights


def test_minority_class_receives_larger_weight() -> None:
    labels = np.array([0] * 8 + [1] * 2 + [2])
    weights = inverse_frequency_class_weights(labels, alpha=0.5)
    assert weights is not None
    assert weights[2] > weights[1] > weights[0]


def test_alpha_zero_disables_weights() -> None:
    assert inverse_frequency_class_weights(np.array([0, 1, 2]), alpha=0) is None
