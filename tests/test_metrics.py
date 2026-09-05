import numpy as np
import pytest

from student_health.metrics import balanced_accuracy_report, validate_probability_matrix


def test_probability_validation_and_report() -> None:
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    validate_probability_matrix(probabilities, n_rows=3)
    report = balanced_accuracy_report(np.array([0, 1, 2]), probabilities)
    assert report["balanced_accuracy"] == 1.0


def test_invalid_probability_sum_fails() -> None:
    with pytest.raises(ValueError, match="확률 합"):
        validate_probability_matrix(np.array([[0.4, 0.4, 0.4]]))
