import numpy as np
import pandas as pd

from student_health.ensemble import cross_fitted_group_posterior, weighted_probability_blend


def test_weighted_probability_blend() -> None:
    first = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
    second = np.array([[0.5, 0.4, 0.1], [0.1, 0.6, 0.3]])
    blended = weighted_probability_blend([first, second], [0.6, 0.4])
    assert blended.shape == first.shape
    np.testing.assert_allclose(blended.sum(axis=1), 1.0)


def test_cross_fitted_group_posterior_is_valid_probability() -> None:
    frame = pd.DataFrame(
        {
            "bmi": [20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25],
            "sleep_quality": ["good", "bad"] * 6,
            "smoking_alcohol": ["none", "some", "none"] * 4,
        }
    )
    labels = np.array([0, 1, 2] * 4)
    probabilities = cross_fitted_group_posterior(
        frame,
        labels,
        feature_groups=[("bmi", "sleep_quality"), ("bmi",), ("smoking_alcohol",)],
        n_splits=2,
        seeds=(17, 42),
    )
    assert probabilities.shape == (12, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
