"""평가 지표와 확률 배열 검증."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score


def validate_probability_matrix(
    probabilities: np.ndarray,
    *,
    n_rows: int | None = None,
    n_classes: int = 3,
    atol: float = 1e-6,
) -> np.ndarray:
    """예측 확률의 shape, 유한값, 범위, 행 합계를 확인한다."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    expected_rows = probabilities.shape[0] if n_rows is None and probabilities.ndim == 2 else n_rows
    if probabilities.ndim != 2 or probabilities.shape != (expected_rows, n_classes):
        raise ValueError(
            f"확률 배열 shape 오류: actual={probabilities.shape}, "
            f"expected=({expected_rows}, {n_classes})"
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("확률 배열에 NaN 또는 Inf가 있습니다")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("확률은 0 이상 1 이하여야 합니다")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=atol):
        raise ValueError("각 행의 확률 합은 1이어야 합니다")
    return probabilities


def balanced_accuracy_report(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, object]:
    """전체 Accuracy와 클래스별 Recall을 함께 반환한다."""

    probabilities = validate_probability_matrix(
        probabilities,
        n_rows=len(y_true),
        n_classes=probabilities.shape[1],
    )
    predictions = probabilities.argmax(axis=1)
    labels = np.arange(probabilities.shape[1])
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "recall_by_class": recall_score(
            y_true,
            predictions,
            labels=labels,
            average=None,
            zero_division=0,
        ).tolist(),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=labels).tolist(),
    }
