"""불균형 클래스 가중치 계산."""

from __future__ import annotations

import numpy as np


def inverse_frequency_class_weights(
    labels: np.ndarray,
    alpha: float = 0.5,
) -> dict[int, float] | None:
    """빈도의 역수에 alpha를 적용한 클래스 가중치를 계산한다.

    alpha=0이면 가중치를 사용하지 않는다. 프로젝트의 대표 가중 실험은
    alpha=0.5, 즉 제곱근 역빈도 가중치를 사용했다.
    """

    if not 0 <= alpha <= 1:
        raise ValueError("alpha는 0 이상 1 이하여야 합니다")
    if alpha == 0:
        return None

    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    n_classes = len(classes)
    return {
        int(label): float((total / (n_classes * count)) ** alpha)
        for label, count in zip(classes, counts, strict=True)
    }
