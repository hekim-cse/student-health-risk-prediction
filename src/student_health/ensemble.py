"""확률 앙상블과 누수 없는 Group Posterior Expert."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .metrics import validate_probability_matrix


def _normalize(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, None)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def weighted_probability_blend(
    probability_matrices: Sequence[np.ndarray],
    weights: Sequence[float],
) -> np.ndarray:
    """클래스 순서가 같은 확률 배열을 가중 평균한다."""

    if not probability_matrices or len(probability_matrices) != len(weights):
        raise ValueError("확률 배열과 가중치의 개수가 같아야 합니다")
    if any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise ValueError("가중치는 음수가 아니며 합이 0보다 커야 합니다")

    matrices = [validate_probability_matrix(matrix) for matrix in probability_matrices]
    if len({matrix.shape for matrix in matrices}) != 1:
        raise ValueError("모든 확률 배열의 shape이 같아야 합니다")
    normalized_weights = np.asarray(weights, dtype=np.float64) / sum(weights)
    blended = sum(
        weight * matrix
        for weight, matrix in zip(normalized_weights, matrices, strict=True)
    )
    return _normalize(blended)


def _group_keys(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Group feature가 없습니다: {sorted(missing)}")
    return frame.loc[:, columns].astype("string").fillna("__MISSING__").agg("\x1f".join, axis=1)


def cross_fitted_group_posterior(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    feature_groups: Sequence[Sequence[str]],
    n_splits: int = 7,
    seeds: Sequence[int] = (17, 42, 73),
    smoothing: float = 5.0,
) -> np.ndarray:
    """각 validation fold를 제외한 행으로 경험적 베이즈 후방확률을 만든다.

    Full OOF의 목표값을 직접 집계하지 않고 fold의 학습 부분만 사용하므로
    validation label leakage를 차단한다.
    """

    labels = np.asarray(labels, dtype=np.int64)
    if len(frame) != len(labels):
        raise ValueError("frame과 labels의 행 수가 다릅니다")
    if not feature_groups:
        raise ValueError("feature_groups가 비어 있습니다")
    if smoothing <= 0:
        raise ValueError("smoothing은 0보다 커야 합니다")

    n_classes = int(labels.max()) + 1
    group_keys = [_group_keys(frame, columns) for columns in feature_groups]
    seed_predictions: list[np.ndarray] = []

    for seed in seeds:
        oof = np.zeros((len(frame), n_classes), dtype=np.float64)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fit_indices, valid_indices in splitter.split(np.zeros(len(labels)), labels):
            prior = np.bincount(labels[fit_indices], minlength=n_classes).astype(np.float64)
            prior /= prior.sum()
            group_posteriors: list[np.ndarray] = []

            for keys in group_keys:
                fit_table = pd.DataFrame(
                    {"key": keys.iloc[fit_indices].to_numpy(), "label": labels[fit_indices]}
                )
                counts = (
                    fit_table.groupby(["key", "label"], observed=True)
                    .size()
                    .unstack(fill_value=0)
                    .reindex(columns=range(n_classes), fill_value=0)
                )
                rows = (
                    counts.reindex(keys.iloc[valid_indices])
                    .fillna(0)
                    .to_numpy(dtype=np.float64)
                )
                posterior = (rows + smoothing * prior) / (
                    rows.sum(axis=1, keepdims=True) + smoothing
                )
                group_posteriors.append(posterior)

            oof[valid_indices] = np.mean(group_posteriors, axis=0)
        seed_predictions.append(_normalize(oof))

    return _normalize(np.mean(seed_predictions, axis=0))
