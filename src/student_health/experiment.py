"""CatBoost 기반 대표 OOF 실험 실행기."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .metrics import balanced_accuracy_report, validate_probability_matrix
from .schema import CATEGORICAL_COLUMNS, CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN
from .weights import inverse_frequency_class_weights


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    class_weight_alpha: float
    n_splits: int = 5
    random_seed: int = 42
    iterations: int = 1500
    depth: int = 8
    learning_rate: float = 0.05

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        with Path(path).open(encoding="utf-8") as file:
            return cls(**json.load(file))


def encode_target(target: pd.Series) -> np.ndarray:
    """클래스 순서를 고정해 모델과 제출 파일의 순서 불일치를 막는다."""

    mapping = {name: index for index, name in enumerate(CLASS_NAMES)}
    encoded = target.map(mapping)
    if encoded.isna().any():
        unknown = sorted(set(target[encoded.isna()]))
        raise ValueError(f"알 수 없는 목표 클래스: {unknown}")
    return encoded.to_numpy(dtype=np.int64)


def prepare_catboost_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.loc[:, FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_COLUMNS:
        prepared[column] = prepared[column].fillna("missing").astype(str)
    return prepared


def run_catboost_oof(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: ExperimentConfig,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Fold별 Class weight를 학습 데이터에서만 계산해 OOF 예측을 만든다."""

    try:
        from catboost import CatBoostClassifier
    except ImportError as error:
        raise RuntimeError("requirements.txt의 CatBoost를 설치해야 합니다") from error

    x_train = prepare_catboost_frame(train)
    x_test = prepare_catboost_frame(test)
    y = encode_target(train[TARGET_COLUMN])
    categorical_indices = [x_train.columns.get_loc(column) for column in CATEGORICAL_COLUMNS]

    oof = np.zeros((len(train), len(CLASS_NAMES)), dtype=np.float64)
    test_probabilities = np.zeros((len(test), len(CLASS_NAMES)), dtype=np.float64)
    splitter = StratifiedKFold(
        n_splits=config.n_splits,
        shuffle=True,
        random_state=config.random_seed,
    )
    fold_metrics: list[dict[str, object]] = []

    for fold, (fit_indices, valid_indices) in enumerate(splitter.split(x_train, y), start=1):
        weights = inverse_frequency_class_weights(y[fit_indices], config.class_weight_alpha)
        model = CatBoostClassifier(
            iterations=config.iterations,
            depth=config.depth,
            learning_rate=config.learning_rate,
            loss_function="MultiClass",
            eval_metric="MultiClass",
            class_weights=weights,
            random_seed=config.random_seed,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(
            x_train.iloc[fit_indices],
            y[fit_indices],
            cat_features=categorical_indices,
            eval_set=(x_train.iloc[valid_indices], y[valid_indices]),
            early_stopping_rounds=100,
            use_best_model=True,
        )
        valid_probabilities = validate_probability_matrix(
            model.predict_proba(x_train.iloc[valid_indices]),
            n_rows=len(valid_indices),
        )
        oof[valid_indices] = valid_probabilities
        test_probabilities += validate_probability_matrix(
            model.predict_proba(x_test),
            n_rows=len(test),
        ) / config.n_splits
        fold_metrics.append(
            {"fold": fold, **balanced_accuracy_report(y[valid_indices], valid_probabilities)}
        )

    report = {
        "experiment_id": config.experiment_id,
        "class_names_in_probability_order": list(CLASS_NAMES),
        "n_splits": config.n_splits,
        "random_seed": config.random_seed,
        "class_weight_alpha": config.class_weight_alpha,
        "oof": balanced_accuracy_report(y, oof),
        "folds": fold_metrics,
    }
    return report, validate_probability_matrix(oof), validate_probability_matrix(test_probabilities)
