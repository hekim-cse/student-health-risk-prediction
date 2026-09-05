"""대회 데이터 스키마와 입력 검증."""

from __future__ import annotations

import pandas as pd

ID_COLUMN = "id"
TARGET_COLUMN = "health_condition"

CLASS_NAMES = ("at-risk", "fit", "unhealthy")

NUMERIC_COLUMNS = (
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
)

CATEGORICAL_COLUMNS = (
    "diet_type",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "smoking_alcohol",
    "gender",
)

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def validate_competition_schema(
    train: pd.DataFrame,
    test: pd.DataFrame | None = None,
    sample_submission: pd.DataFrame | None = None,
) -> None:
    """필수 열, ID 고유성, 목표값을 검증한다."""

    expected_train = set(FEATURE_COLUMNS) | {ID_COLUMN, TARGET_COLUMN}
    if set(train.columns) != expected_train:
        missing = sorted(expected_train - set(train.columns))
        unexpected = sorted(set(train.columns) - expected_train)
        raise ValueError(f"train 스키마 불일치: missing={missing}, unexpected={unexpected}")

    if not train[ID_COLUMN].is_unique:
        raise ValueError("train의 id는 고유해야 합니다")
    if train[TARGET_COLUMN].isna().any():
        raise ValueError("train의 health_condition에는 결측값이 없어야 합니다")

    unknown_classes = set(train[TARGET_COLUMN].unique()) - set(CLASS_NAMES)
    if unknown_classes:
        raise ValueError(f"알 수 없는 목표 클래스: {sorted(unknown_classes)}")

    if test is None:
        return

    expected_test = set(FEATURE_COLUMNS) | {ID_COLUMN}
    if set(test.columns) != expected_test:
        missing = sorted(expected_test - set(test.columns))
        unexpected = sorted(set(test.columns) - expected_test)
        raise ValueError(f"test 스키마 불일치: missing={missing}, unexpected={unexpected}")
    if not test[ID_COLUMN].is_unique:
        raise ValueError("test의 id는 고유해야 합니다")

    if sample_submission is None:
        return
    if list(sample_submission.columns) != [ID_COLUMN, TARGET_COLUMN]:
        raise ValueError("sample_submission 열 순서는 id, health_condition이어야 합니다")
    if len(test) != len(sample_submission):
        raise ValueError("test와 sample_submission의 행 수가 다릅니다")
    if not test[ID_COLUMN].reset_index(drop=True).equals(
        sample_submission[ID_COLUMN].reset_index(drop=True)
    ):
        raise ValueError("test와 sample_submission의 id 순서가 다릅니다")
