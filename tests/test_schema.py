import pandas as pd
import pytest

from student_health.schema import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, validate_competition_schema


def make_train() -> pd.DataFrame:
    row = {column: 1.0 for column in NUMERIC_COLUMNS}
    row.update({column: "sample" for column in CATEGORICAL_COLUMNS})
    return pd.DataFrame([{**row, "id": 1, "health_condition": "at-risk"}])


def test_valid_schema_passes() -> None:
    validate_competition_schema(make_train())


def test_unknown_target_fails() -> None:
    train = make_train()
    train.loc[0, "health_condition"] = "unknown"
    with pytest.raises(ValueError, match="알 수 없는 목표 클래스"):
        validate_competition_schema(train)
