"""대표 CatBoost OOF 실험을 실행한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from student_health.experiment import ExperimentConfig, run_catboost_oof
from student_health.schema import ID_COLUMN, TARGET_COLUMN, validate_competition_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    sample_submission = pd.read_csv(args.data_dir / "sample_submission.csv")
    validate_competition_schema(train, test, sample_submission)

    config = ExperimentConfig.from_json(args.config)
    report, oof, test_probabilities = run_catboost_oof(train, test, config)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.save(args.output_dir / "oof_probabilities.npy", oof)
    np.save(args.output_dir / "test_probabilities.npy", test_probabilities)

    predictions = np.asarray(report["class_names_in_probability_order"])[
        test_probabilities.argmax(axis=1)
    ]
    submission = sample_submission.loc[:, [ID_COLUMN, TARGET_COLUMN]].copy()
    submission[TARGET_COLUMN] = predictions
    submission.to_csv(args.output_dir / "submission.csv", index=False)
    print(json.dumps(report["oof"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
