# 데이터 준비

대회 데이터는 이 저장소에 포함하지 않습니다.

1. [Kaggle 대회 페이지](https://www.kaggle.com/competitions/playground-series-s6e7/data)에서 규칙에 동의합니다.
2. `train.csv`, `test.csv`, `sample_submission.csv`를 내려받습니다.
3. 로컬의 `data/raw/` 디렉터리에 세 파일을 배치합니다.

```text
data/
└── raw/
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

`data/`와 모든 CSV는 `.gitignore`에 포함되어 있습니다. Kaggle API를 사용할 경우 `kaggle.json` 역시 저장소에 추가하지 않습니다.

## 기대 스키마

- ID: `id`
- 목표값: `health_condition`
- 수치형 특성: `sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake`
- 범주형 특성: `diet_type`, `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol`, `gender`

공개 코드는 실행 전에 필수 열, ID 고유성, 목표 클래스, 제출 파일의 행 순서를 검사합니다.
