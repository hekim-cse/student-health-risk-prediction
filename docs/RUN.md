# 실행 및 테스트 안내

[프로젝트 소개](../README.md) | [데이터 준비](DATA.md) | [실험 기록](EXPERIMENTS.md)

## 공개 저장소 구성

```text
student-health-risk-prediction/
├── src/student_health/
│   ├── README.md
│   ├── schema.py
│   ├── weights.py
│   ├── metrics.py
│   ├── experiment.py
│   └── ensemble.py
├── configs/
├── scripts/
│   └── run_experiment.py
├── reports/
├── docs/
├── tests/
└── .github/workflows/
```

## 개발 환경 준비

프로젝트 설정상 Python 3.10 이상을 요구하며, GitHub Actions는 Python 3.11에서 검사와 테스트를 실행합니다.

아래 안내는 CI와 동일한 Python 3.11 사용을 권장합니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install -e .
```

[데이터 준비 안내](DATA.md)에 따라 Kaggle에서 직접 내려받은 대회 데이터를 `data/raw/`에 배치합니다.

## 대표 CatBoost 실험 실행

### 기준선 모델

```bash
python scripts/run_experiment.py \
  --data-dir data/raw \
  --config configs/e001_unweighted.json \
  --output-dir artifacts/e001_unweighted
```

### 클래스 가중치 모델

```bash
python scripts/run_experiment.py \
  --data-dir data/raw \
  --config configs/e002_weighted.json \
  --output-dir artifacts/e002_weighted
```

공개 실행기는 대표 CatBoost 실험을 재구성한 코드입니다.

실행 결과는 새로 생성된 metrics.json에서 확인하며, README의 성능 수치는 과거 팀 원본 실험 기록을 기준으로 작성했습니다.

PyTorch, XGBoost, LightGBM 및 후속 앙상블의 원본 실험은 [팀 원본 개인 실험 실행 문서](https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/README.md)를 참고해 주세요.

## 자동화 테스트 실행

대회 데이터 없이 합성 입력으로 테스트를 실행할 수 있습니다.

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

자동화 테스트는 스키마, 클래스 가중치, 확률 배열 및 앙상블 예제를 검증합니다.

[GitHub Actions 실행 기록](https://github.com/hekim-cse/student-health-risk-prediction/actions)

## 상세 문서

- [데이터 준비 및 스키마](DATA.md)
- [모델 평가 및 실험 기록](EXPERIMENTS.md)
- [대표 실험 결과 CSV](../reports/experiment_summary.csv)
- [공개 코드 설명](../src/student_health/README.md)

## 공개 범위 및 검증 한계

- 이 저장소는 팀 프로젝트에서 수행한 개인 모델링 경험과 핵심 구현을 확인할 수 있도록 구성한 선별 공개본입니다.
- CatBoost 대표 실험 실행기, 클래스 가중치, 스키마 및 확률 검증, Group Posterior 핵심 로직을 제공합니다.
- PyTorch 학습과 후속 앙상블의 원본 학습 코드 및 평가 기록은 팀 원본 저장소의 개인 실험 경로에서 확인할 수 있습니다.
- 대회 원본 데이터, 제출 파일, 외부 모델 확률 및 학습 가중치는 이 개인 공개본에 포함하지 않았습니다.
- OOF 및 Public Leaderboard 점수는 실제 임상 환경에서의 건강 위험 예측 성능이나 의학적 유효성을 의미하지 않습니다.
- 대회의 최종 순위와 Private Leaderboard 성능은 대표 성과에 포함하지 않았습니다.
