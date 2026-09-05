# 학생 건강 위험 예측

> 대규모 불균형 표형 데이터에서 OOF 기반 실험과 리더보드 과적합 통제를 수행한 머신러닝 프로젝트입니다.

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![데이터](https://img.shields.io/badge/학습_데이터-690%2C088행-6A5ACD)](#문제-정의)
[![OOF](https://img.shields.io/badge/OOF_Balanced_Accuracy-95.09%25-2E8B57)](#최종-결과)

## 한눈에 보기

69만 건 규모의 3-class 불균형 데이터에서 결측 처리, Class weighting, 교차검증, 확률 보정, 모델 앙상블을 비교했습니다. Public Leaderboard 점수만 좇지 않고 OOF 기반 일반화 성능과 리더보드 특화 후처리를 분리해 관리했습니다.

- 학습 데이터 **690,088행·13개 특성·3개 클래스**
- 5-Fold OOF Balanced Accuracy **87.28% → 95.09%, 7.81%p 개선**
- Class weighting 통제 실험만으로 **6.83%p 개선**
- CatBoost·XGBoost·LightGBM·RealMLP·FT-Transformer·TabM 비교
- OOF 기반 Blending·Routing·Stacking과 Multi-seed 안정성 검증
- 29-row Public-LB 보정 결과는 일반화 모델과 별도로 기록

> **이력서 요약:** 69만 건 규모의 3-class 불균형 학생 건강 데이터에서 Class weighting·결측 처리·교차검증·앙상블을 비교해 5-Fold OOF Balanced Accuracy를 87.28%에서 95.09%로 7.81%p 개선했습니다.

## 프로젝트 공개 범위

이 저장소는 Kaggle Playground Series S6E7 학생 건강 위험 예측 프로젝트의 실험 내용을 채용 검증이 가능한 형태로 선별한 공개 코드 저장소입니다. 스키마 검증, 불균형 가중치, OOF 학습, 확률 검증, Group Posterior 앙상블 등 핵심 로직은 재구성해 공개했습니다. 대회 데이터, 제출 파일, 학습 가중치, 외부 모델 확률, 팀 내부 자료는 포함하지 않습니다.

## 공개 코드 구성

```text
├── src/student_health/
│   ├── schema.py       # 입력 열·ID·목표 클래스 검증
│   ├── weights.py      # 제곱근 역빈도 Class weight
│   ├── metrics.py      # Balanced Accuracy와 확률 검증
│   ├── experiment.py   # CatBoost 5-Fold OOF 실행기
│   └── ensemble.py     # 확률 Blend와 Cross-fitted Group Posterior
├── scripts/
│   └── run_experiment.py
├── configs/            # E001·E002 실행 설정, E057·E101 감사 기록
├── reports/            # 대표 실험 결과표
├── docs/               # 데이터 준비와 실험 설명
└── tests/              # 합성 입력 기반 검증 테스트
```

## 실행 방법

Python 3.10 이상 환경에서 실행합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

[데이터 준비 안내](docs/DATA.md)에 따라 Kaggle에서 직접 내려받은 파일을 `data/raw/`에 배치합니다.

```bash
python scripts/run_experiment.py \
  --data-dir data/raw \
  --config configs/e002_weighted.json \
  --output-dir artifacts/e002_weighted
```

생성되는 `submission.csv`, OOF 확률, 모델 산출물은 모두 Git 추적에서 제외됩니다.

테스트는 대회 데이터 없이 합성 입력만으로 실행됩니다.

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

## 문제 정의

생활 습관과 건강 지표를 바탕으로 학생의 건강 위험을 3개 클래스로 분류하는 문제입니다.

| 항목 | 값 |
|---|---:|
| 학습 데이터 | **690,088행** |
| 입력 특성 | **13개** |
| 목표 클래스 | **3개** |
| 클래스 분포 | **약 85.9% / 8.4% / 5.8%** |
| 핵심 평가 지표 | **Balanced Accuracy** |

전체 Accuracy만 사용하면 약 85.9%를 차지하는 다수 클래스의 성능에 결과가 가려질 수 있습니다. 각 클래스의 재현율을 균형 있게 평가하기 위해 Balanced Accuracy를 핵심 지표로 사용했습니다.

## 담당 내용

- 결측값 삭제·대치·Missing indicator·Clipping·Native missing 처리 비교
- CatBoost와 XGBoost의 Class weight 및 확률 보정 실험
- CatBoost·XGBoost·LightGBM·RealMLP·FT-Transformer·TabM 비교
- OOF 예측의 모델별 불일치를 이용한 Blending·Routing·Stacking 실험
- Multi-seed 평가로 개선 효과와 Seed 변동성 분리
- 제출 전 확률 배열 Shape, 클래스 순서, 유한값, 행 합계, Checksum 검증
- 교차검증 기반 일반화 모델과 Public Leaderboard 전용 후처리 분리

## 실험 관리 방식

```mermaid
flowchart LR
    A[가설 1개 정의] --> B[Fold 기반 실험 실행]
    B --> C[OOF 예측과 평가 지표 저장]
    C --> D[소수 클래스 성능 비교]
    D --> E[Seed 안정성 확인]
    E --> F[일반화 모델 선정]
    F --> G[Public-LB 후처리는 별도 기록]
```

비공개 실험 저장소에서 **98개의 평가 결과 파일**을 확인했습니다. 실험 개수 자체를 성과로 사용하지 않고, 각 실험을 `가설–변경점–OOF 결과–판단` 구조로 기록했습니다.

## 최종 결과

### OOF 일반화 성능

| 실험 단계 | OOF Balanced Accuracy | 기준선 대비 개선 |
|---|---:|---:|
| Class weight 미적용 CatBoost | 0.8727679 | 기준선 |
| Class-weighted CatBoost | 0.9411009 | **6.8333%p** |
| 일반화 중심 모델 E057 | 0.9509178 | **7.8150%p** |
| 3-Seed·7-Fold Posterior Ensemble E101 | **0.9509383** | **7.8170%p** |

E101은 E057보다 약 **0.0020%p** 높았습니다. 차이가 매우 작기 때문에 큰 성능 향상으로 표현하지 않고 Seed·Fold 안정성을 확인한 점에 의미를 두었습니다.

### Public Leaderboard 결과

| 제출 방식 | Public LB | 해석 |
|---|---:|---|
| 일반화 중심 모델 | **0.95099** | OOF 성능과 유사한 결과 |
| 알려진 29개 행 보정 | **0.95305** | Public-LB 특화 후처리로 별도 관리 |

29개 행을 보정한 제출은 Public LB 점수를 높였지만 교차검증에서 검증된 일반화 성능으로 볼 수 없습니다. 따라서 대표 성능은 OOF 0.95094 또는 일반화 모델 Public LB 0.95099로 제시합니다.

## 핵심 문제 해결 경험

초기 Class weight 미적용 모델의 OOF Balanced Accuracy는 87.28%였습니다. 모델 복잡도를 높이기 전에 데이터와 평가 지표의 불일치를 먼저 해결하기 위해 Class weighting을 적용했고, 동일한 검증 구조에서 94.11%로 **6.83%p 개선**했습니다.

이후 결측 처리, 확률 보정, 모델별 오류 불일치, Multi-seed 앙상블을 순차적으로 검증하여 OOF 95.09%에 도달했습니다. 이를 통해 복잡한 모델을 추가하는 것보다 불균형 데이터에 맞는 학습 목표와 검증 기준을 먼저 설계하는 것이 더 큰 영향을 줄 수 있음을 확인했습니다.

## 제출 오류 방지

성능 실험과 별도로 다음 항목을 자동 검증해 잘못된 제출 파일 생성을 방지했습니다.

- 예측 확률 배열의 행·열 Shape
- 학습·검증·제출 단계의 클래스 순서
- NaN·Inf 등 비유한 값
- 각 행의 확률 합이 1인지 여부
- 입력·예측 파일 Checksum

## 한계와 해석 범위

- 대회의 최종 순위와 Private Leaderboard 점수는 이 문서에서 주장하지 않습니다.
- Public LB에는 표본 변동과 리더보드 특화 후처리의 영향이 포함될 수 있습니다.
- 팀 프로젝트이므로 실제 지원서에는 담당한 실험과 기여 범위를 구분해 작성합니다.
- 합성 대회 데이터 결과를 임상적·의학적 유효성으로 해석하지 않습니다.

## 자기소개서 활용 문장

> 전체 정확도가 다수 클래스에 가려질 수 있어 Balanced Accuracy와 OOF 예측을 판단 기준으로 고정했습니다. 결측 처리와 Class weighting만 바꾼 통제 실험에서 6.83%p 개선을 확인한 뒤, 모델별 오류 불일치를 활용한 앙상블과 Multi-seed 안정성 검증으로 OOF 95.09%를 달성했습니다. 알려진 29개 행을 보정한 Public LB 95.305%는 일반화 모델과 분리해 기록함으로써 검증 점수와 리더보드 특화 전략을 혼동하지 않았습니다.

---

이 저장소는 채용 과정에서 구현과 실험 근거를 검증할 수 있도록 구성한 선별 공개본입니다. 원본 데이터·제출 파일·학습 모델·외부 모델 확률·팀 내부 자료는 포함하지 않습니다.
