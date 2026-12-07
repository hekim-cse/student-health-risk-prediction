# 공개 모델링 및 검증 코드

[프로젝트 소개](../../README.md) | [실험 기록](../../docs/EXPERIMENTS.md) | [실행 안내](../../docs/RUN.md)

이 디렉터리는 팀 원본 개인 실험에서 대표 로직을 선별해 재구성한 공개 코드입니다.

## 코드 구성

| 파일 | 구현 범위 |
|---|---|
| [schema.py](schema.py) | 입력 열, 목표 클래스, ID 순서 검증 |
| [weights.py](weights.py) | 각 학습 Fold의 제곱근 역빈도 가중치 |
| [experiment.py](experiment.py) | StratifiedKFold 기반 CatBoost OOF 및 Test 확률 평균 |
| [metrics.py](metrics.py) | 확률 검증, Balanced Accuracy, 클래스별 Recall, 혼동 행렬 |
| [ensemble.py](ensemble.py) | 확률 혼합 및 학습 Fold 내부 Group Posterior 예제 |

## 구현 범위

공개 E001/E002 설정과 CatBoost 실행기를 이용해 대표 가중치 비교 실험을 실행할 수 있습니다.

README의 성능 수치는 과거 팀 원본 실험 기록을 기준으로 합니다. 재실행한 결과는 실행 과정에서 생성되는 평가 파일에서 확인할 수 있습니다.

E101의 공개 Group Posterior는 학습 Fold에서 클래스 빈도를 계산하는 개념 예제이며, 원본 클래스 사전확률 보정과 Test 추론을 포함한 전체 실행기는 팀 원본에 있습니다.

PyTorch, XGBoost, LightGBM의 원본 학습 코드는 이 개인 공개본에 포함하지 않았습니다.

**팀 원본 개인 구현**

- [PyTorch MLP 학습 코드](https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_periodic_embedding_mlp_kaggle.py)
- [TabM 학습 코드](https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_tabm_piecewise_kaggle.py)
- [Group Posterior 원본 실험 코드](https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_e101_confirmed_group_posterior_ensemble.py)

## 입력 및 출력 검증

모델 성능과 별도로 데이터 및 결과 파일의 형식이 올바른지 확인했습니다.

| 검증 대상 | 검증 내용 |
|---|---|
| 입력 스키마 | 필수 특성 및 목표값 확인 |
| ID | 학습 및 Test 데이터의 ID 고유성 확인 |
| 목표 클래스 | 정의되지 않은 클래스 검사 |
| 확률 배열 | Shape, 유한값, 0~1 범위, 행별 합계 검사 |
| 클래스 순서 | 학습 및 예측 결과에서 고정된 클래스 순서 사용 |
| 제출 형식 | Test ID와 제출 파일의 ID 순서 비교 |

원본 E057 실험에서는 참조 제출 파일과 SHA-256을 비교하는 검증을 추가로 수행했습니다.

**관련 공개 코드**

- [입력 스키마 검증](schema.py)
- [평가 지표 및 확률 배열 검증](metrics.py)
- [실험 실행 및 예측 결과 저장](../../scripts/run_experiment.py)

## 자동화 테스트

대회 데이터 없이 합성 입력만으로 다음 기능을 검증할 수 있도록 공개 코드에 테스트를 구성했습니다.

| 테스트 | 검증 내용 |
|---|---|
| [Class Weight](../../tests/test_weights.py) | 소수 클래스 가중치 및 가중치 미적용 설정 |
| [Schema](../../tests/test_schema.py) | 정상 스키마 및 잘못된 목표 클래스 검사 |
| [Metrics](../../tests/test_metrics.py) | 확률 검증, 평가 지표, 비정상 확률 합계 거절 |
| [Ensemble](../../tests/test_ensemble.py) | 확률 혼합 및 Group Posterior 출력 검증 |

GitHub Actions에서 Ruff 정적 검사와 pytest를 실행하도록 구성했습니다.

- [GitHub Actions 설정](../../.github/workflows/tests.yml)
- [GitHub Actions 실행 기록](https://github.com/hekim-cse/student-health-risk-prediction/actions)

자동화 테스트는 공개 핵심 코드의 동작을 검증하는 것으로, 전체 대회 데이터에서 모델을 다시 학습하거나 원본 실험 점수를 재현하는 테스트는 아닙니다.
