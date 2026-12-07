# 학생 건강 위험도 예측

클래스 불균형이 큰 69만 건 규모의 표형 데이터에서 모델을 학습하고, 교차검증으로 개선 효과와 앙상블 채택 여부를 판단한 Kaggle 분류 프로젝트입니다.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

원본 개인 실험 사용 기술: XGBoost, LightGBM, PyTorch (MLP, TabM)

> [Kaggle Playground Series S6E7](https://www.kaggle.com/competitions/playground-series-s6e7) 팀 프로젝트에 합류해 수행한 개인 모델링 실험의 선별 공개본입니다.

[팀 원본 개인 실험 기록](https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/README.md)

## 개인 담당 범위

- 결측 처리 비교 및 클래스 가중치 실험
- CatBoost, XGBoost, LightGBM 모델링 및 PyTorch MLP, TabM 학습
- 학습 Fold 기반 데이터 증강 및 특성 생성
- OOF 기반 모델 평가, 앙상블 후보 검증 및 제출 결과 검사

## 주요 결과

| 주요 실험 | 결과 | 근거 |
|---|---|---|
| 클래스 가중치 | 동일 5-fold OOF Balanced Accuracy **87.28% → 94.11% (+6.83%p)** | [공개 요약 결과](reports/experiment_summary.csv) |
| 소수 클래스 분류 | fit 82.18% → 93.24%, unhealthy 80.40% → 93.39% | [가중치 적용 전][e001] / [적용 후][e002] |
| XGBoost 모델 개선 | 마스킹 증강 및 특성 추가로 E025 OOF 0.950178, 내부 OOF Target Encoding 추가로 E085 OOF **0.950687**. E025 대비 7개 Fold 모두 개선 | [E025][e025] / [E085][e085] |
| 모델 채택 판단 | 단독 성능이 개선된 E085도 기존 조합과의 3-Seed 혼합 검증에서 개선이 확인되지 않아 미채택. 초기 PyTorch MLP 및 TabM 후보도 같은 방식으로 검증 | [E086][e086] / [MLP 혼합][e072] / [TabM 혼합][e074] |

OOF(Out-of-Fold)는 각 Fold의 검증 데이터 예측을 모아 평가한 결과입니다.

## 실험 흐름

```mermaid
flowchart LR
    A["데이터 / Fold"] --> B["모델 학습"]
    B --> C["OOF 평가"]
    C --> D["혼합 검증"]
    D --> E["채택 판단"]
```

## 핵심 문제 해결

- **클래스 불균형:** 약 85.9%가 다수 클래스인 데이터에서 대회 지표 Balanced Accuracy와 전체 Accuracy를 함께 비교했습니다.
- **학습 데이터 개선:** 학습 Fold 내부에서 마스킹 증강을 수행하고, 내부 교차검증을 적용한 Target Encoding으로 학습 행의 자기 정답 참조를 제한했습니다.
- **모델 채택 판단:** 단독 점수만으로 모델을 추가하지 않고, 혼합 비중을 정하는 데이터와 평가 데이터를 분리해 3개 Seed에서 검증했습니다.

## 상세 문서

| 문서 | 내용 |
|---|---|
| [실험 결과 및 채택 판단](docs/EXPERIMENTS.md) | 가중치, XGBoost 개선, PyTorch 학습, 앙상블 검증 |
| [공개 코드 및 검증 구조](src/student_health/README.md) | OOF 실행기, 확률 검사, Group Posterior 예제 |
| [실행 및 테스트 안내](docs/RUN.md) | 환경 구성, 데이터 준비, 대표 실험 및 pytest 실행 |
| [데이터 스키마](docs/DATA.md) | 필수 열, ID, 대회 데이터 준비 |

[자동화 테스트 결과](https://github.com/hekim-cse/student-health-risk-prediction/actions)

## 공개 범위

이 개인 저장소에는 대표 CatBoost 학습 및 검증 코드와 실험 요약을 포함했습니다. XGBoost 및 PyTorch 등의 원본 학습 코드와 평가 기록은 팀 원본 저장소의 개인 실험 경로에서 확인할 수 있습니다.

공개 모델 확률을 활용한 E057의 OOF 및 Public Leaderboard 결과는 개인 단독 모델 학습 성과와 구분했습니다.

대회 원본 데이터, 학습 가중치 및 제출 파일은 이 개인 공개본에 포함하지 않았습니다.

[e001]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e001_catboost_p0/metrics.json

[e002]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e002_catboost_p0_weighted/metrics.json

[e025]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e025_xgboost_masked_augmentation/metrics.json

[e085]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e085_augmented_xgboost_exact_value_te/metrics.json

[e086]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e086_e057_augmented_exact_te_blend/metrics.json

[e072]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e072_periodic_embedding_mlp_blend/metrics.json

[e074]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e074_tabm_piecewise_blend/metrics.json
