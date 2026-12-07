# 모델링 실험 및 채택 판단

[프로젝트 소개](../README.md) | [공개 코드 설명](../src/student_health/README.md) | [팀 원본 개인 실험 기록][original]

팀에 합류한 뒤 수행한 개인 모델링 실험입니다. 성능 수치는 팀 원본 실험 당시의 평가 기록을 기준으로 작성했으며, 개인 공개본의 재실행 결과와 구분합니다.

## 실험 근거 및 공개 범위

| 실험 | 개인 공개본 | 팀 원본 개인 실험 |
|---|---|---|
| E001 / E002 | 대표 결과 CSV, 실행 코드 및 설정 | [E001 평가][e001], [E002 평가][e002] |
| LightGBM / XGBoost | 이 문서의 요약 | [원본 실험 실행기][original-runner] |
| E023 / E025 / E085 | 이 문서의 요약 | [결측 처리][e023-code], [증강][e025-code], [Target Encoding][e085-code] |
| E086 | 이 문서의 요약 | [혼합 검증 코드][e086-code], [평가 결과][e086] |
| E071 / E073 | 이 문서의 요약 | [MLP 코드][mlp-code], [TabM 코드][tabm-code] |
| E072 / E074 | 이 문서의 요약 | [MLP 혼합 평가][e072], [TabM 혼합 평가][e074] |
| E057 | 조합 설정, 대표 결과 CSV | [원본 평가][e057], [결합 코드][e057-code] |
| E087 / E090 / E091 | 이 문서의 요약 | [후속 혼합 코드][e091-code], [원본 평가][e091] |
| E101 | 그룹 설정, 대표 결과 CSV, 핵심 개념 예제 | [원본 구현][e101-code], [원본 평가][e101] |

원본 코드와 평가 기록은 팀 저장소의 개인 실험 경로에 존재합니다.

이 개인 공개본에는 전체 원본 학습 코드, 대회 데이터, 외부 모델 확률, 제출 파일 및 학습 가중치를 복제하지 않았습니다.

## 데이터 및 평가 지표

### 문제 정의

생활 습관과 건강 지표를 바탕으로 학생의 건강 상태를 `at-risk`, `fit`, `unhealthy` 세 가지 클래스로 분류하는 문제입니다.

학습 데이터의 약 85.9%가 하나의 클래스에 속해 있어 전체 정확도가 높더라도 소수 클래스를 충분히 분류하지 못할 수 있었습니다.

| 클래스 | 데이터 수 | 비율 |
|---|---:|---:|
| at-risk | 592,561 | 85.87% |
| fit | 39,803 | 5.77% |
| unhealthy | 57,724 | 8.36% |
| 합계 | 690,088 | 100% |

팀에 합류한 뒤 다음 문제를 중심으로 개인 실험을 수행했습니다.

- 클래스 불균형에 따른 소수 클래스 분류 성능 개선
- 결측 처리, 특성 생성 및 모델 구조에 따른 성능 차이 검증
- 학습 데이터 증강 및 Target Encoding의 개선 효과 검증
- 새로운 모델을 앙상블에 추가했을 때 개선 효과가 유지되는지 확인

## 클래스 불균형과 전처리

### 결측 처리 비교

수치형 특성과 범주형 특성에 결측값이 포함되어 있어 모델별 결측값 처리 방식이 분류 성능에 미치는 영향을 비교했습니다.

| 전처리 방식 | 처리 방법 |
|---|---|
| P0 - Native | 수치형 NaN 유지, 범주형 결측을 별도 값으로 처리 |
| P1 - Median + Indicator | 학습 Fold의 중앙값으로 대치하고 결측 여부를 특성으로 추가 |
| P2 - Clipping | P1에 학습 Fold에서 계산한 0.5~99.5% 분위수 범위 적용 |

초기 전처리 비교 실험에서 중앙값, 분위수 및 One-Hot Encoding에 필요한 통계와 범주를 학습 Fold에서 적합하도록 구성했습니다.

초기 CatBoost 가중치 비교에서는 전처리 방식에 따른 영향을 분리하기 위해 두 실험 모두 P0를 사용했습니다.

### 클래스 가중치 적용

대회의 평가 지표인 Balanced Accuracy는 각 클래스의 재현율을 동일한 비중으로 평가합니다.

초기 모델은 전체 정확도가 96.69%였지만, 두 소수 클래스의 재현율은 각각 82.18%와 80.40%에 머물렀습니다.

모델 구조를 복잡하게 바꾸기 전에 학습 과정에서 소수 클래스의 분류 오류에 더 큰 가중치를 부여했습니다.

클래스별 가중치는 각 학습 Fold의 클래스 빈도를 기준으로 다음과 같이 계산했습니다.

```text
w(c) = (N / (K × n(c)))^α
```

- `N`: 학습 Fold 전체 표본 수
- `K`: 클래스 수
- `n(c)`: 클래스 c의 표본 수
- `α`: 가중치 강도

기준선은 `α=0`, 가중치 실험은 `α=0.5`를 적용했습니다.

**관련 공개 코드**

- [클래스 가중치 계산](../src/student_health/weights.py)
- [CatBoost OOF 실험 실행기](../src/student_health/experiment.py)
- [E001 무가중 실험 설정](../configs/e001_unweighted.json)
- [E002 가중치 실험 설정](../configs/e002_weighted.json)

### 동일 조건 통제 실험

클래스 가중치의 효과만 분리하기 위해 다음 조건을 동일하게 유지했습니다.

| 실험 조건 | 설정 |
|---|---|
| 모델 | CatBoostClassifier |
| 전처리 | P0 Native |
| 검증 | Stratified 5-fold |
| Random Seed | 42 |
| Iterations | 최대 1,500 |
| Depth | 8 |
| Learning Rate | 0.05 |

#### E001 vs. E002

| 평가 지표 | E001: 가중치 미적용 | E002: 가중치 적용 |
|---|---:|---:|
| Balanced Accuracy | 87.28% | **94.11%** |
| 전체 Accuracy | **96.69%** | 95.36% |
| at-risk Recall | **99.25%** | 95.69% |
| fit Recall | 82.18% | **93.24%** |
| unhealthy Recall | 80.40% | **93.39%** |

클래스 가중치를 적용하자 Balanced Accuracy는 **6.83%p 개선**되었습니다.

다수 클래스의 재현율과 전체 정확도는 일부 낮아졌지만 두 소수 클래스의 재현율은 각각 약 11.1%p와 13.0%p 개선되었습니다.

전체 정확도만 보면 확인하기 어려웠던 클래스별 성능 차이를 함께 기록하고, 가중치 적용에 따른 개선과 손실을 구분했습니다.

**원본 평가 기록**

- [E001 무가중 모델 평가][e001]
- [E002 클래스 가중치 모델 평가][e002]

### LightGBM 및 XGBoost 비교

동일한 P1 전처리와 Stratified 5-fold, Seed 42 조건에서 각 모델의 클래스 가중치 적용 효과를 별도로 비교했습니다.

| 모델 | 가중치 미적용 | 가중치 적용 |
|---|---:|---:|
| LightGBM | E004: 0.877538 | E005: **0.922741** |
| XGBoost | E006: 0.878144 | E008: **0.914898** |

평가 지표는 OOF Balanced Accuracy이며, 가중치 적용 실험에는 제곱근 역빈도 가중치(`α=0.5`)를 사용했습니다.

두 모델에서도 클래스 가중치 적용 후 Balanced Accuracy가 개선되었습니다.

CatBoost의 대표 통제 실험은 P0 전처리를 사용했으므로 위 P1 실험과 가중치 적용 결과만으로 모델의 우열을 단정하지 않았습니다.

**원본 코드 및 평가 기록**

- [원본 모델 실험 실행기][original-runner]
- LightGBM: [E004][e004] / [E005][e005]
- XGBoost: [E006][e006] / [E008][e008]

## XGBoost 모델 성능 개선

### 범주형 결측 토큰 - E023

수치형 결측값은 NaN 상태로 유지하면서 범주형 결측값을 학습 및 Test 데이터에서 동일한 별도 토큰으로 처리했습니다.

기존 E012 모델의 7-fold 분할, 모델 설정, 역빈도 클래스 가중치 및 검증 손실 설정은 유지했습니다.

학습 및 Test 데이터에 일관된 범주형 데이터 타입을 적용하기 위해 타깃 정보를 사용하지 않고 범주 목록을 공유했습니다.

| 실험 | OOF Balanced Accuracy |
|---|---:|
| E012 - 범주형 NaN 유지 | 0.949620828 |
| E023 - 범주형 결측 토큰 | **0.949969220** |

범주형 결측을 별도 범주로 처리하는 아이디어는 [Kaggle 공개 토론](https://www.kaggle.com/competitions/playground-series-s6e7/discussion/730132)을 참고했습니다.

**관련 근거:** [E023 구현 코드][e023-code] / [평가 기록][e023]

### 학습 Fold 기반 마스킹 증강 - E025

결측값이 포함된 데이터에 대한 학습 경험을 늘리기 위해 마스킹 증강을 적용했습니다.

기존 E023의 모델 설정과 클래스 가중치, 범주형 결측 토큰 및 7-fold 분할을 유지한 상태에서 다음 변경을 적용했습니다.

- 각 행에서 독립적으로 계산할 수 있는 규칙, 마진 및 결측 관련 특성 추가
- 결측이 없는 학습 행만 선택해 3회 복제
- 학습 Fold에서 관측된 결측 개수 분포를 반영한 증강
- 수면, 스트레스, 신체 활동 관련 특성의 마스킹 선택 가중치를 3배로 설정
- 마스킹한 행에서 파생 특성을 다시 생성

검증 Fold의 행은 증강 데이터 생성에 사용하지 않았습니다. 클래스 가중치도 증강 전 학습 Fold의 클래스 빈도를 기준으로 계산했습니다.

```mermaid
flowchart LR
    A["7-fold 분할"] --> B["학습 Fold"]
    A --> C["검증 Fold"]
    B --> D["마스킹 증강"]
    D --> E["모델 학습"]
    E --> F["평가"]
    C --> F
```

| 실험 | OOF Balanced Accuracy |
|---|---:|
| E023 - 범주형 결측 토큰 | 0.949969220 |
| E025 - 마스킹 증강 및 특성 추가 | **0.950177759** |

E025는 동일한 7개 Fold 중 6개에서 기존 E023보다 높은 점수를 기록했습니다.

마스킹 증강 및 특성 구성 아이디어는 [Kaggle 공개 토론](https://www.kaggle.com/competitions/playground-series-s6e7/discussion/730632)을 참고해 적용했습니다.

**관련 근거**

- [E025 구현 코드][e025-code]
- [E025 평가 기록][e025]

### XGBoost와 CatBoost 결합 - E026

E025의 XGBoost 예측 확률과 E022의 다중 Seed CatBoost 예측 확률을 결합했습니다.

| 모델 구성 | OOF Balanced Accuracy |
|---|---:|
| E025 - XGBoost | 0.950177759 |
| E026 - XGBoost 75%, CatBoost 25% | 0.950275049 |

다만 여러 혼합 비중을 평가한 뒤 선택한 결과이고 기반 모델들의 Fold 구성도 다릅니다.

따라서 동일 조건의 단일 모델 개선 성과와 구분하고, E026은 별도의 앙상블 후보로 기록했습니다.

**관련 근거:** [E026 혼합 평가 기록][e026]

### 내부 OOF Target Encoding - E085

E025의 마스킹 증강 및 특성 구성을 유지하면서 반복되는 입력값의 클래스 분포를 활용하는 Exact-value Target Encoding을 추가했습니다.

Target Encoding 과정에서 학습 행 자신의 정답이나 외부 검증 Fold의 정답을 직접 참조하지 않도록 외부 7-fold와 내부 5-fold 인코딩을 분리했습니다.

외부 학습 Fold의 원본 행에 catstat의 내부 5-fold OOF Target Encoding을 적용했습니다. 각 학습 행은 해당 내부 검증 Fold를 제외한 학습 데이터의 클래스 통계를 사용해 인코딩했습니다.

외부 검증 및 Test 데이터에는 외부 학습 Fold에서 학습한 매핑만 적용했습니다.

13개 원본 특성에 대해 클래스별 평균을 계산해 총 39개의 Target Encoding 특성을 생성했습니다.

| 데이터 구분 | Target Encoding 처리 방식 |
|---|---|
| 원본 학습 행 | 내부 5-fold OOF 인코딩 |
| 마스킹 증강 행 | Target Encoding 특성 39개를 NaN으로 유지 |
| 외부 검증 행 | 외부 학습 Fold의 매핑 적용 |
| Test 행 | 외부 학습 Fold의 매핑 적용 |

마스킹 증강 행의 Target Encoding 특성을 NaN으로 유지해 동일 원본에서 파생된 복제 행이 인코딩을 통해 타깃 정보를 참조할 위험을 줄였습니다.

```mermaid
flowchart LR
    A["외부 학습 Fold"] --> B["내부 5-fold OOF"]
    A --> C["마스킹 증강"]
    B --> D["원본 행 TE"]
    C --> E["증강 행 TE 제외"]
    D --> F["모델 학습"]
    E --> F
```

Target Encoding 알고리즘은 외부 라이브러리인 catstat를 활용했으며, 외부 교차검증 구조와의 연결, 증강 행 인코딩 제외 및 모델 학습 과정에 적용하는 작업을 담당했습니다.

#### 동일 검증 Fold 비교

| Fold | E023 | E025 | E085 |
|---|---:|---:|---:|
| 1 | 0.950229 | 0.950382 | 0.950948 |
| 2 | 0.952437 | 0.953051 | 0.953510 |
| 3 | 0.950856 | 0.951399 | 0.952076 |
| 4 | 0.948306 | 0.948476 | 0.948799 |
| 5 | 0.950602 | 0.950482 | 0.951287 |
| 6 | 0.949545 | 0.949611 | 0.949750 |
| 7 | 0.947809 | 0.947843 | 0.948437 |
| 전체 OOF | 0.949969220 | 0.950177759 | **0.950686625** |

E023, E025, E085에 사용한 7개 검증 Fold는 동일한 데이터 분할을 사용했습니다.

E085는 첫 3개 Fold의 사전 선별 조건을 통과해 나머지 Fold까지 평가했으며, 기존 E025 대비 7개 Fold 모두 성능이 개선됐습니다.

전체 OOF Balanced Accuracy는 약 **0.0509%p** 상승했습니다.

**관련 근거**

- [Exact-value Target Encoding 구현][target-encoding-code]
- [E085 학습 및 증강 파이프라인][e085-code]
- [E085 평가 기록][e085]

### E085의 앙상블 채택 검증 - E086

E085는 개인 XGBoost 계열 실험 중 높은 단독 성능을 기록했지만, 기존 앙상블을 개선하는지는 별도로 검증해야 했습니다.

E086에서 E085를 E057 조합에 0~50% 범위의 후보 비중으로 혼합하고 Seed 17, 42, 73의 7-fold 교차검증으로 평가했습니다.

| 검증 항목 | 결과 |
|---|---:|
| Seed 17 개선량 | -0.000061592 |
| Seed 42 개선량 | -0.000083203 |
| Seed 73 개선량 | -0.000054939 |
| 최종 혼합 비중 | 0% |

세 Seed 모두 기존 E057 조합보다 성능이 낮았으며 안정적으로 선택된 혼합 비중은 0%였습니다.

원본 실험 기록에서는 E085가 추가로 맞힌 표본이 기존 E057과 상당 부분 겹치고, 남은 오류가 소수 클래스 재현율에 불리하게 작용한 것으로 해석했습니다.

따라서 단독 성능이 개선된 모델이었지만 기존 앙상블에는 채택하지 않았으며 새로운 제출 후보로 선정하지 않았습니다.

**관련 근거**

- [E086 혼합 검증 코드][e086-code]
- [E086 평가 기록][e086]

## PyTorch 모델 학습

### 새로운 모델을 추가한 이유

트리 기반 모델과 다른 방식으로 수치형 및 범주형 특성을 표현하는 신경망을 학습했습니다.

단독 성능뿐 아니라 기존 모델이 잘못 분류한 표본에서 새로운 모델이 보완적인 예측을 제공할 수 있는지 확인하려는 목적이었습니다.

### MLP와 TabM 학습

Kaggle GPU 환경에서 PyTorch를 사용해 두 가지 모델을 학습했습니다.

#### Periodic Embedding MLP - E071

- 수치형 특성에 학습 가능한 주기 임베딩 적용
- 범주형 특성에 임베딩 적용
- 수치형 결측 여부를 별도 입력으로 구성
- 학습 Fold의 역빈도(α=1) 클래스 가중 손실 적용
- Early Stopping으로 학습 종료 시점 결정

[MLP 학습 코드][mlp-code] / [E071 평가 결과][e071]

#### TabM - E073

- 공식 TabM 모델 활용
- 수치형 특성에 64-bin Piecewise Linear Embedding 적용
- 각 학습 Fold에서 수치형 임베딩 구간 계산
- 16개 내부 멤버를 사용하는 파라미터 효율적 TabM 구조 적용
- 학습 Fold의 역빈도(α=1) 클래스 가중 손실 적용

[TabM 학습 코드][tabm-code] / [E073 평가 결과][e073]

두 모델 모두 동일한 3-fold 분할과 Seed 2026 조건에서 학습했습니다.

초기 CatBoost 통제 실험의 제곱근 역빈도 가중치(α=0.5)와 달리 두 PyTorch 모델은 역빈도 가중치(α=1)를 사용했습니다.

### 모델별 OOF 결과

평가 지표: Balanced Accuracy

| 모델 | Fold 1 | Fold 2 | Fold 3 | 전체 OOF |
|---|---:|---:|---:|---:|
| Periodic Embedding MLP | 0.948776 | 0.946412 | 0.948220 | 0.947803 |
| TabM | 0.950379 | 0.948538 | 0.949520 | **0.949479** |

TabM이 단독 모델 평가에서 앞섰지만 높은 단독 점수가 기존 앙상블에 대한 개선을 보장하지는 않는다고 판단했습니다.

이를 확인하기 위해 기존 모델과의 혼합 실험을 별도로 수행했습니다.

### 모델 혼합 비중 검증

새로운 모델을 추가할 때 혼합 비중을 정하는 데이터에서만 점수가 개선되는 문제를 피하고자 기존 OOF 확률을 다시 나누어 혼합 비중 선택과 평가를 분리했습니다.

```mermaid
flowchart LR
    A["기존 OOF 확률"] --> B["혼합 비중 선택"]
    B --> C["분리된 Fold 평가"]
    C --> D["3개 Seed 비교"]
    D --> E{"개선 유지?"}
    E -->|Yes| F["채택 후보"]
    E -->|No| G["기존 조합 유지"]
```

| 검증 조건 | 설정 |
|---|---|
| 비교 기준 | E057 공개 모델 확률 조합 |
| 검증 분할 | 7-fold |
| Validation Seeds | 17, 42, 73 |
| 검증 대상 | MLP 및 TabM의 기존 OOF 예측 확률 |

E072 및 E074의 원본 평가 파일에는 기준 실험 디렉터리가 E056으로 기록되어 있습니다. 이는 E056에 저장된 라우팅 미적용 공개 조합의 확률을 재사용했기 때문입니다.

해당 기준 OOF Balanced Accuracy는 E057의 0.950917787과 동일합니다.

| 실험 | Seed 17 개선량 | Seed 42 개선량 | Seed 73 개선량 | 최종 혼합 비중 |
|---|---:|---:|---:|---:|
| E072 - MLP 혼합 | 0 | 0 | 0 | 0% |
| E074 - TabM 혼합 | 0 | -0.000011400 | -0.000015338 | 0% |

각 Seed의 개선량은 Fold마다 별도로 선택한 혼합 비중을 검증 데이터에 적용한 결과입니다.

E074에서는 Seed 42의 일부 Fold에서 TabM 혼합 비중 2%, Seed 73의 일부 Fold에서 3%가 선택됐지만 검증 전체에서는 개선 효과가 유지되지 않았습니다.

따라서 세 Seed의 결과를 종합해 최종 혼합 비중을 0%로 결정하고 초기 MLP 및 TabM 후보를 채택하지 않았습니다.

> 7-fold 검증은 기존 OOF 확률의 혼합 비중을 평가하는 과정입니다. MLP 및 TabM 자체를 7-fold로 다시 학습한 결과는 아닙니다.

**원본 코드 및 평가 기록**

- [MLP 혼합 검증 코드][mlp-blend-code]
- [TabM 혼합 검증 코드][tabm-blend-code]
- [E072 평가 결과][e072]
- [E074 평가 결과][e074]

## 앙상블 실험

### 외부 공개 모델 활용 - E057

E057은 외부 공개 노트북에서 제공한 RealMLP, FT-Transformer, CatBoost의 예측 확률을 활용해 참조 확률 조합을 재현하고 이후 실험의 기준 조합으로 사용한 결과입니다.

```text
P(E057) =
    0.99 × (0.60 × P(RealMLP) + 0.40 × P(FT-Transformer))
    + 0.01 × P(CatBoost)
```

기존 라우팅 후보의 Public Leaderboard 점수가 참조 조합보다 낮아 라우팅을 제거한 공개 참조 조합을 복원했습니다.

제출 파일의 SHA-256이 참조 제출 파일과 동일한지 확인하고 재제출했습니다.

| 평가 항목 | 결과 |
|---|---:|
| OOF Balanced Accuracy | 0.950917787 |
| Public Leaderboard | 0.95099 |

이는 외부 공개 모델의 예측 확률을 검증하고 결합한 결과입니다. 모든 기반 모델을 개인이 처음부터 학습한 성과와는 구분합니다.

**관련 근거**

- [참조 공개 노트북](https://www.kaggle.com/code/kimpinecone/s6e7-honest-0-95099-realmlp-ft-catboost)
- [E057 앙상블 구성](../configs/e057_generalization_model.json)
- [원본 확률 조합 및 제출 검증 코드][e057-code]
- [E057 원본 평가 기록][e057]
- [대표 실험 결과표](../reports/experiment_summary.csv)

### 후속 TabM 모델 검증 - E091

초기 TabM 후보를 채택하지 않은 이후 별도의 특성 구성을 적용한 TabM 모델을 서로 다른 두 Seed에서 학습했습니다.

| 실험 | 검증 조건 | OOF Balanced Accuracy |
|---|---|---:|
| E087 | 3-fold, Seed 2026 | 0.950294014 |
| E090 | 3-fold, Seed 97 | 0.950405003 |

두 모델의 예측 확률을 평균한 뒤 기존 E057 조합에 추가하여 단일 Seed에 의존하지 않는 개선인지 확인했습니다.

| 평가 항목 | 결과 |
|---|---:|
| 최종 TabM 혼합 비중 | 4% |
| Seed 17 교차검증 개선량 | +0.000021749 |
| Seed 42 교차검증 개선량 | +0.000023236 |
| Seed 73 교차검증 개선량 | +0.000021399 |
| 고정 혼합 비중 OOF | 0.950953335 |
| Public Leaderboard | 0.95098 |

세 Seed의 혼합 검증에서 모두 기존 조합보다 높은 점수를 기록했습니다.

다만 Public Leaderboard는 E057의 0.95099보다 근소하게 낮았습니다. 따라서 교차검증에서의 개선과 실제 제출 점수를 구분해 기록했습니다.

**원본 평가 기록**

- [E087 TabM 평가][e087]
- [E090 TabM 평가][e090]
- [E091 후속 혼합 검증 코드][e091-code]
- [E091 평가 결과][e091]

### Cross-fitted Group Posterior - E101

일부 입력 특성의 조합에서 반복적으로 나타나는 클래스 분포를 활용할 수 있는지 검토했습니다.

전체 학습 데이터의 정답을 미리 집계하면 검증 데이터의 정답 정보가 포함될 수 있기 때문에 각 검증 Fold를 제외한 학습 데이터에서 그룹별 확률을 계산했습니다.

원본 실험에서는 그룹별 클래스 빈도에 Smoothing과 클래스 사전확률 보정을 적용했습니다.

| 구성 요소 | 설정 |
|---|---|
| 그룹 1 | BMI, Sleep Quality |
| 그룹 2 | BMI |
| 그룹 3 | Smoking Alcohol |
| Smoothing | 5.0 |
| Fold | 7 |
| 설정 탐색 Seed | 17 |
| 고정 설정 확인 Seed | 42, 73 |
| 최종 혼합 비중 | 2% |

Seed 17에서 그룹 구성과 혼합 비중을 결정한 뒤 나머지 두 Seed에서는 같은 설정을 유지해 결과를 확인했습니다.

| 검증 항목 | 결과 |
|---|---:|
| Seed 17 개선량 | +0.000025698 |
| Seed 42 개선량 | +0.000019924 |
| Seed 73 개선량 | +0.000027386 |
| 기존 E057 OOF | 0.950917787 |
| E101 고정 혼합 비중 OOF | 0.950938273 |

기존 조합 대비 약 **0.00205%p** 개선되었으며 다른 분할에서도 개선 방향이 유지되었습니다.

다만 성능 차이가 매우 작고 같은 학습 데이터 내에서 반복 검증한 결과이므로 미사용 외부 데이터에서 확인된 성능 개선으로 해석하지 않았습니다.

E101은 제출하지 않은 교차검증 후보로 남겼습니다.

**관련 코드 및 평가 기록**

- [공개 확률 혼합 및 Group Posterior 핵심 개념 예제](../src/student_health/ensemble.py)
- [E101 실험 설정](../configs/e101_group_posterior.json)
- [대표 실험 결과](../reports/experiment_summary.csv)
- [E101 원본 구현][e101-code]
- [E101 원본 평가 기록][e101]

개인 공개본의 Group Posterior 코드는 학습 Fold 내부에서 그룹별 확률을 계산하는 핵심 개념을 재구성한 예제입니다. 원본 E101의 사전확률 보정과 Test 추론을 포함한 전체 실험 실행기는 팀 원본에서 확인할 수 있습니다.

## 평가 결과 요약

개인 모델 학습, 외부 확률을 활용한 모델 조합, 후속 검증 후보의 결과를 구분했습니다.

| 실험 | 평가 조건 | OOF Balanced Accuracy | Public LB 및 채택 상태 |
|---|---|---:|---|
| E001 - CatBoost 기준선 | 5-fold | 0.872768 | - |
| E002 - CatBoost 가중치 적용 | 동일 5-fold | 0.941101 | - |
| E023 - XGBoost 결측 토큰 | 7-fold | 0.949969 | - |
| E025 - 마스킹 증강 및 특성 추가 | 동일 7-fold | 0.950178 | - |
| E026 - XGBoost 및 CatBoost 결합 | 기존 확률 혼합 | 0.950275 | 혼합 비중 선택 위험 |
| E085 - 내부 OOF Target Encoding 추가 | E025와 동일한 7-fold | 0.950687 | 미제출 (E086 혼합 검증에서 비중 0%로 미채택) |
| E071 - PyTorch MLP | 3-fold | 0.947803 | E072에서 미채택 |
| E073 - PyTorch TabM | 동일 3-fold | 0.949479 | E074에서 미채택 |
| E057 - 공개 모델 확률 결합 | 기존 OOF 확률 활용 | 0.950918 | 0.95099 |
| E091 - 후속 TabM 혼합 | 3-seed 혼합 검증 | 0.950953 | 0.95098 |
| E101 - Group Posterior 혼합 | 3-seed 그룹 추정 및 확인 | 0.950938 | 미제출 |

모델마다 학습 분할과 사용한 기반 모델, 실험 조건이 다르므로 전체 실험을 하나의 동일 조건 성능 순위로 해석하지 않았습니다.

개인 모델 학습의 대표 개선 성과는 동일 조건에서 수행한 E001과 E002의 **87.28% → 94.11% (+6.83%p)**입니다.

공개된 리더보드 기반 행 보정 목록을 E057과 대조한 감사 실험(E089)도 진행했지만, 교차검증으로 검증할 수 있는 방법이 아니므로 대표 성능에서 제외했습니다.

[보정 목록 감사 기록][e089]

## 검증 범위 및 한계

- 마스킹 분포 산출, 클래스 가중치 계산 및 Target Encoding에 필요한 통계와 타깃 정보는 학습 Fold 내부에서 처리했습니다.
- Native Categorical 실험의 범주 목록은 타깃 정보 없이 학습 및 Test 데이터에서 공유하는 방식으로 구성했습니다.
- 외부 검증 Fold를 Early Stopping에 사용했으며, 여러 실험을 동일 OOF 데이터에서 반복 비교했습니다.
- 따라서 OOF 개선을 미사용 독립 Holdout 또는 실제 임상 환경에서 확인한 성능으로 해석하지 않았습니다.

[original]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/README.md

[original-runner]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_experiment.py

[e001]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e001_catboost_p0/metrics.json

[e002]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e002_catboost_p0_weighted/metrics.json

[e004]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e004_lightgbm_p1/metrics.json

[e005]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e005_lightgbm_p1_weighted/metrics.json

[e006]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e006_xgboost_p1/metrics.json

[e008]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e008_xgboost_p1_weighted/metrics.json

[e023-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_xgboost_categorical_missing.py

[e023]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e023_xgboost_categorical_missing_token/metrics.json

[e025-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_xgboost_masked_augmentation.py

[e025]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e025_xgboost_masked_augmentation/metrics.json

[e026]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e026_augmented_xgboost75_catboost25/metrics.json

[target-encoding-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_xgboost_exact_value_target_encoding.py

[e085-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_augmented_xgboost_exact_value_te.py

[e085]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e085_augmented_xgboost_exact_value_te/metrics.json

[e086-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_e057_augmented_exact_te_blend.py

[e086]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e086_e057_augmented_exact_te_blend/metrics.json

[mlp-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_periodic_embedding_mlp_kaggle.py

[tabm-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_tabm_piecewise_kaggle.py

[mlp-blend-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_periodic_embedding_mlp_blend.py

[tabm-blend-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_tabm_piecewise_blend.py

[e071]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e071_periodic_embedding_mlp/metrics.json

[e072]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e072_periodic_embedding_mlp_blend/metrics.json

[e073]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e073_tabm_piecewise/metrics.json

[e074]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e074_tabm_piecewise_blend/metrics.json

[e057-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_public_blend_submission.py

[e057]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e057_public_realmlp_ft_catboost_unrouted/metrics.json

[e087]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e087_tabm_exact_value_te/metrics.json

[e090]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e090_tabm_exact_value_te_seed97/metrics.json

[e091-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_e057_tabm_multiseed_blend.py

[e091]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e091_e057_tabm_multiseed_blend/metrics.json

[e101-code]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/run_e101_confirmed_group_posterior_ensemble.py

[e101]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e101_confirmed_group_posterior_ensemble/metrics.json

[e089]: https://github.com/younguk072023/Kaggle_competition/blob/main/Predicting%20Student%20Health%20Risk/experiments/hyungeun/artifacts/e089_public_cleanup_sensitivity_audit/metrics.json
