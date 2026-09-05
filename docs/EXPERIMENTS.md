# 대표 실험 4단계

## E001 · 불균형 보정 전 기준선

- CatBoost native missing 처리
- 5-Fold Stratified OOF
- Class weight 미적용
- OOF Balanced Accuracy: **0.8727679**

## E002 · Class weighting

- E001과 동일한 Fold·모델 구조
- 제곱근 역빈도 가중치 적용: `alpha=0.5`
- OOF Balanced Accuracy: **0.9411009**
- E001 대비 **6.8333%p 개선**

가장 큰 초기 개선은 복잡한 앙상블이 아니라 평가 지표와 학습 목표의 불일치를 바로잡은 결과였습니다.

## E057 · 일반화 중심 모델

- RealMLP 60%와 prior-corrected FT-Transformer 40%를 먼저 결합
- 위 확률에 CatBoost 1%를 추가
- OOF Balanced Accuracy: **0.9509178**
- Public Leaderboard: **0.95099**

외부 모델의 확률 산출물은 원본 저장소에만 보관하며, 공개본에는 앙상블 수식과 검증 결과만 제공합니다.

## E101 · Group Posterior Expert

- Group: `(bmi, sleep_quality)`, `bmi`, `smoking_alcohol`
- Smoothing: 5.0
- Expert weight: 0.02
- 7-Fold, Seed 17·42·73
- OOF Balanced Accuracy: **0.9509383**
- E057 대비 약 **0.0020%p 개선**

Group posterior는 각 Validation fold의 목표값을 보지 않고 해당 Fold를 제외한 학습 행으로만 계산합니다. 작은 개선이므로 대폭적인 성능 향상으로 표현하지 않고, Seed 42와 73에서도 개선 방향이 유지되는지를 확인했습니다.

## Public-LB 29행 보정

Public LB 0.95305를 기록했지만 알려진 29개 행에 대한 보정이 포함되어 있습니다. 교차검증으로 확인된 일반화 성능이 아니므로 코드·행 ID·대표 성능에서 제외했습니다.
