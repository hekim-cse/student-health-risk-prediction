# Predicting Student Health Risk

> Leakage-aware, out-of-fold experimentation for a large and imbalanced tabular classification problem.

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rows](https://img.shields.io/badge/Training_Rows-690%2C088-6A5ACD)](#problem)
[![OOF](https://img.shields.io/badge/Best_OOF_Balanced_Accuracy-95.09%25-2E8B57)](#results)

## 한눈에 보기

69만 건 규모의 3-class 불균형 표형 데이터에서 **결측 처리·class weighting·교차검증·앙상블**을 비교하고, 리더보드 점수와 일반화 성능을 분리해 관리한 프로젝트입니다.

- 학습 데이터 **690,088행·13개 특성·3개 클래스**
- 5-Fold OOF Balanced Accuracy **87.28% → 95.09%, +7.81%p**
- Class weighting 통제 실험만으로 **+6.83%p** 개선
- CatBoost·XGBoost·LightGBM·RealMLP·FT-Transformer·TabM 비교
- OOF 기반 blending·routing·stacking과 multi-seed 안정성 검증
- 29-row Public-LB 보정 결과는 일반화 모델과 별도로 기록

> **이력서 요약:** 69만 건 규모의 3-class 불균형 학생 건강 데이터에서 class weighting·결측 처리·교차검증·앙상블을 비교해 5-Fold OOF Balanced Accuracy를 87.28%에서 95.09%로 7.81%p 개선했습니다.

## Overview

This portfolio page summarizes my experiment track for the Kaggle Playground Series S6E7 student-health-risk prediction task. The goal is to classify students into three health-risk groups from lifestyle and health indicators.

The core challenge was severe class imbalance. Instead of optimizing raw accuracy, I used balanced accuracy and out-of-fold predictions to compare missing-value strategies, class weighting, model families, calibration, and ensembles. This public repository intentionally contains no competition data, submissions, trained weights, private source code, or team-internal artifacts.

## Problem

| Item | Value |
|---|---:|
| Training rows | **690,088** |
| Input features | **13** |
| Target classes | **3** |
| Approximate class distribution | **85.9% / 8.4% / 5.8%** |
| Primary metric | **Balanced Accuracy** |

## What I worked on

- Compared deletion, imputation, missing indicators, clipping, and native missing-value handling.
- Tested class weighting and probability calibration for CatBoost and XGBoost.
- Evaluated CatBoost, XGBoost, LightGBM, RealMLP, FT-Transformer, and TabM.
- Used OOF disagreement for blending, routing, and stacking experiments.
- Ran multi-seed checks to separate real improvements from seed noise.
- Validated probability shape, class ordering, finite values, row sums, and checksums before submission.
- Kept the cross-validation/generalization model separate from public-leaderboard-specific postprocessing.

## Experiment workflow

```mermaid
flowchart LR
    A[Define one hypothesis] --> B[Run fold-based experiment]
    B --> C[Save OOF predictions and metrics]
    C --> D[Compare minority-class behavior]
    D --> E[Check seed stability]
    E --> F[Generalization model]
    F --> G[Optional public-LB postprocessing, reported separately]
```

The private experiment archive contains **98 metrics files**. Experiment IDs were used as an audit trail rather than as evidence that every idea improved the model.

## Results

| Stage | OOF Balanced Accuracy | Change from baseline |
|---|---:|---:|
| Unweighted CatBoost baseline | 0.8727679 | — |
| Class-weighted CatBoost | 0.9411009 | **+6.8333 percentage points** |
| Generalization-centered model (E057) | 0.9509178 | **+7.8150 percentage points** |
| Three-seed, seven-fold posterior ensemble (E101) | **0.9509383** | **+7.8170 percentage points** |

Additional leaderboard observations:

| Submission | Public LB | Interpretation |
|---|---:|---|
| Generalization-centered model | **0.95099** | Consistent with OOF performance |
| Known 29-row cleanup | **0.95305** | Public-LB-specific postprocessing; not used as the headline generalization score |

The E101 gain over E057 is only about **0.0020 percentage points**. I therefore report it as a small incremental result, not a meaningful leap.

## Key learning

Class weighting produced the largest early improvement: **+6.83 percentage points** in OOF balanced accuracy. Later ensembles improved the score much less, so the experiment history shows that solving the metric–data mismatch mattered more than simply adding model complexity.

I also separated a 29-row leaderboard cleanup from the generalization model. The higher public score is documented, but it is not presented as cross-validated model performance.

## Scope and limitations

- Final competition rank and private-leaderboard score are not claimed here.
- Public-leaderboard performance can contain leaderboard-specific variance or postprocessing effects.
- The project was collaborative; a final application should state my exact ownership for the experiments being discussed.
- No medical or clinical validity is claimed from this synthetic competition task.

## Resume-ready summary

> Built a leakage-aware experiment pipeline for a 690K-row, three-class imbalanced tabular dataset, comparing missing-value handling, class weighting, calibration, and model ensembles. Improved five-fold OOF balanced accuracy from 87.28% to 95.09% (+7.81 percentage points) while reporting public-leaderboard-specific postprocessing separately from generalization performance.

---

This repository is a sanitized portfolio summary. It does not contain the original dataset, private implementation, submissions, or trained model artifacts.
