## EDA (탐색적 데이터 분석)

## 1. 분석 목적

이미지 데이터의 구조와 품질을 검증하고, 클래스별 물리적·시각적 특성을 분석하여 전처리 방법과 오분류 분석 가설을 수립하였다.

## 2. 데이터 품질 및 구조 검증

- 전체 2,031장, 8개 행동 클래스
- Train 640장 / Validation 160장 / Test 1,231장
- Train과 Validation의 클래스별 균등 분포 확인
- 메타데이터 결측치 및 파일 누락 없음
- Train 이미지 손상 없음, RGB 3채널 확인
- SHA-256 및 Pixel Hash 검사 결과 완전 중복 없음
- pHash 해밍 거리 12 이하의 유사 이미지 후보 28쌍 확인

## 3. 주요 분석 결과

| 분석 항목 | 주요 발견 사항 |
|---|---|
| 해상도 | 원본 이미지 크기 및 해상도의 다양성 확인 |
| 종횡비 | 비정사각형 이미지 633장(98.91%) |
| RGB 채널 | R·G 채널 대비 B 채널 평균값이 낮음 |
| 밝기·명암 대비 | 이미지별 촬영 및 조명 조건의 차이 확인 |
| 클래스별 특성 | 해상도, 종횡비, 밝기 등의 클래스별 분포 차이 |
| 시각적 특성 | 작은 인물과 도구, 신체 및 도구 잘림, 배경과의 구별 어려움 |
| 상관관계 | 절대 상관계수 0.8 이상인 변수 조합 13개 확인 |

## 4. EDA 기반 가설 수립

| 가설 | 검증 내용 |
|---|---|
| H1 | 낮은 해상도와 낮은 명암 대비의 복합적 영향 |
| H2 | 낮은 밝기와 낮은 명암 대비의 복합적 영향 |
| H3 | 낮은 RGB 평균 채널 차이와 낮은 명암 대비의 복합적 영향 |
| H4 | 높은 종횡비 이탈과 낮은 해상도의 복합적 영향 |
| H5 | 클래스 내 복합 비전형성과 오분류율의 관계 |

H1~H4는 Train의 사분위수를 기준으로 복합 조건별 오분류율을 비교하도록 설계하였다. H5는 상관관계를 고려하여 선정한 대표 변수 5개의 절댓값 Z-score 평균을 활용하였다.

모든 검증 기준은 Train에서 산출하였으며, 결과 파일 9개의 저장 및 재로딩 일치 검증을 완료하였다.

## 5. 분석 결과 및 대응 방향

| EDA 발견 사항 | 대응 방향 |
|---|---|
| 이미지 크기 및 종횡비 차이 | Resize + Padding 적용 |
| 작은 인물과 행동 도구 | 입력 해상도 비교 |
| 밝기·명암 대비·색상 차이 | 조건별 오분류 분석 |
| 클래스별 이미지 특성 차이 | 클래스 내 복합 비전형성 분석 |

EDA에서 관찰한 특성은 잠재적인 오분류 요인이며, 실제 모델의 오분류 원인이나 인과관계로 확정하지 않았다.

## 6. 주요 그래프
![종횡비 및 이미지 방향 분포](README_image/EDA_aspect_ratio.png)

![이미지 특성 상관관계](README_image/EDA_correlation_heatmap.png)

## 이미지 전처리 (Image Preprocessing)

### 1. 전처리 목적

EDA에서 확인한 이미지 크기 및 종횡비의 다양성을 고려하여 원본 이미지의 종횡비를 유지하면서 입력 크기를 통일하고, ResNet18 모델의 학습 및 평가에 필요한 데이터 입력 구조를 구성하였다.

### 2. 전처리 방법 및 선정 근거

| 전처리 방법 | 적용 목적 및 선정 근거 |
|---|---|
| Resize + Padding | 이미지 크기 통일 및 종횡비 왜곡 최소화 |
| RGB 3채널 유지 | EDA에서 확인한 기존 채널 구성 유지 |
| Tensor 변환 | PyTorch 모델의 입력 형식으로 변환 |
| ImageNet 정규화 | 사전학습 모델의 입력 정규화 기준 적용 |
| 실시간 전처리 | 원본 이미지 보존 및 공통 전처리 함수 재사용 |
| 데이터 증강 미적용 | 학습 전략 간 공정한 Baseline 비교 조건 유지 |

### 3. 주요 전처리 설정

| 설정 항목 | 적용 조건 |
|---|---|
| 입력 이미지 크기 | 224×224 |
| 크기 조정 방식 | Resize + Padding |
| 보간법 | Bilinear |
| Padding 색상(RGB) | (124, 116, 104) |
| 이미지 배치 | 중앙 정렬 |
| ImageNet Mean | (0.485, 0.456, 0.406) |
| ImageNet Std | (0.229, 0.224, 0.225) |
| 데이터 증강 | 미적용 |
| 전처리 수행 방식 | 실시간 전처리(On-the-fly) |
| Batch Size | 32 |
| Train Shuffle | True |
| Validation Shuffle | False |
| num_workers | 0 |
| drop_last | False |

### 4. 전처리 수행 과정

| 단계 | 수행 내용 |
|---|---|
| 0-1. 데이터 준비 및 검증 | 기존 데이터 분할, 파일 경로, 이미지 ID 및 정답 레이블 확인 |
| 0-2. Resize + Padding | 이미지의 긴 변을 224px로 조정하고 부족한 영역에 Padding 적용 |
| 0-3. Tensor 변환 및 정규화 | 픽셀값을 0~1 범위로 변환하고 RGB 채널별 ImageNet 정규화 적용 |
| 0-4. Dataset 구성 | 전처리된 이미지 Tensor, 정답 레이블, 이미지 ID 연결 |
| 0-5. DataLoader 구성 | Batch 단위의 학습 및 검증 데이터 구성 |
| 0-6. 종합 검증 | 전체 이미지 및 Batch의 형태, 자료형, 누락, 중복 및 정답 연결 검증 |

**이미지 처리 흐름**

원본 이미지 → Resize + Padding → ToTensor → ImageNet 정규화 → Batch 구성

**최종 데이터 입력 구조**

| 항목 | 형태 및 자료형 |
|---|---|
| 개별 이미지 Tensor | (3, 224, 224), float32 |
| 이미지 Batch Tensor | (32, 3, 224, 224), float32 |
| 정답 레이블 Batch | (32,), int64 |
| 정답 레이블 범위 | 0~7 |
| 이미지 ID | 원본 메타데이터 식별자 유지 |

### 5. 전처리 검증 결과

| 검증 항목 | 결과 |
|---|---:|
| Train / Validation 데이터 | 640장 / 160장 |
| 이미지 정상 읽기 | 800/800장 |
| Resize + Padding 성공 | 800/800장 |
| 목표 이미지 크기 및 RGB 채널 일치 | 800/800장 |
| 통합 전처리 성공 | 800/800장 |
| Tensor 형태 및 자료형 일치 | 800/800장 |
| NaN 및 Inf 없는 이미지 | 800/800장 |
| Train / Validation Batch 수 | 20개 / 5개 |
| 전체 Batch 검증 | 25/25개 통과 |
| 이미지 누락 및 예상 외 이미지 로딩 | 0건 |
| 이미지 중복 로딩 | 0건 |
| 정답 레이블 불일치 | 0건 |
| Train-Val 간 이미지 ID 중복 | 0건 |
| 최종 종합 검증 | 13/13개 통과 |

Train과 Validation에 동일한 공통 전처리 조건을 적용하였으며, 정규화에는 해당 데이터셋에서 새롭게 산출한 통계량이 아닌 사전에 정해진 ImageNet 평균 및 표준편차를 사용하였다.

기존 데이터 분할과 클래스 매핑을 유지하고, 원본 이미지 및 메타데이터를 변경하지 않았다. 본 전처리 단계에서는 Test 이미지를 로딩하지 않았다.

전체 전처리 및 데이터 연결 검증을 완료하였으며, 학습 전략 간 비교를 위한 공통 입력 데이터 구조를 확보하였다.

**관련 코드:** `02_image_preprocessing_.ipynb`

### 주요 그래프

1. 학습 전략별 성능 비교
![학습 전략별 평균 성능 비교](readme_images/baseline_mean_performance.png)

![Seed별 Macro F1 비교](readme_images/baseline_seed_macro_f1.png)

![학습 시간 비교](readme_images/baseline_training_time_comparison.png)

2. 학습 곡선 및 학습 안정성 비교
![평균 Train Loss 학습 곡선](readme_images/baseline_mean_train_loss_curve.png)

![평균 Validation Loss 학습 곡선](readme_images/baseline_mean_val_loss_curve.png)

![평균 Validation Macro F1 학습 곡선](readme_images/baseline_mean_val_macro_f1_curve.png)

3. 클래스별 성능 비교
![클래스별 평균 F1-score 비교](readme_images/baseline_class_f1_comparison.png)

![학습 전략별 평균 Confusion Matrix](readme_images/baseline_mean_confusion_matrices.png)

4. 이미지 단위 오분류 분석
![Partial Fine-tuning 일관된 오분류 이미지](readme_images/partial_consistent_error_images.png)

5. EDA 기반 가설 검증
![H5 복합 비전형성 그룹별 오류율](readme_images/h5_group_error_rates.png)

6. 의미적 이미지 특성별 오류 분석
![의미적 이미지 특성별 오류율 차이](readme_images/semantic_condition_error_rate_differences.png)

## Baseline 모델링 및 성능 비교

### 1. 실험 목적 및 공통 학습 조건

동일한 모델 구조와 데이터 분할에서 사전학습 가중치 및 학습 범위에 따른 분류 성능과 학습 비용을 비교하였다. 핵심 평가 지표는 클래스별 성능을 동일한 비중으로 반영하는 Validation Macro F1이다. Accuracy, Precision, Recall, Confusion Matrix 및 Loss, 학습 시간도 함께 확인하였다.


ResNet18 특징 추출부(Backbone)와 FC 분류기(512 → 8)를 구성하였다. 동일 아키텍처, 데이터 분할, 입력 크기, Batch Size 32, Adam(LR 0.001), CrossEntropyLoss, 30 Epoch, Seed 42·43·44를 유지하고 초기 가중치 및 학습 범위만 비교하였다. Validation Macro F1이 가장 높은 Epoch의 체크포인트를 저장하였다.

| 학습 전략 | 초기 가중치 | 학습 범위 | 학습 파라미터 | 평균 Val Accuracy | 평균 Val Macro F1 | F1 표본 표준편차 | 평균 시간 |
|---|---|---|---:|---:|---:|---:|---:|
| Scratch | 무작위 | 전체 | 11,180,616 | 51.87% | 50.86% | 1.20%p | 99.09초 |
| Feature Extraction | ImageNet | fc | 4,104 | 88.75% | 88.31% | 0.71%p | 77.91초 |
| **Partial Fine-tuning** | ImageNet | layer4+fc | 8,397,832 | 91.04% | **90.96%** | 0.90%p | 81.70초 |
| Full Fine-tuning | ImageNet | 전체 | 11,180,616 | 82.92% | 82.76% | 1.70%p | 109.79초 |

※ Seed별 최고 체크포인트 성능의 평균. 네 전략 총 12회, 누적 학습 시간 1,105.46초(18.42분). Partial FT는 Scratch 대비 평균 F1 약 40.10%p 개선, 평균 학습 시간 약 17.55% 감소. Feature Extraction은 가장 짧은 평균 학습 시간과 가장 작은 Seed 간 F1 변동을 보였다.

### 2. 학습 곡선 및 학습 안정성 비교

학습 곡선은 30 Epoch 전체의 Train Loss, Validation Loss, Validation Macro F1을 비교하였다. 아래 그래프는 `04_baseline_comparison.ipynb` 4-3에 실제 출력된 3개 Seed 평균 곡선이다. 최고 체크포인트의 성능 평균과 각 Epoch의 평균 곡선은 서로 다른 통계량이다.

**평균 Train Loss:** 네 전략 모두 전반적으로 감소하였다. 학습 손실 감소만으로 검증 성능의 향상을 판단하지 않았다.

![Baseline mean Train Loss](readme_images/baseline_mean_train_loss_curve.png)

**평균 Validation Loss:** Scratch와 Full FT는 상대적으로 큰 변동을 보였다. Partial FT와 FE는 비교적 낮은 검증 손실을 보였으나 Partial FT에도 일부 Seed의 변동이 남아 있었다.

![Baseline mean Validation Loss](readme_images/baseline_mean_val_loss_curve.png)

**평균 Validation Macro F1:** Partial FT의 검증 성능이 전반적으로 높았다. 최고 체크포인트 평균과 Epoch별 평균은 구분하였다.

![Baseline mean Validation Macro F1](readme_images/baseline_mean_val_macro_f1_curve.png)

| 전략 | 학습 곡선에서 확인한 사실 | 판단 |
|---|---|---|
| Scratch | Seed 42: Train Loss 2.0273 → 0.0061 (Epoch 1→30), Val Loss 최저 1.8546(Epoch 5), 마지막 2.0779; 최고 F1 52.13%, 마지막 48.97% | Train 손실이 크게 감소해도 Val 성능은 제한적이었다. 과적합 징후와 제한된 데이터에서의 특징 학습 어려움이 함께 관찰됨 |
| Feature Extraction | Seed 42: Train Loss 1.7227 → 0.0678, Val Loss 1.2614 → 0.4062; 최고 F1 87.65%, 마지막 86.19% | 사전학습 특징을 고정해 비교적 안정적인 학습. 두 Loss의 감소 추세를 보였지만 Partial FT 대비 낮은 최고 성능은 학습 범위의 한계 가능성을 보여줌 |
| Partial Fine-tuning | Seed 42: Val F1 첫 Epoch 86.07%, 최고 89.99%(Epoch 7), 마지막 89.30%; Train Loss 0.6808 → 0.0006, Val Loss 0.3480(Epoch 7) → 0.4185(30) | 초기부터 높은 검증 성능을 확보하고 최고 성능 유지가 비교적 양호했다. 다만 후반 Train/Val Loss 차이가 커지는 과적합 징후가 있어 개선 대상으로 유지 |
| Full Fine-tuning | Seed 42 최고 F1 83.84% → 마지막 69.37%, Seed 44 최고 83.64% → 마지막 61.08%. Seed 43에서 한 Epoch 사이 최대 F1 하락 48.19%p | 전체 학습 범위 확대가 성능을 보장하지 않음. 높은 변동과 학습 비용을 고려해 후속 기준에서 제외 |

![Best versus last epoch Macro F1](readme_images/baseline_best_vs_last_macro_f1.png)

| 전략 | Seed 42 / 43 / 44 최고 Epoch | 최고 F1 평균 | 마지막 Epoch F1 평균 (반올림된 로그 기준) |
|---|---|---:|---:|
| Scratch | 26 / 17 / 26 | 50.86% | 약 44.93% |
| Feature Extraction | 17 / 22 / 19 | 88.31% | 약 86.49% |
| Partial Fine-tuning | 7 / 16 / 12 | 90.96% | 약 89.90% |
| Full Fine-tuning | 9 / 16 / 20 | 82.76% | 약 69.96% |

![Baseline training time comparison](readme_images/baseline_training_time_comparison.png)

### 3. 클래스별 성능 및 후속 모델 선정

![클래스별 평균 F1](readme_images/baseline_class_f1_comparison.png)

![평균 Confusion Matrix](readme_images/baseline_mean_confusion_matrices.png)

Feature Extraction의 달리기 평균 Recall은 60%, Partial FT는 75%였다. Partial FT에서도 달리기와 프리스비 던지기의 오류가 남아 있어 후속 오분류 분석 대상으로 선정하였다.

**선정 판단:** Partial FT를 후속 기준으로 선정하였다. 동일 실험 조건에서 가장 높은 평균 Macro F1을 기록하고, Full FT보다 짧은 학습 시간과 작은 성능 변동을 보였기 때문이다. 이 결과를 근거로 학습 범위를 유지하면서 입력 및 학습 조건을 개선하였다. 단, Loss의 절대값만으로 과적합을 판단하지 않고 최고·마지막 체크포인트, 학습/검증 격차 및 F1 변화를 함께 확인하였다.

## EDA 가설 검증 및 오분류 분석

### 1. EDA 기반 가설 검증 결과

Partial Fine-tuning Baseline의 Validation 160장 × Seed 3개, 총 480개 예측 기록(오류 43개, 8.9583%)을 이용하였다. H1~H4는 두 조건을 충족하는 그룹 D와 개별 조건 그룹 B·C를 비교하였다. 비교 그룹별 최소 표본 기준은 10장이다.

| 가설 | 핵심 비교 결과 | 판단 |
|---|---|---|
| H1 | D 12장, 오류율 0%; D−B −9.65%p, D−C −4.94%p | 지지되지 않음 |
| H2 | D 11장, 오류율 0%; D−B −1.59%p, D−C −4.76%p | 지지되지 않음 |
| H3 | D 8장, 최소 표본 기준 미충족 | 판단 유보 |
| H4 | D 10장, 오류율 3.33%; D−B −5.24%p, D−C −5.00%p | 지지되지 않음 |
| H5 | High 40장, Comparison 120장; 오류율 14.17% vs 7.22%, +6.94%p | 가설 방향 지지 |

대부분의 복합 물리적 특성 가설이 지지되지 않았다. 가설을 결과에 맞춰 수정하지 않고, 물리적 품질만으로 분류 난이도를 설명하기 어렵다는 판단에 따라 인물의 자세, 도구 및 행동 맥락을 추가 분석하였다. 통계적 유의성이나 인과관계를 입증한 결과는 아니다.

![H5 복합 비전형성 그룹별 오류율](readme_images/h5_group_error_rates.png)

### 2. 의미적 이미지 특성별 오류 분석

공식 XML Annotation을 확보하여 Train·Validation 800장의 인물 Bounding Box와 원본 파일명·크기·좌표를 연결하고 검증하였다. Train 인물 면적 비율 Q1(13.9516666667%)을 기준으로 Small과 Comparison을 구분하였다. 인물 크기는 자동 계산하였으며, 인물 자세·시점·행동 명확성·도구 가시성·가림·잘림·배경 복잡도 등 의미적 특성은 관찰 기준으로 기록하였다. AI 기반 탐색적 관찰을 활용한 기록도 포함되며 객관적 정답 주석이나 독립적 평가자 합의와는 구분한다.

| Baseline 조건 비교 (3개 Seed의 예측 기록) | 대상 이미지 수 / 비교군 수 | 대상 오류율 | 비교군 오류율 | 판단 |
|---|---:|---:|---:|---|
| Small 인물 vs Comparison | 40 / 120 | 5.83% | 10.00% | 인물 크기만으로 난이도 설명 불가 |
| 행동 모호 vs 명확 | 9 / 151 | 29.63% | 7.73% | 표본 부족, 판단 유보 |
| 작은 도구 vs 작지 않은 도구 | 17 / 101 | 11.76% | 4.62% | 국소 단서 확보 필요성 탐색 |
| 도구 가림 있음 vs 없음 | 7 / 111 | 14.29% | 5.11% | 표본 부족, 판단 유보 |
| 인물 잘림 있음 vs 없음 | 37 / 122 | 9.91% | 8.74% | 탐색적 비교 |
| 복잡한 배경 vs 단순한 배경 | 72 / 87 | 15.28% | 3.83% | 배경 정보 영향 가능성 |
| 인물 가림 있음 vs 없음 | 0 / 145 | — | 8.97% | 대상 표본 없음, 비교 불가 |

전체 160장, 14개 분석 변수, 18개 조건 비교 및 144개 클래스별 조건 비교를 수행하였다. Small 그룹에는 승마·노 젓기가 26/40장(65%) 포함되어 클래스 구성 차이도 확인하였다. 따라서 인물 크기와 오류 간 직접적인 인과관계로 해석하지 않았다.


![조건별 오류율 차이](readme_images/semantic_condition_error_rate_differences.png)

![Partial FT 일관된 오분류 이미지](readme_images/partial_consistent_error_images.png)

AI 기반 탐색적 관찰값은 정답 주석이 아니며, 인물 가림은 해당 표본이 없어 비교할 수 없었다.

**관련 코드:** `04_baseline_comparison.ipynb`

## 초기 튜닝 및 모델 성능 개선 (Model Tuning)

### 1. 실험 목적

Baseline에서 선정한 Partial Fine-tuning을 기준으로 작은 운동 도구의 가시성, 행동 자세, 주변 맥락 및 일반화 격차를 고려하여 입력 해상도와 학습 조건을 단계적으로 변경하였다.

### 2. 입력 해상도 변경 및 작은 운동 도구 비교

| 지표 (Seed 42) | 224px Partial FT | R1: 256px Partial FT | 변화 |
|---|---:|---:|---:|
| Val Accuracy | 90.00% | 91.25% | +1.25%p |
| Val Macro F1 | 89.99% | 91.11% | +1.12%p |
| Val Loss | 0.3480 | 0.4334 | +0.0854 |
| 오분류 | 16장 | 14장 | −2장 |
| 작은 도구 그룹 오류율 (17장) | 11.76% | 11.76% | 변화 없음 |
| Epoch 시간 합계 | 81.6738초 | 124.6744초 | +43.0006초 |
| 전체 학습 루프 시간 | 81.8770초 | 125.2914초 | +43.4144초 |

**운동 도구 크기별 오류율 (Seed 42, 비교 대상 118장)**

| 그룹 | 이미지 수 | 224px | 256px |
|---|---:|---:|---:|
| 작은 도구 | 17 | 11.76% (2장) | 11.76% (2장) |
| 작지 않은 도구 | 101 | 4.95% (5장) | 2.97% (3장) |

![해상도 변경 전후 Loss](readme_images/R0_R1_loss_comparison.png)

![해상도 변경 전후 Macro F1](readme_images/R0_R1_macro_f1_comparison.png)

해상도 확대 후 최고 F1은 증가했지만 최고 체크포인트의 Validation Loss도 증가했다. 256px는 Epoch 30에서 최고 F1을 기록했으며 학습 시간은 약 43.41초 늘었다.

![운동 도구 크기별 오류율](readme_images/R0_R1_object_size_comparison.png)

전체 분류 성능은 상승했으나 작은 도구 그룹에서 오류 감소가 없었다. 본 비교는 객체 탐지 성능이 아닌 행동 분류 오분류율이다. 단순히 입력 해상도를 높이는 것만으로는 행동 구분에 필요한 작은 도구의 인식 문제를 해결하기 어렵다고 판단하였다. 시간은 기존 224px·256px 비교 결과(05_tuning 1-1-2)에서 같은 측정 범위끼리 비교하였다.

### 3. 전체 이미지 기반 학습 조건별 튜닝 (Seed 42)

각 행은 표시된 비교 기준에서 특정 조건을 변경한 실험이다. 숫자는 실제 노트북의 최고 Validation Macro F1이며, 다른 Seed 평균과 혼용하지 않았다. 학습 시간은 개별 30 Epoch 실행 시간으로 시스템 부하 등의 영향도 받을 수 있다.

| ID | 비교 기준 | 변경 조건 | Val Macro F1 | Best Epoch | 판단 |
|---|---|---|---:|---:|---|
| R1 | 224px Partial FT | 256px, 증강 없음 | 91.11% | 30 | 후속 입력 기준 |
| A1 | R1 | 좌우 반전 p=0.5 | 88.12% | 4 | 전체 이미지에서는 성능 하락 |
| A2 | R1 | 약한 회전(±10°) | 91.17% | 28 | +0.05%p 수준, 안정적 개선 아님 |
| A3 | R1 | ColorJitter | 89.86% | 15 | 미채택 |
| L1 | R1 | LR 0.0005 | 91.16% | 22 | Loss 및 변동 감소, 후속 기준 |
| L2 | R1 | LR 0.0001 | 91.07% | 5 | 더 낮은 LR의 추가 이점 제한적 |
| O1 | L1 | SGD(momentum 0.9) | 90.49% | 27 | 해당 조건에서는 Adam 유지 |
| W1 | L1 | Weight Decay 0.0001 | 91.17% | 22 | 성능 유지, Loss 격차 감소 |
| W2 | L1 | Weight Decay 0.001 | 90.48% | 10 | 규제 강화로 F1 하락 |
| F0 | W1 | fc만 학습 | 87.71% | 19 | 학습 범위 축소 성능 하락 |
| F1 | W1 재사용 | layer4+fc | 91.17% | 22 | 기준 유지 (새 학습 아님) |
| F2 | W1 | layer3+layer4+fc | 88.63% | 9 | 범위 확대 효과 미확인 |
| F3 | W1 | 전체 레이어 학습 | 88.52% | 9 | 범위 확대 효과 미확인 |

### 4. 초기 튜닝의 학습 곡선 및 비용 판단

- 증강: A1은 최고 F1 88.12%에서 마지막 83.93%로 감소하고 Val Loss가 마지막 0.7825로 나타났다. A2도 최고 91.17% 대비 마지막 87.88%로 낮아졌다. 전체 이미지 기반 증강 결과를 근거로 모든 증강이 효과적이라고 판단하지 않았다.
- 학습률: L1은 R1보다 Val F1 Epoch 표준편차(0.0116 vs 0.0232)와 Val Loss Epoch 표준편차(0.0350 vs 0.0820)가 낮았다. L1은 최고 Epoch 22의 F1을 마지막 Epoch에서도 기록했지만 L2는 최고 대비 마지막 F1이 약 2.50%p 감소했다.
- Optimizer: L1(Adam)은 Epoch 6에 처음 Val F1 90%에 도달한 반면 O1(SGD)은 Epoch 27에 도달했다. 해당 설정에서 Adam을 유지하였다.
- Weight Decay: L1 → W1은 Val Loss 0.395524 → 0.381857, 동일 평가 모드의 Train/Val Loss 격차 0.395441 → 0.381745로 감소하였다. W2의 Loss는 0.347021로 더 낮았으나 F1은 90.48%로 하락하고 한 Epoch 최대 F1 감소 폭이 12.23%p였다. Train F1은 모두 100%였으므로 과적합 해결로 해석하지 않았다.
- Fine-tuning 범위: W1(F1) 85.51초, F0 120.52초, F2 127.63초, F3 153.69초. F2·F3의 학습 범위 확대는 성능 이점이 없었다. F0가 더 오래 걸린 측정값을 학습 파라미터 수만으로 설명하지 않았다.
- Epoch 비용: W1의 기존 30 Epoch 이력을 10/20/30 Epoch 구간으로 나누어 비교하였다(별도 재학습 아님). 10 Epoch까지 최고 F1 90.49%(27.80초), 20까지 90.49%(55.96초), 30까지 91.17%(85.51초). 학습 시간과 최고 성능의 상충을 고려하였다.

**핵심 학습 곡선: 학습률 및 Weight Decay**

![학습률별 Validation Macro F1](readme_images/lr_macro_f1_curves.png)

L1은 R1보다 Epoch별 F1 변동이 작았고 최고와 마지막 F1이 일치하였다. L2는 최고 대비 마지막 F1이 감소하였다.

![Weight Decay별 Validation Macro F1](readme_images/weight_decay_val_macro_f1.png)

W1은 L1의 성능을 유지하면서 검증 손실을 낮췄지만, W2는 더 낮은 손실에도 F1이 감소하였다.

<details>
<summary>추가 학습 곡선: 증강·학습률·Optimizer·Weight Decay·학습 범위 (펼쳐보기)</summary>

**증강 적용 전후**

![Augmentation loss](readme_images/augmentation_loss_curves.png)
![Augmentation macro F1](readme_images/augmentation_macro_f1_curves.png)

**Learning Rate 비교**

![Learning rate loss](readme_images/lr_loss_curves.png)

**Optimizer 비교**

![Optimizer validation macro F1](readme_images/optimizer_val_macro_f1.png)

**Weight Decay 비교**

![Weight decay validation loss](readme_images/weight_decay_val_loss.png)

**Fine-tuning 범위 비교**

![Fine-tuning validation loss](readme_images/finetuning_val_loss.png)
![Fine-tuning validation macro F1](readme_images/finetuning_val_macro_f1.png)

</details>

### 5. W1 선정 및 데이터 정제 필요성 검토

| 평가 지표 | L1 (WD 0) | W1 (WD 0.0001) | W2 (WD 0.001) |
|---|---:|---:|---:|
| Val Macro F1 | 91.1604% | 91.1680% | 90.4804% |
| Val Loss | 0.395524 | 0.381857 | 0.347021 |
| Train Loss | 0.000083 | 0.000113 | 0.000524 |
| Train Macro F1 | 100% | 100% | 100% |
| Loss 격차 (Val − Train) | 0.395441 | 0.381745 | 0.346497 |
| F1 격차 (Train − Val) | 8.8396%p | 8.8320%p | 9.5196%p |

| 학습 범위 | 학습 가능 파라미터 | 학습 시간 |
|---|---:|---:|
| fc | 4,104 | 120.52초 |
| layer4+fc | 8,397,832 | 85.51초 |
| layer3+layer4+fc | 10,497,544 | 127.63초 |
| 전체 | 11,180,616 | 153.69초 |

| W1 학습 구간 | 최고 Val Macro F1 | 누적 Epoch 시간 |
|---|---:|---:|
| 10 Epoch | 90.49% | 27.80초 |
| 20 Epoch | 90.49% | 55.96초 |
| 30 Epoch | 91.17% | 85.51초 |

![W1 Epoch별 성능 및 Loss](readme_images/epoch_w1_f1_loss.png)

W1은 Epoch 22에서 최고 Macro F1을 기록하였고, 이후 최고 성능을 넘지 못하였다. 30 Epoch 학습과 Validation Macro F1 최대 체크포인트 선정 원칙을 유지하였다.

**후속 기준 W1:** ResNet18, ImageNet, layer4+fc, 256px, Adam, LR 0.0005, WD 0.0001, 증강 없음, Batch 32, 30 Epoch.

Train 640장의 파일 존재 여부, 레이블 범위, 이미지 ID·경로 중복 및 클래스명 일치를 확인하였다. 구조적 오류에 해당하는 정제 후보는 0건이었다. 임의로 어려운 학습 이미지를 삭제하지 않았고, 원본 데이터와 기존 분할을 유지하였다. C4에서는 초기 증강 설정을 점검한 후 수정된 조건의 정상 실행 결과만 비교에 포함하였다.

### 6. 인물 중심 Crop 개선 실험

전체 이미지 W1을 기준으로 인물 중심 확대 효과와 주변 행동 단서 손실 가능성을 검토하였다.

| ID | 변경 조건 (Seed 42) | Val Macro F1 | 오분류 | 학습 시간 | 판단 |
|---|---|---:|---:|---:|---|
| W1 | 전체 이미지, 256px | 91.1680% | 14 | 85.51초 | 비교 기준 |
| C1 | Strict Crop, 256px | 92.9739% | 11 | 109.75초 | 인물 중심 확대 효과 확인 |
| C2 | Margin 20% | 91.7722% | 13 | 170.27초 | 여백 추가만으로 C1 개선 못함 |
| C3 | Strict Crop, 320px | 92.9718% | 11 | 158.27초 | C1과 유사, 학습 시간 약 44.21% 증가 |
| C4 | Strict Crop + 약한 회전 | 91.0576% | 14 | 157.41초 | 성능 하락 |
| C5 | Strict Crop + LR 0.0001 | 92.9167% | 11 | 78.68초 | 반복 검증 후보 |
| C6 | Margin 10% | 91.0178% | 14 | 79.35초 | C1 개선 못함 |

![전체 이미지와 Crop 전처리 비교](readme_images/crop_preprocessing_comparison.png)

![전체 이미지와 Crop의 Validation Macro F1](readme_images/crop_val_macro_f1.png)

C1은 W1보다 최고 Macro F1이 약 1.81%p 높았지만 학습 비용도 증가하였다. W1은 이 비교에서 C0으로 표기된 동일 모델이다.

<details>
<summary>전체 이미지와 Crop의 Validation Loss 비교</summary>

![Crop Validation Loss](readme_images/crop_val_loss.png)

</details>

### 7. Multi-Seed 성능 및 일반화 격차 검증

| 반복 검증 (Seed 42·43·44) | W1 | C1 | C5 |
|---|---:|---:|---:|
| 평균 Val Macro F1 | 91.4068% | 91.8708% | 92.0286% |
| F1 표본 표준편차 | 0.4172%p | 1.0163%p | 1.0330%p |
| 평균 Val Accuracy | 91.4583% | 92.0833% | 92.2917% |
| 평균 Val Loss | 0.348186 | 0.331495 | 0.325958 |
| 평균 F1 일반화 격차 | 8.5932%p | 8.1292%p | 7.9714%p |
| 평균 학습 시간 | 87.66초 | 90.53초 | 80.43초 |
| 달리기 평균 F1 | 82.8750% | 81.0231% | 78.8160% |
| 프리스비 평균 F1 | 84.2494% | 80.3698% | 78.9838% |

세 모델의 Train Macro F1은 모든 Seed에서 100%였다. 과적합이 해결되었다고 판단하지 않았다.

### 8. 오분류 분석 및 후속 개선 방향

C5는 세 모델 중 평균 F1이 가장 높았으나 달리기·프리스비 평균 F1은 W1보다 감소하였다. 실제 오분류 이미지를 확인하며 인물만 확대할 경우 프리스비 등의 도구와 행동 관련 맥락이 Crop 영역 밖으로 제외될 수 있음을 관찰하였다. 기존 원본 파일의 손실이 아니라 모델 입력에서 일부 정보가 제외되는 문제였다. 전체 성능의 상승에도 불구하고 취약 클래스의 개선을 위해 새로운 전처리 방식을 설계하였다. 본 단계에서는 Test 평가를 수행하지 않았다.

**관련 코드:** `05_tuning_신유정.ipynb`

## 추가 개선 실험 (N1~N7)

### 개선 방향 및 실험 설계

초기 EDA 가설의 한계, 작은 도구의 해상도 실험, Strict Crop의 취약 클래스 결과를 연결하여 인물의 정보량뿐 아니라 주변 행동 맥락을 함께 확보하는 방향을 검토하였다. N1·N2는 인물 크기와 배경의 영향을 각각 살펴보는 탐색적 실험이며, N3는 별도로 설계한 맥락 보존형 Crop이다. N4와 N5는 N3를 직접 비교 기준으로 삼았고, N6·N7은 N5를 기준으로 Weight Decay만 변경하였다. 모든 조건을 순차적으로 누적한 실험은 아니다.

공통 설정: ResNet18, ImageNet 사전학습, layer4+fc, 256px, Adam, LR 0.0005, Weight Decay 0.0001, Batch 32, 30 Epoch, CrossEntropyLoss(클래스 가중치 없음). N4는 LR, N6·N7은 Weight Decay를 변경하였다. N5·N6·N7에만 Train 좌우 반전 p=0.5를 적용하였다.

| ID | 시도 및 목적 | Val Macro F1 | Accuracy | Val Loss | 오류 | Best Epoch | 학습 시간 |
|---|---|---:|---:|---:|---:|---:|---:|
| N1 | Small 인물에만 BBox+50% 여백 Crop; 작은 인물 확대 | 90.6435% | 90.625% | 0.384096 | 15 | 2 | 86.58초 |
| N2 | BBox+50% 보호 영역 바깥 Gaussian Blur(radius 4); 배경 의존 검토 | 90.3363% | 90.625% | 0.376385 | 15 | 8 | 112.06초 |
| N3 | 모든 이미지에 Context-preserving Crop; 맥락 유지 및 Padding 감소 | 92.5003% | 92.500% | 0.313666 | 12 | 4 | 100.99초 |
| N4 | N3의 LR을 0.0001로 낮춤; 업데이트 강도 조절 | 91.0652% | 91.250% | 0.307805 | 14 | 6 | 130.46초 |
| **N5** | **N3 + Train 좌우 반전 p=0.5; 방향 다양성 확보** | **94.1910%** | **94.375%** | 0.283369 | **9** | 22 | 100.76초 |
| N6 | N5의 Weight Decay 0.001; 규제 강화 | 93.5825% | 93.750% | **0.258375** | 10 | 12 | 89.13초 |
| N7 | N5의 Weight Decay 0.0005; 중간 규제 강도 | 93.6244% | 93.750% | 0.285425 | 10 | 13 | 131.55초 |

※ 위 표는 Seed 42의 개별 최고 Validation 체크포인트 비교이다. N3·N5는 별도로 3개 Seed 반복 검증을 수행하였다. N6·N7은 단일 Seed 탐색 결과이며, 다른 Seed에서도 같은 결과가 나타난다고 단정하지 않았다.

### N1·N2: 인물 확대와 배경 억제의 한계

N1과 N2 모두 정분류 145장, 오류 15장이었지만 같은 이미지에서 동일한 예측을 한 것은 아니었다. 두 모델 모두 정분류 140장, 모두 오분류 10장, 서로 다른 방향으로 개선·악화 각 5장이었다. N1은 Small 39/40장, N2는 37/40장을 정분류하였다. 배경 Blur는 인물 주변의 도구나 맥락까지 흐리게 만들 수 있으므로 배경을 일률적으로 억제하기보다 필요한 주변 영역을 보존하는 N3로 전환하였다.

### N3: Context-preserving Crop의 설계

1. 공식 인물 Bounding Box의 너비·높이를 기준으로 상하좌우 각각 50% 여백을 확보한다.
2. 원본 이미지 경계 내에서 짧은 변 방향으로 추가 확장하여 가능한 정사각형 Crop 영역을 구성한다. 이미 확보한 영역을 정사각형으로 만들기 위해 추가로 잘라내지 않는다.
3. Crop 후 종횡비를 유지한 Bilinear Resize로 긴 변을 256px로 조정하고, 필요한 경우 RGB (124, 116, 104) Padding을 적용한다.
4. ToTensor 및 ImageNet Normalize를 수행한다. Train과 Validation에 동일한 고정 전처리를 적용한다.

Train 표본 16장(8개 클래스별 Small/Comparison 각 1장)에서 인물 비율과 Padding을 비교하였다. 인물 비율 증가 14장, Padding 감소 14장, 정사각형 Crop 확보 8장을 확인하였다. 표본 Small의 평균 인물 면적 비율은 3.67%→13.32%, 평균 Padding 비율은 25.34%→1.66%로 변화하였다. 이 수치는 해당 시각 검증 표본의 결과이며 전체 데이터에 대한 평균이나 인과적 효과는 아니다.

N3는 N1·N2보다 높은 F1을 기록했고, Seed 42에서 Small 40/40장을 정분류하였다. 다만 초기 Strict Crop C1보다 전체 F1은 약 0.47%p 낮았기 때문에 즉시 최종 선정하지 않고 추가 실험을 이어갔다.

### N4·N5: 학습률과 약한 증강 비교

N4의 낮은 학습률은 N3보다 Val Loss를 낮췄지만 F1은 1.44%p 감소하였다. 따라서 N3의 기존 LR을 유지하고 N5에서 약한 좌우 반전을 적용하였다. 초기 전체 이미지 A1에서 좌우 반전의 성능이 하락했음에도, 인물과 맥락 중심으로 재구성한 입력에서는 효과가 다를 수 있다는 가설을 세워 다시 검증하였다.

N5는 N3와 동일한 전처리 및 학습 조건에서 Train에만 좌우 반전 확률 0.5를 추가하였다. 원본 이미지나 학습 이미지 개수를 변경하지 않고 전처리된 Tensor를 실시간으로 반전하였다. Train 성능 평가, Validation, Test에는 증강을 적용하지 않았다.

| Seed | N3 Val F1 | N5 Val F1 | 변화 | N3 학습 시간 | N5 학습 시간 |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 92.5003% | 94.1910% | +1.6907%p | 100.99초 | 100.76초 |
| 43 | 92.3116% | 92.3833% | +0.0718%p | 186.86초 | 156.22초 |
| 44 | 92.3116% | 92.4314% | +0.1198%p | 125.39초 | 124.54초 |
| **평균** | 92.3745% | **93.0019%** | **+0.6274%p** | 137.75초 | 127.17초 |
| F1 표본 표준편차 | 0.1090%p | 1.0301%p | — | — | — |

![N3 and N5 paired seed comparison](readme_images/multiseed_comparison.png)

세 Seed 모두 개선 방향이 유지되었으나 Seed 42에서 개선 폭이 컸고, N5는 Seed 간 성능 변동이 오히려 증가하였다. 따라서 증강이 안정성까지 개선했다고 단정하지 않았다. 평균 학습 시간 차이 또한 측정 환경 변동을 포함하므로 증강 자체가 학습을 빠르게 했다고 해석하지 않았다.

| 클래스 | N3 평균 F1 | N5 평균 F1 | 변화 |
|---|---:|---:|---:|
| 등반 | 98.37% | 99.19% | +0.81%p |
| 점프 | 85.48% | 87.42% | +1.95%p |
| 자전거 타기 | 98.41% | 98.37% | −0.04%p |
| 승마 | 99.15% | 99.15% | 0.00%p |
| 노 젓기 | 96.79% | 96.01% | −0.77%p |
| 달리기 | 84.07% | 82.88% | −1.20%p |
| 활쏘기 | 94.99% | 94.99% | 약 0.00%p |
| 프리스비 던지기 | 81.74% | 86.00% | +4.27%p |

### 이미지별 오류 변화와 추가 진단

N3와 N5의 Seed 42 동일 Validation 160장을 직접 비교하였다. 두 모델 모두 정분류 145장, 모두 오분류 6장, N5에서 기존 오류 개선 6장, 신규 오류 3장으로 나타났다. 전체 오류는 12→9장으로 감소했지만 달리기에서 신규 오류가 발생하였다.

| 이미지 | N3 예측 | N5 예측 | 관찰 및 후속 판단 |
|---|---|---|---|
| running_008.jpg | 달리기 | 노 젓기 | 뒷모습, 계단·난간; N3 상위 두 클래스 확률 차이 5.21%p로 작았음 |
| running_108.jpg | 달리기 | 프리스비 | 하체가 원본 밖으로 잘린 모습; N3의 2순위 클래스가 N5의 1순위가 됨 |
| running_189.jpg | 달리기 | 점프 | 두 팔을 올린 결승선 자세; N3 세 Seed 모두 정분류, N5는 2개 Seed에서 점프로 오분류 |
| shooting_an_arrow_028.jpg, _124.jpg | 오분류 | 활쏘기 | Seed 42에서 N1·N2·N3 공통 오류였으나 N5에서 정분류 |

원본·Crop 이미지와 예측 결과를 대조하고, 단일 모델의 Softmax 및 Logit Margin을 분석하였다. 신규 달리기 오류 3장은 N3 정분류 이미지의 전체 Margin Q1(96.02%p)보다 낮았으며, 2장은 N3의 2순위 클래스가 N5의 1순위로 바뀌었다. 확률 차이가 작다는 것은 해당 모델 내 상대적인 불확실성 지표이지 실제 결정경계까지의 거리나 증강의 인과적 영향이 입증된 것은 아니다.

![달리기 신규 오분류 예측 확률](readme_images/running_probability_comparison.png)

가중치 크기 역시 확인하였다. Layer4 L2 Norm은 ImageNet 67.98, N3 68.35, N5 63.73으로, N5가 N3보다 약 6.75% 낮았다. FC L2 Norm은 N3 1.718, N5 1.817이었다. Layer4의 사전학습 가중치 대비 상대적 L2 변화는 N3 0.1551, N5 0.1818이었다. 단순한 가중치 과대 증가만으로 오류를 설명할 근거를 확보하지 못했으며 최고 Epoch가 서로 다르다는 제약도 고려하였다.

N3·N5의 6개 모델 × 160장(960개 예측)에서 고유 오분류 이미지 20장을 직접 검토하였다. 140장은 6회 모두 정분류, 15장은 예측이 변동, 5장은 6회 모두 오분류였다. 5개 반복 오류가 전체 오류 기록 69건 중 30건(43.48%)을 차지했고, 달리기·프리스비 오류는 50건(72.46%)이었다. `running_213.jpg`는 모두 점프로, `running_214.jpg`는 모두 노 젓기로, `throwing_frisby_050.jpg`는 모두 점프로 예측되었다. 이를 통해 Seed 변화로 해결되지 않는 지속적 혼동과 Seed 민감 오류를 구분하였다.

<details>
<summary>대표 반복 오분류 이미지 5장 (실제 원본·전처리 이미지·6개 모델 예측 비교)</summary>

![Persistent error examples](readme_images/N3_N5_persistent_errors.png)

`running_213.jpg`의 공중에 뜬 다리, `running_214.jpg`의 트레드밀과 난간, `throwing_frisby_050.jpg`의 상반신 중심 자세와 프리스비가 관찰된다. 해당 특징이 오분류를 일으켰을 가능성은 있으나 모델이 어떤 영역을 실제 근거로 사용했는지는 확인하지 않았다.

</details>

### N6·N7: 마지막 Weight Decay 조정과 학습 곡선 분석

N5의 남은 오류와 Train/Validation 격차를 확인한 뒤, N5의 입력과 나머지 조건을 유지하면서 Weight Decay만 0.0001→0.001(N6), 0.0005(N7)로 조정하였다. Adam의 Weight Decay 계수를 변경한 것이지 가중치의 실제 크기를 10배 또는 5배 감소시키는 방법이 아니다.

![N5 N6 N7 actual learning curves](readme_images/N5_N6_N7_learning_curves.png)

*실제 N5·N6·N7 Seed 42의 30 Epoch Train Loss / Validation Loss / Validation Macro F1 비교 그래프.*

| 모델 | 학습 곡선에서 확인한 내용 | 최고 체크포인트 | 마지막 Epoch F1 |
|---|---|---|---:|
| N5 | Train Loss가 빠르게 감소하고 Val Loss는 낮은 구간을 유지하되 후반 일부 변동. Epoch 18 Val Loss 약 0.2736, Epoch 22 최고 F1 시 Val Loss 0.283369. Epoch 30 Val Loss 약 0.2966 | Epoch 22, F1 94.1910% | 약 92.36% |
| N6 | Epoch 22~24 Val Loss 약 2.5083→2.9007→2.6974, F1 약 60.59→60.24→59.71% 급락. Train Loss도 Epoch 24 약 0.3719까지 상승한 후 회복. 후반 학습 불안정 관찰 | Epoch 12, F1 93.5825% | 약 90.08% |
| N7 | N6와 같은 후반 급락은 관찰되지 않았으나 최고 F1은 N5보다 낮음. Epoch 18 Val Loss 약 0.2666, 마지막 약 0.2862 | Epoch 13, F1 93.6244% | 약 91.61% |

N6의 최고 체크포인트 Val Loss는 0.258375로 N5보다 낮았지만 Macro F1은 0.6085%p 감소하였다. N7은 N6의 후반 급락을 보이지 않았지만 Macro F1은 N5보다 0.5666%p 낮았으며 학습 시간도 증가하였다. N6·N7 모두 N5의 오류 9장을 해결하지 못했고 `jumping_230.jpg`에서 새로운 오분류가 발생하였다. N6 급락이 Weight Decay 때문이라고 인과적으로 단정하지 않았다. 다른 Seed에서의 재현 검증은 미수행이다.

**최종 판단:** 더 낮은 Loss만을 기준으로 선정하지 않았다. 핵심 지표 Macro F1, 동일 이미지 오류 변화, 학습 곡선 및 비용을 종합하면 N5보다 규제를 강화할 근거가 부족하였다. N5가 Seed 42에서 N1~N7 중 가장 높은 F1을 기록했고 N3 대비 3개 Seed 모두 개선 방향을 보였으므로 개인 최종 모델로 선정하였다. Test는 이 결정 이후에만 평가하였다.

**Multi-Seed 단계별 개선 비교**

| 모델 | 평균 Val Macro F1 | 평균 학습 시간 |
|---|---:|---:|
| Partial FT Baseline | 90.96% | 81.70초 |
| W1 | 91.4068% | 87.66초 |
| C1 | 91.8708% | 90.53초 |
| C5 | 92.0286% | 80.43초 |
| N3 | 92.3745% | 137.75초 |
| N5 | **93.0019%** | 127.17초 |

N5의 평균 F1은 Baseline 대비 약 2.04%p 개선되었으며 평균 학습 시간은 약 45.47초 증가하였다. 이는 여러 조건을 함께 변경한 결과이며 특정 조건 하나의 효과로 해석하지 않았다.

**관련 코드:** `06_tuning_2_신유정.ipynb`

## 최종 모델 선정 및 Test 평가

### 최종 N5 구성

| 항목 | 설정 |
|---|---|
| 모델 | ResNet18, ImageNet 사전학습 가중치 |
| Backbone 학습 | conv1·bn1·layer1~3 동결, layer4 미세조정 |
| Classifier | 새 FC Layer 512→8 |
| 전체 / 학습 가능 파라미터 | 11,180,616 / 8,397,832 (75.11%) |
| 전처리 | 공식 BBox + 각 방향 50% 여백 → 정사각형 방향 확장 → Crop → Resize/Padding 256px → ToTensor → ImageNet Normalize |
| Train 학습 증강 | Horizontal Flip(p=0.5), 평가 시 모두 제외 |
| Optimizer / Loss | Adam / CrossEntropyLoss(클래스 가중치 없음) |
| LR / Weight Decay | 0.0005 / 0.0001 |
| Batch / Epoch | 32 / 30 |
| Seed / 최고 체크포인트 | 42 / Epoch 22 |

```text
원본 RGB → 맥락 보존형 Crop → Resize/Padding → Tensor → Normalize
        → (Train에만 좌우 반전) → ResNet18 Backbone
        → layer4 → Adaptive Average Pooling → Flatten(512)
        → FC(8 logits) → argmax → 행동 클래스
```

학습 시에는 CrossEntropyLoss로 오차를 계산하고 역전파 및 Adam 업데이트를 수행하였다. 최종 평가에서는 저장된 전체 모델 가중치를 복원하고 `model.eval()`과 `torch.inference_mode()`로 추론만 수행하였다. 개인 N5에서는 별도 객체 검출 모델을 학습하지 않았으며, 공식 인물 위치 주석을 활용하는 행동 분류 모델을 구성하였다.

### 최종 평가 절차 및 검증

기존 N5 저장 가중치 `N5_seed42_best.pth`를 복원한 뒤 Validation 예측 160/160장과 5개 평가지표가 기존 기록과 일치하는지 검증하였다. Test 원본 1,231장에 해당하는 공식 XML을 연결하고 모든 이미지의 파일명, 크기 및 BBox 좌표를 검증하였다(1,231/1,231, 오류 0건). 원본 Test 이미지에 고정 전처리만 적용하였고 데이터 증강, 추가 학습, 클래스 가중치, 앙상블 및 Soft Voting은 사용하지 않았다.

### Validation vs Test

| 지표 | Validation | Test | Test − Validation |
|---|---:|---:|---:|
| 이미지 수 | 160 | 1,231 | — |
| Loss | 0.283369 | 0.207208 | −0.076162 |
| Accuracy | 94.3750% | 93.9074% | −0.4676%p |
| Macro Precision | 94.6685% | 93.1371% | −1.5315%p |
| Macro Recall | 94.3750% | 93.3587% | −1.0163%p |
| **Macro F1** | **94.1910%** | **93.2136%** | **−0.9774%p** |
| 정분류 / 오분류 | 151 / 9 | 1,156 / 75 | — |

![Validation vs Test](readme_images/validation_test_comparison.png)

최종 Test에서도 93% 이상의 Macro F1과 Accuracy를 확보하였다. Validation 대비 Macro F1 하락 폭이 1%p 미만이었다. Train F1은 100%로 Train–Test 격차 약 6.79%p가 남아 과적합이 완전히 해결되었다고 판단하지 않았다. Loss 감소와 F1 감소는 평가 지표의 정의와 데이터 구성 차이로 동시에 나타날 수 있으며, 그 직접적인 원인은 별도 확률 분포 분석 없이는 확정할 수 없다.

### 클래스별 최종 성능 및 혼동 행렬

![Test confusion matrix](readme_images/test_confusion_matrix.png)

![Test class metrics](readme_images/test_class_metrics.png)

| 클래스 | Test Precision | Test Recall | Test F1 | 오류 / 전체 |
|---|---:|---:|---:|---:|
| 등반 | 96.04% | 99.49% | 97.73% | 1/195 |
| 점프 | 93.26% | 85.13% | 89.01% | 29/195 |
| 자전거 타기 | 97.46% | 99.48% | 98.46% | 1/193 |
| 승마 | 97.50% | 99.49% | 98.48% | 1/196 |
| 노 젓기 | 93.18% | 96.47% | 94.80% | 3/85 |
| 달리기 | 88.74% | 88.74% | 88.74% | 17/151 |
| 활쏘기 | 93.91% | 94.74% | 94.32% | 6/114 |
| 프리스비 던지기 | 85.00% | 83.33% | 84.16% | 17/102 |

전체 오류 75건 중 점프·달리기·프리스비에서 63건(84%)이 발생하였다. 세 클래스 간 상호 오분류는 38건(50.67%)이었다. 특히 점프→달리기 10건, 달리기→프리스비 9건, 프리스비→달리기 7건을 확인하였다. 기존 Validation의 취약 클래스 분석과 연결되지만, Test 오분류 원본의 개별 원인까지 확인했다고 주장하지 않는다.

### 인물 크기별 평가와 클래스 구성의 영향

![Test accuracy by person size](readme_images/test_group_accuracy.png)

| 그룹 | 이미지 수 | 정분류 | 오류 | Accuracy |
|---|---:|---:|---:|---:|
| Small | 295 | 282 | 13 | 95.5932% |
| Comparison | 936 | 874 | 62 | 93.3761% |

Small 그룹의 전체 Accuracy는 +2.22%p 높았지만, 승마·노 젓기 비중이 Small 52.54%, Comparison 13.46%로 크게 달랐다. 동일 클래스 내 비교에서도 점프(Small 16/21, 76.19% vs Comparison 150/174, 86.21%), 활쏘기(5/6, 83.33% vs 103/108, 95.37%), 프리스비(4/7, 57.14% vs 81/95, 85.26%)는 Small이 낮았다. 8개 클래스별 Recall을 동일한 비중으로 평균하면 Small 약 87.95%, Comparison 약 93.43%였다. 따라서 작은 인물 인식 문제가 모두 해결되었다고 해석하지 않았다. 인물 BBox 면적은 도구 크기의 직접적인 측정값이 아니며 일부 그룹의 표본도 적다.

### 높은 확률의 오분류 및 평가 비용

`throwing_frisby_143.jpg`는 달리기로 99.9782%의 Softmax 확률을 기록하며 오분류되었다. 높은 확률만으로 올바른 예측을 보장할 수 없다는 한계를 확인하였다. 이 수치는 보정된 신뢰 확률이 아니며, 해당 이미지의 오분류 원인 자체는 원본을 추가로 확인해야 한다.

| 비용 항목 | 실제 결과 |
|---|---:|
| N5 Seed 42 학습(30 Epoch, Train+Validation) | 100.757014초 |
| Test 전체 평가 | 4.478748초 |
| 이미지당 평균 평가 시간 | 0.003638초 |
| 초당 처리 이미지 수 | 274.8536장 |

평가 시간은 Batch 32의 이미지 로딩, 전처리, GPU 전송, 추론 및 결과 수집 등을 포함한다. 인물 검출 시간은 포함되지 않으며 단일 이미지 서비스 응답 시간으로 해석하지 않는다.

### 결과 보존 및 재현성

최종 평가 결과는 `outputs/final_test/N5_seed42_20261204_144623_346581/`에 신규 저장하였다. 전체 16개 결과 파일의 존재와 비어 있지 않음을 검증하고, 저장된 1,231장 예측에서 Confusion Matrix, Accuracy 및 Macro F1 재계산 일치를 확인하였다. 핵심 파일: `test_metrics.csv`, `test_predictions.csv`, `test_bbox_mapping.csv`, `test_class_metrics.csv`, `test_confusion_matrix.csv`, `validation_test_comparison.csv`, `test_group_summary.csv`, `test_class_group_summary.csv`, `test_errors.csv`, `test_error_pairs.csv`, `test_high_confidence_errors.csv`. 해당 경로는 실험 당시 로컬 결과 경로이며 원격 저장소 포함 여부는 별도 확인이 필요하다.

## Streamlit 구현

<!-- 실제 구현한 Streamlit 코드, 연결 모델, 실행 명령 및 캡처를 확인한 뒤 작성. 팀 모델과 개인 N5를 구분한다. -->

## 개인 수행 과정에서 중요했던 판단과 배운 점

| 문제 상황 | 수행한 시도 | 최종 판단 |
|---|---|---|
| 물리적 특성 가설 대부분 미지지 | 기존 기준 유지, 이미지별 예측 연결, 의미적 관찰 및 조건별 오류율 비교 | 가설과 다른 결과도 개선 방향의 근거로 활용 |
| 작은 도구 인식 문제 | 224→256px 비교, 작은 도구 그룹 오류율 확인 | 전체 F1 상승만으로 문제 해결을 판단하지 않음 |
| Strict Crop 후 일부 클래스 성능 하락 | 원본 및 Crop 오분류 이미지 직접 검토, N1·N2·N3 설계 | 인물과 주변 맥락을 함께 확보하는 방법 선택 |
| 초기 전체 이미지 증강 효과 제한 | N3를 기준으로 N5의 약한 증강을 재검증 | 증강 효과는 입력 구성과 클래스에 따라 달라질 수 있음 |
| N5에서 신규 달리기 오류 발생 | 동일 이미지 비교, 확률 Margin·가중치 진단 및 Multi-Seed 오류 추적 | 전체 성능, 개선·악화 사례, 지속 오류를 함께 판단 |
| 마지막 규제 조정 | N6·N7 비교, 30 Epoch 학습 곡선과 Loss·F1·비용 검토 | 낮은 Loss만 추구하지 않고 N5 유지 |
| 최종 평가의 독립성 | 모델 선정 후 체크포인트 복원, BBox 매핑 및 Validation 재현 검증 | Test 결과를 추가 튜닝에 활용하지 않음 |

이번 프로젝트에서 가장 중요하게 배운 점은 실험에서 기대한 결과가 나오지 않았을 때 그 이유를 검토하고, 실제 오분류 이미지와 정량적 결과를 연결해 다음 방법을 선정하는 과정으로, 사전학습의 효과, 전처리와 모델 학습의 차이, 성능과 학습 비용의 상충, 단일 Seed 결과의 한계 및 재현성 관리의 중요성을 실제 실험을 통해 확인하였다.

## 활용 가능성 및 한계

- 제한된 학습 데이터에서 정지 이미지의 8개 행동 분류에 활용할 수 있는 모델을 확보하였다. 다만 공식 Bounding Box가 주어진 데이터셋 조건의 결과이며 일반 이미지에서는 인물 검출과 Crop에 대한 추가 검증이 필요하다.
- Train 640장과 Validation 160장이라는 제한된 표본, 반복적인 Validation 기반 모델 선정으로 인해 검증 데이터에 대한 과도한 최적화 가능성이 있다. Test를 이용한 후속 튜닝은 수행하지 않았다.
- 정지 이미지만으로 달리기·점프·프리스비처럼 비슷한 자세와 복합 행동을 구별하는 데 한계가 있다. Crop 밖의 도구나 배경이 모델 입력에서 제외될 수도 있다.
- 조건별 그룹 비교는 탐색적 분석으로 클래스 구성·표본 수·관찰 기준의 영향을 받는다. 인과관계나 통계적 유의성을 입증하지 않았다.
- 이미지 ID·파일명 중복 검사와 완전 중복 검사 결과는 유사 장면이나 의미적 중복이 없음을 보장하지 않는다. 유사 이미지 후보 28쌍의 잔여 데이터 누수 가능성을 고려해야 한다.
- N5는 N3 대비 평균 F1을 높였으나 Seed 간 변동이 증가하고 일부 클래스 성능은 하락하였다. N6·N7은 단일 Seed 결과이므로 안정성이나 인과관계를 확대 해석하지 않는다.
- ImageNet 사전학습 데이터와 목표 데이터의 도메인 유사성 정량 비교, 외부 데이터셋 평가, 자동 인물 검출 기반 평가 및 확률 보정은 후속 검토 대상으로 남겨둔다.
