# 정지 이미지 기반 사람 행동 분류 — ResNet18 Scratch vs Transfer Learning

Stanford 40 Actions에서 고른 8개 행동(Train 640장)을 ResNet18로 분류했습니다. 사전학습 가중치 없이 처음부터 학습한 Scratch와 Transfer Learning(Feature Extraction / Partial / Full Fine-tuning)을 같은 데이터 분할과 같은 지표(Validation Macro F1)로 비교했습니다.

공통 기준선(224 Padding, Seed 42)에서 Macro F1은 Scratch 0.5837, Feature Extraction 0.8765, Full Fine-tuning 0.8913이었습니다. 이후 전처리, 하이퍼파라미터, 학습 범위를 차례로 바꾸고 각 단계를 3개 Seed로 검증했습니다. 오류 분석(정량 분석, 블라인드 육안 관찰, VLM, Grad-CAM)에서 세운 가설로 개선 실험도 진행했습니다. 개인 최종 후보는 **Partial Fine-tuning(layer3+layer4+fc) + CenterCrop 320**(IMP-CROP01)이며, Validation Macro F1은 **0.9366 ± 0.0065**(3 Seed)입니다.

> ⚠️ **초안 상태 (2026-12-03 기준)**: Test 평가(17번)와 팀 최종 모델 결정은 아직 진행 전입니다. `TODO` 표시된 항목은 결과가 나오면 채웁니다. 아래 수치는 모두 Validation 결과입니다.

---

## 1. 프로젝트 개요

- **해결하려던 문제:** 스포츠·활동 콘텐츠 플랫폼에서 이미지 속 사람의 행동을 자동으로 태깅하는 상황을 가정했습니다. 정지 이미지 한 장으로 8개 행동을 분류합니다. 같은 행동도 촬영 각도, 인물 크기, 가림, 배경에 따라 다르게 보이고, 다른 행동(예: 점프 vs 달리기)이 비슷한 자세로 보일 수 있습니다.
- **목표:** 학습 데이터가 적을 때(클래스별 80장) Scratch와 Transfer Learning이 성능, 학습 효율, 과적합에서 어떻게 다른지 확인합니다. 오류 분석에서 얻은 가설로 모델을 개선합니다.
- **평가 기준**
  - 핵심 지표는 **Validation Macro F1**입니다. Train·Validation은 클래스가 균등하지만 Test는 클래스별 85~196장으로 불균형하고, 특정 클래스가 무너지는 것을 놓치지 않아야 하기 때문입니다.
  - 보조 지표는 클래스별 Precision·Recall·F1, Confusion Matrix, Train–Val F1 차이, 학습 가능 파라미터 수, epoch당·총 학습 시간입니다.
  - Validation이 160장(1장 ≈ 0.6%p)이라 단일 Seed의 작은 차이는 판단에 쓰지 않습니다. 주요 비교는 **Seed 42 / 123 / 2026의 평균 ± 표본 표준편차**로 합니다.
  - 중요하게 본 오류는 자세가 비슷한 클래스 간 혼동(Running↔Jumping)과 작은 도구 클래스(Shooting Arrow, Throwing Frisbee)의 Recall 저하입니다.

| 항목 | 내용 |
|---|---|
| 기간 | 2026.11.26 ~ 2026.12.07 |
| 사용 데이터 | Stanford 40 Actions 중 8개 행동 선정 교육용 데이터 (2,031장) — [원본](https://vision.stanford.edu/Datasets/40actions.html) |
| 주요 기술 | Python 3.14, PyTorch 2.10 (CUDA 12.8), torchvision 0.25, scikit-learn, pandas, matplotlib/seaborn, imagehash, OpenAI API (VLM), Mask R-CNN (torchvision, 증강용 검출) |
| 실행 환경 | Windows 11 노트북, NVIDIA GeForce RTX 5060 Laptop GPU (8GB) |

**클래스 구성 (target_id)**

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| 등반 Climbing | 점프 Jumping | 자전거 타기 Riding Bike | 승마 Riding Horse | 보트 노 젓기 Rowing Boat | 달리기 Running | 활쏘기 Shooting Arrow | 프리스비 던지기 Throwing Frisbee |

---

## 2. 프로젝트 구조

```text
human-action-classification/
├── README.md
├── pyproject.toml / uv.lock / .python-version
├── data/                         # Git 미포함 (아래 "데이터 준비" 참고)
│   ├── metadata.csv
│   ├── class_mapping.csv
│   ├── class_counts.csv
│   └── images/
├── src/
│   ├── preprocessing.py          # Resize+Padding, Dataset, DataLoader, seed 고정
│   ├── training.py               # fit(), BN 고정 옵션, 결과 저장
│   ├── evaluation.py             # 평가, 클래스별 분석, 예측 저장
│   └── visualization.py          # 학습 곡선, Confusion Matrix 등
├── notebooks/
│   ├── 01_eda.ipynb ~ 07_basic_tuning.ipynb          # 공통 기준선 (팀 공통 흐름)
│   ├── 08 ~ 10                                        # 전처리 탐색 및 Multi-Seed 검증
│   ├── 11_hyperparameter_tuning.ipynb
│   ├── 12_partial_fine_tuning.ipynb
│   ├── 13_multi_seed_validation.ipynb
│   ├── 14_quantitative_error_analysis.ipynb
│   ├── 15_qualitative_error_analysis.ipynb           # 육안 관찰 + VLM + Grad-CAM
│   ├── 16_error_based_improvement.ipynb              # 배경 흐리기/교체, CenterCrop
│   └── 16-1_centercrop_resolution.ipynb
├── results/                      # 실험별 history/summary/예측/클래스별 지표 CSV, VLM 원문
├── figures/                      # 주요 시각화
└── outputs/                      # 체크포인트 (Git 미포함)
```

---

## 3. 설치 및 실행 방법

### 환경 설치

```bash
git clone <repository-url>
cd human-action-classification
uv sync
```

- Python 버전은 `.python-version`(3.14)을, 패키지 버전은 `pyproject.toml`과 `uv.lock`을 참고합니다. PyTorch는 CUDA 12.8 인덱스에서 설치됩니다.
- VS Code에서 Notebook을 열고 **Select Kernel**에서 프로젝트 `.venv`를 선택합니다.

### 데이터 준비

1. 과정에서 제공한 데이터(Stanford 40 Actions 8개 행동 선정본)를 받아 `data/` 아래에 `metadata.csv`, `class_mapping.csv`, `class_counts.csv`, `images/`가 오도록 놓습니다. 경로는 `metadata.csv`의 `image_path`(data 폴더 기준 상대 경로)를 따릅니다.
2. VLM 분석(15, 16번)을 다시 실행하려면 프로젝트 루트의 `.env`에 `OPENAI_API_KEY`를 넣습니다. 응답은 `results/.../vlm/<prompt_version>/raw/`에 캐시되어 있어서, 같은 설정이면 API를 다시 호출하지 않습니다.
3. 원본 데이터와 이미지의 이용·배포는 Stanford 40 Actions 원본 이용 조건을 따릅니다. 이 저장소에는 이미지를 포함하지 않습니다.

### 실행 순서

| 순서 | 파일 | 내용 |
|---|---|---|
| 1 | `01_eda.ipynb` | 데이터 구조, 품질(중복·누수), 해상도·종횡비, 정성 관찰, 전처리 방식 비교 |
| 2 | `02_preprocessing.ipynb` | Resize+Padding(224), 정규화, Dataset/DataLoader |
| 3~5 | `03_scratch` / `04_feature_extraction` / `05_fine_tuning` | 세 학습 전략 기준선 |
| 6~7 | `06_baseline_comparison` / `07_basic_tuning` | 기준선 비교, LR·Weight Decay 기본 튜닝 |
| 8~10 | `08`~`10` | 전처리 26개 조합 탐색 → 전략별 검증 → 3 Seed 검증 |
| 11~13 | `11`~`13` | 하이퍼파라미터 단계별 탐색, Partial FT, 후보 Multi-Seed 검증 |
| 14~15 | `14`~`15` | 정량 오류 분석, 블라인드 육안 관찰·VLM·Grad-CAM |
| 16 | `16`, `16-1` | 오류 분석 기반 개선 실험, CenterCrop 해상도 비교 |
| 17 | `TODO` | 최종 모델 확정 후 Test 1회 평가 |

- 08번 이후 노트북은 설정과 코드의 해시로 결과 폴더를 나누고 `DONE` 마커를 확인합니다. 이미 끝난 실험은 다시 학습하지 않습니다.
- 학습 시간은 노트북 GPU에서 측정했습니다. 전원 연결 상태와 세션에 따라 달라질 수 있습니다.

---

## 4. 수행 내역

| 작업 구분 | 직접 수행한 작업 | 근거 자료 |
|---|---|---|
| 문제 정의·EDA | 메타데이터·파일 무결성 점검, SHA-256 파일/픽셀 해시와 pHash(거리 ≤5)로 중복·유사 이미지 및 split 간 누수 점검, 해상도·종횡비·RGB 분포 분석, 클래스별 정성 관찰과 가설 H1~H5 수립 | `01_eda.ipynb` |
| 전처리 | Direct Resize / Center Crop / Resize+Padding을 정성·정량 비교한 뒤 224 Padding을 공통 기준으로 정함, 공통 모듈(`src/`) 구현 | `01`, `02`, `src/preprocessing.py` |
| 기준선 학습 | Scratch, Feature Extraction(백본·BN 고정), Full FT(차등 LR) 기준선 학습과 비교 | `03`~`06` |
| 튜닝 | 기본 튜닝 11회, 전처리 탐색(FT 26개 조합 + 전략별 18회 + 3 Seed 검증 24회), 단계별 하이퍼파라미터 탐색 23회, Partial FT 5회 | `07`~`12` |
| Multi-Seed 검증 | 전략별 후보 8개 × 3 Seed, 평균±표준편차, 같은 Seed끼리 비교, 클래스별·효율 비교 | `10`, `13` |
| 오류 분석 | 이미지 단위 예측 변화, Seed 반복 오류, Confidence, 해상도·Padding과 오류의 관계, 정성 분석 대상 28장 선정 | `14` |
| VLM·Grad-CAM | 블라인드 육안 관찰 기준 설계, VLM 2단계(블라인드/정보 제공) 분석, 사람–VLM 일치도와 유도 편향 검증, Grad-CAM 반응 영역 분석 | `15` |
| 개선 실험 | 배경 가설 검증(VLM 300장 배경 관찰 + 사람 검수 30장), 배경 흐리기·전체 흐리기·배경 교체·CenterCrop을 각 3 Seed로 실험, 판단 기준은 실험 전에 정함 | `16`, `16-1` |
| 문서화 | 실험별 설정·결과·체크포인트 경로 자동 기록, 노트북마다 결과 해석과 한계 정리 | `results/`, 각 노트북 결론 셀 |

---

## 5. 문제 해결 과정

### 5.1 데이터 이해와 전처리 결정 (EDA)

- **품질:** 결측, 라벨 매핑 불일치, 손상 이미지, 완전 중복(파일·픽셀 해시)이 없었습니다. pHash 거리 5 이하인 유사 이미지 후보도 없었고, split을 가로지르는 `group_id`도 없었습니다. 그래서 제공된 분할을 그대로 썼습니다. 다만 `group_id`는 사람 ID가 아니므로 **인물 단위 분리는 보장되지 않습니다.**
- **종횡비:** 0.46~2.79로 넓게 분포했습니다(가로형 56.6%, 세로형 42.3%). 클래스별 방향 차이도 컸습니다(Rowing Boat 가로형 93.75%, Running 세로형 66.25%).
- **전처리 선택:** 정사각형 입력으로 바꾸면 평균 27.33%의 영역이 잘리거나(Center Crop) 여백이 됩니다(Padding). 신체와 도구, 둘 사이의 공간 관계를 보존하려고 **224 Resize + Padding**(여백색은 ImageNet mean)을 공통 기준선으로 정했습니다. 단, 이것은 EDA를 근거로 한 판단이었고, 성능상 더 나은지는 이후 실험으로 확인했습니다(→ 5.4에서 판단이 바뀜).
- **분석 가설(H1~H5):** 점프↔달리기 자세 혼동, 자전거·말에서 사전학습 객체 특징의 효과, 작은 도구(활·프리스비)의 정보 손실, 배경 의존, 가림·다수 인물의 영향.

### 5.2 Scratch vs Transfer Learning — 왜 Partial Fine-tuning까지 갔는가

- 기준선에서 Scratch는 Train F1이 1.0에 도달했지만 Val F1은 0.58 수준이었습니다(격차 41.63%p). 클래스당 80장으로는 일반화가 어려웠습니다.
- Feature Extraction은 학습 파라미터가 4,104개(0.037%)뿐이었는데도 Macro F1 0.8765를 기록했고, Validation Loss와 격차도 가장 작았습니다.
- Full FT는 F1이 가장 높았지만(0.8913) FE보다 정분류가 **2장** 많은 수준이었고, Epoch 3에서 Train F1이 1.0이 되어 과적합 징후가 있었습니다.
- 그래서 FE와 Full FT 사이의 **학습 범위**를 바꿔 보는 Partial FT(layer4+fc, layer3+layer4+fc)를 추가했습니다. 3 Seed 평균에서 PFT-02(layer3+layer4+fc)가 가장 높았지만, Transfer Learning 전략 간 차이는 1%p 미만이었습니다.

### 5.3 중요한 문제와 판단 ① — 단일 Seed 결과는 뒤집힌다

- **문제·관찰:** 07번 기본 튜닝에서 FE의 LR 3e-3이 F1을 0.42%p 올렸지만, Validation Loss와 격차도 함께 커졌습니다. 08번에서는 같은 FT 기준선 설정을 다시 돌렸더니 05번(0.8913)과 다른 값(0.8659)이 나왔습니다.
- **판단 근거:** Validation 1장이 0.6%p이고, 같은 설정에서도 실행에 따라 2%p 이상 차이가 났습니다.
- **수행한 작업:** 이후 주요 후보는 모두 3 Seed로 다시 학습했습니다. 채택 규칙은 "평균 차이가 표준편차보다 크고, 같은 Seed끼리 비교해 3개 모두 개선"으로 정했습니다.
- **판단의 변화:** FE 후보 순위가 Multi-Seed 이후 **역전**되었습니다(단일 Seed 1위 FE-OPT01 → 3 Seed 1위 FE-LR02). Full FT의 튜닝 효과(Seed 42에서 +1.38%p)도 Seed 123에서는 오히려 하락했습니다. 그래서 단일 Seed 결과는 "후보 선정용"으로만 썼습니다.

### 5.4 중요한 문제와 판단 ② — 배경 가설은 지지됐지만 개선은 다른 곳에서 나왔다

- **문제·관찰:** Transfer Learning 모델 공통으로 Running(Recall 약 0.68)과 Throwing Frisbee가 가장 약했습니다. Seed 42 기준 세 TL 전략이 모두 틀린 이미지는 8장이었고(Running 4, Frisbee 4), 그중 6장은 3전략 × 3 Seed = 9회 모두 오분류되었습니다.
- **판단 근거:**
  - 라벨을 가린 채 관찰했을 때, 사람과 VLM 모두 이 6장을 정답 클래스로 판단했습니다. 즉 이미지 자체가 모호한 것이 아니라, 모델이 정보를 활용하지 못한 것으로 보았습니다.
  - Grad-CAM을 보면 Running 지속 오류 3장은 배경(철교, 운동기구, 잔디)에 반응했고, 안정적인 정분류 사례는 인물에 반응했습니다.
  - Train 배경 분포를 보면 Running의 66.2%가 도로·트랙, Frisbee의 75.0%가 탁 트인 잔디였습니다. Validation에서 전형적이지 않은 장면의 Frisbee 정분류율은 0.333으로, 전형 장면(0.938)보다 훨씬 낮았습니다.
- **수행한 작업:** "모델이 행동보다 클래스별 전형 장면을 학습한다"는 가설을 세웠습니다. Mask R-CNN으로 사람·도구를 검출한 뒤 **배경 흐리기**와 **배경 교체**를 증강으로 실험했고, **전체 흐리기**를 대조군으로 두었습니다. 팀원 제안과 인물 크기(자세 구분) 근거로 **CenterCrop 320**도 함께 실험했습니다. 판단 기준은 실험 전에 정했습니다.
- **판단의 변화:**
  - 배경 흐리기와 배경 교체는 모두 기준(PFT-02)보다 낮았습니다. 발밑 지면이 남고 합성 경계가 생기는 등 구현상의 한계가 있었으므로, 이 결과를 "배경은 원인이 아니다"라는 근거로 쓰지는 않았습니다.
  - CenterCrop은 3개 Seed 모두에서 개선되었습니다. Running→Jumping 오분류가 10건에서 4건으로 줄었습니다.
  - 다만 사전 기준 2(Running과 Frisbee Recall이 **모두** 향상)는 Frisbee 1장 때문에 충족하지 못했습니다. 사전 규칙에 따른 결론은 PFT-02 유지이며, 이 사실을 그대로 기록했습니다. 기준 2는 배경 가설용으로 설계된 것이라 CenterCrop의 근거와 맞지 않았다는 점을 함께 적고, IMP-CROP01을 **개인 최종 후보로 제안**했습니다. 이 결정은 Validation 결과를 본 뒤에 내린 판단이므로 선택 편향 가능성이 있습니다.

---

## 6. 주요 실험 및 결과

> 별도 표기가 없으면 모두 **Validation (160장, 클래스당 20장)** 결과입니다. Checkpoint는 최고 Validation Macro F1 epoch 기준입니다.

### 6.1 학습 전략 비교 — 공통 기준선 (224 Padding, 증강 없음, Seed 42, 30 epoch)

| 비교 항목 | Scratch | Feature Extraction | Full Fine-tuning |
|---|---|---|---|
| 초기 가중치 | 무작위 (`weights=None`) | `IMAGENET1K_V1` | `IMAGENET1K_V1` |
| 학습 범위 | 전체 | fc만 (백본·BN 통계 고정) | 전체 (BN 통계 업데이트) |
| Optimizer / LR | Adam 1e-3 | Adam 1e-3 | Adam, backbone 1e-4 / fc 1e-3 |
| 전체 / 학습 가능 파라미터 | 11,180,616 / 11,180,616 | 11,180,616 / 4,104 (0.037%) | 11,180,616 / 11,180,616 |
| Best Epoch | 29 | 17 | 26 |
| Accuracy | 0.5875 | 0.8812 | 0.8938 |
| **Macro F1** | **0.5837** | **0.8765** | **0.8913** |
| Validation Loss | 1.9176 | 0.4087 | 0.4671 |
| Train–Val F1 격차 | 41.63%p | 10.49%p | 10.87%p |
| 오분류 수 | 66 | 19 | 17 |
| 총 학습 시간 (30 epoch) | 99.90초 | 73.02초 | 97.81초 |

- 공통 조건은 batch 32, CrossEntropyLoss, weight decay 0, scheduler 없음, ImageNet mean/std 정규화입니다. 세 전략은 학습률·학습 범위·BN 처리도 다르므로, **성능 차이를 사전학습 가중치만의 효과로 해석하지 않습니다.**
- FE는 학습 파라미터가 99.96% 줄었지만 학습 시간은 26.9%만 줄었습니다. 이미지 로딩과 백본 forward 연산은 여전히 필요하기 때문입니다.
- 이미지 단위로 보면 Scratch→FE에서 52장이 개선되고 5장이 악화되었습니다. FE→Full FT에서는 7장이 개선되고 5장이 악화되어, 순증가는 2장이지만 실제로 바뀐 이미지는 12장이었습니다.

### 6.2 주요 실험 및 개선 결과

| 시도 또는 방법 | 목적·변경 내용 | 검증 결과 | 해석 및 결정 |
|---|---|---|---|
| Scratch — 기본 튜닝 (07) | LR 5e-4·1e-4, WD 1e-4·1e-3을 하나씩 변경 | 최고 0.5412 (WD 1e-4) < 기준 0.5837 | 기준 유지 |
| FE / Full FT — 기본 튜닝 (07) | FE: LR 5e-4·3e-3, WD 1e-4 / FT: backbone LR 5e-5·1e-5, WD 1e-4·1e-3 | FE LR 3e-3: +0.42%p (Loss·격차 증가). FT는 모두 기준 이하 또는 동일 | 소폭 차이는 해석하지 않고 기준 유지 |
| 전처리 탐색 (08→09→10) | FT 26개 조합(Seed 42) → 상위 후보를 Scratch/FE로 확장 → 4개 조건 × 3 전략 × 3 Seed | 아래 표 6.3 | Scratch: **256 Padding**, FE·FT: **320 Padding + Flip + ColorJitter** |
| 하이퍼파라미터 단계 탐색 (11) | Stage1 LR → Stage2 Optimizer·WD → Stage3 Cosine (Seed 42, 23회) | Scratch 0.6010→0.6375 (AdamW+WD 0.01+Cosine), FE 개선 없음(0.9152), FT 0.9040→0.9178 (backbone LR 3e-5) | 전략별 후보 2개씩 Multi-Seed로 |
| Partial FT (12) | layer4+fc / layer3+layer4+fc, backbone LR, AdamW, 50 epoch | PFT-02 0.9172, PFT-LR01 0.9170 (Seed 42). 50 epoch는 최고 성능 개선 없음 | PFT-02, PFT-LR01을 Multi-Seed로 |
| Multi-Seed 후보 검증 (13) | 8개 후보 × 3 Seed | 아래 표 6.4 | 대표 모델: SC-OPT02 / FE-LR02 / **PFT-02** / FT-LR01 |
| 배경 흐리기 (16, IMP-BLUR01) | PFT-02 + 사람·도구 밖 영역 흐리기(p=0.5) | 0.9197 ± 0.0084 (−0.0021) | 사전 기준 1·2 미충족 → 채택 안 함 |
| 전체 흐리기 (대조군, IMP-BLUR02) | PFT-02 + 이미지 전체 흐리기 | 0.9193 ± 0.0095 (−0.0025) | 대조군이므로 개선책으로 쓰지 않음 |
| 배경 교체 (IMP-SWAP01) | PFT-02 + 배경을 다른 장면으로 교체 | 0.9180 ± 0.0060 (−0.0038) | 미충족 → 채택 안 함 |
| **CenterCrop 320 (IMP-CROP01)** | PFT-02의 Padding 320 → 짧은 변 320 Resize + CenterCrop 320 | **0.9366 ± 0.0065 (+0.0148, 3 Seed 모두 개선)** | 사전 기준 2만 미충족(Frisbee 1장) → **개인 최종 후보로 제안** (사후 판단 명시) |
| CenterCrop 448 (16-1, IMP-CROP02) | IMP-CROP01의 입력을 448로 | 0.9347 ± 0.0130 (CROP01 대비 −0.0019), epoch당 시간 약 2.3배 | 선택 규칙 미충족 → CROP01 유지 |

### 6.3 전처리 Multi-Seed 검증 (10번, 3 Seed 평균 ± 표준편차)

| 전처리 | Scratch | Feature Extraction | Full Fine-tuning |
|---|---|---|---|
| 224 Padding (기준선) | 0.5104 ± 0.0181 | 0.8837 ± 0.0106 | 0.8851 ± 0.0169 |
| 256 Padding | **0.5428 ± 0.0555** | 0.8842 ± 0.0078 | 0.9054 ± 0.0004 |
| 320 Padding | 0.4968 ± 0.0040 | 0.9061 ± 0.0041 | 0.9085 ± 0.0020 |
| 320 Padding + Flip + ColorJitter | 0.4936 ± 0.0223 | **0.9127 ± 0.0037** | **0.9155 ± 0.0105** |

- 사전학습 모델은 입력 해상도를 키우면 3개 Seed 모두 개선되었습니다. Scratch는 반대로 256이 가장 좋았고, 320에서는 오히려 하락했습니다. 표준편차도 커서 결론이 불안정합니다.
- 이 단계부터 **전략별로 전처리가 달라졌습니다.** 이후 전략 간 비교는 "전략별 최적 설정끼리의 비교"이며, 6.1의 공통 기준선 비교와는 구분해야 합니다.

### 6.4 학습 전략별 대표 모델 (13번, 3 Seed)

| 전략 | 대표 모델 | 설정 요약 | Macro F1 (평균 ± 표준편차) | 학습 가능 파라미터 | Train–Val 격차 | epoch당 시간 |
|---|---|---|---|---|---|---|
| Scratch | SC-OPT02 | 256 Pad, AdamW 1e-3, WD 0.01 | 0.5796 ± 0.0578 | 11,180,616 (100%) | 41.73%p | 4.31초 |
| Feature Extraction | FE-LR02 | 320 Pad+Flip+Color, fc LR 3e-3 | 0.9155 ± 0.0006 | 4,104 (0.037%) | 4.49%p | 6.89초 |
| **Partial FT** | **PFT-02** | 320 Pad+Flip+Color, layer3+4+fc, Adam (backbone 1e-4 / fc 1e-3) | **0.9218 ± 0.0040** | 10,497,544 (93.9%) | 7.30%p | 7.21초 |
| Full FT | FT-LR01 | 320 Pad+Flip+Color, backbone LR 3e-5 / fc 1e-3 | 0.9175 ± 0.0009 | 11,180,616 (100%) | 7.68%p | 7.61초 |

- Transfer Learning 3전략 간 평균 차이는 1%p 미만입니다. **FE-LR02는 0.037%의 파라미터로 가장 안정적인(표준편차 0.0006) 결과**를 냈습니다. 학습 효율까지 고려하면 FE도 충분히 경쟁력 있는 선택지입니다.
- Scratch는 해상도(256)가 달라서 epoch당 시간을 TL과 직접 비교하지 않습니다. FT-OPT01은 Seed 123에서 한 epoch가 비정상적으로 지연되어(1,936.59초) 시간 비교에서 제외했습니다.
- TL 공통 취약 클래스는 **Running(Recall 0.65~0.70), Throwing Frisbee, Jumping(Precision 낮음 = 다른 클래스가 Jumping으로 흡수됨)**이었습니다.

### 6.5 오류 분석 → VLM → 개선 가설

**정량 분석 (14번)**
- 3 Seed 모두 정분류된 이미지 비율은 Scratch 39.4%, FE 90.0%, Partial FT 90.0%, Full FT 88.75%였습니다.
- 원본 해상도와 Padding 비율이 커질수록 오류율이 단조롭게 증가하는 관계는 없었습니다(Rowing Boat는 High Padding 60%여도 안정적).
- 정분류·오분류·개선 사례를 섞어 정성 분석 대상 **28장**을 골랐습니다. 공통 오분류, Seed 반복 오류, 고확신 오분류, 전략별 개별 오류, Running Medium Padding, 개선 사례, 안정적 정분류가 포함됩니다.

**VLM 분석 (15번)**

| 항목 | 내용 |
|---|---|
| 모델 | `gpt-6-luna` (OpenAI Responses API, Structured Outputs strict, image detail high) |
| 대상 | Validation 28장 (Test 미사용) |
| 설계 | A단계: 이미지 + 클래스 정의만 제공(블라인드, 2회 반복) / B단계: 실제 클래스와 모델의 경쟁 클래스를 추가로 제공(1회) |
| 호출·비용 | 84회, 실패 0, 입력 117,421 / 출력 54,820 토큰, 약 $0.039 |
| 기록 | 프롬프트 버전 `c5da9a7cbc`, 응답 원문, 모델명, 호출 시각 (`results/qualitative_error_analysis/vlm/`) |

- **VLM 출력 검증:** 반복 호출(A1 vs A2)에서 12개 항목 중 9개가 28장 중 26장 이상 일치했습니다. 그러나 정답 정보를 주면(B단계) `ground_contact` 6건이 unclear로, `static_ambiguity` 4건이 ambiguous로 바뀌었습니다. 이 **유도 편향** 때문에 B단계 결과는 "가설"로만 사용했습니다.
- 육안 관찰과 VLM이 불일치한 57건을 재검토했습니다. VLM이 타당한 경우 33건, 육안이 타당한 경우 14건, 둘 다 가능한 경우 10건이었습니다. B단계의 `pose_similarity`는 28장 모두에 제시되어 구분력이 없었습니다.
- **결론:** 오류와 정분류를 가른 것은 관찰 항목(인물 크기, 도구 가시성, 인원수)이 아니라 **Grad-CAM 반응 영역(인물 vs 배경)**이었습니다. 이를 근거로 배경 가설을 세웠습니다.
- 사람과 VLM의 판단도 엇갈린 Q11(광각 저각 Running)과 Q19(계단 위 뒷모습 Running)는 **정지 이미지의 한계**로 기록했습니다.

**배경 가설 검증 (16번 1단계)** — Running·Frisbee·Jumping 300장(Train 240 + Val 60)의 배경을 VLM으로 블라인드 관찰했습니다(호출 300회, 약 $0.035, 사람 검수 30장, 파생 변수 일치율 0.933).

| 근거 | Running | Throwing Frisbee |
|---|---|---|
| Train 전형 장면 비율 | 도로·트랙 0.662 | 탁 트인 잔디 0.750 |
| Val 비전형 장면 정분류율 | 0.619 (전형 0.718) | 0.333 (전형 0.938) |
| 설명되지 않는 오류 | 도로 위 Running→Jumping 4장 | – |

### 6.6 개선 실험 결과 (PFT-02 기준, 3 Seed)

| 조건 | Seed 42 | Seed 123 | Seed 2026 | 평균 ± 표준편차 | 기준 대비 |
|---|---|---|---|---|---|
| PFT-02 (Padding 320, 기준) | 0.9172 | 0.9238 | 0.9245 | 0.9218 ± 0.0040 | – |
| IMP-BLUR01 (배경 흐리기) | 0.9240 | 0.9101 | 0.9251 | 0.9197 ± 0.0084 | −0.0021 |
| IMP-SWAP01 (배경 교체) | 0.9241 | 0.9120 | 0.9179 | 0.9180 ± 0.0060 | −0.0038 |
| **IMP-CROP01 (CenterCrop 320)** | **0.9371** | **0.9299** | **0.9429** | **0.9366 ± 0.0065** | **+0.0148** |
| IMP-CROP02 (CenterCrop 448) | 0.9244 | 0.9305 | 0.9493 | 0.9347 ± 0.0130 | +0.0129 |

| 클래스 Recall / 오류 (3 Seed) | PFT-02 | IMP-BLUR01 | IMP-SWAP01 | IMP-CROP01 |
|---|---|---|---|---|
| Running Recall | 0.683 | 0.683 | 0.733 | **0.800** |
| Throwing Frisbee Recall | 0.817 | 0.800 | 0.783 | 0.800 |
| Climbing / Shooting Arrow Recall | 1.000 / 0.950 | 1.000 / 1.000 | 1.000 / 0.950 | 1.000 / 1.000 |
| Running → Jumping (합계) | 10 | 12 | 9 | **4** |
| 전체 오분류 (합계) | 37 | 38 | 39 | **30** |
| epoch당 시간 | 7.21초 | 10.18초 | 7.99초 | 6.74초 |

- **사전 판단 기준** (실험 전에 정함): ① 평균 차이가 표준편차보다 크고 3 Seed 모두 개선, ② Running·Frisbee Recall 모두 향상, ③ Climbing·Shooting Arrow Recall 하락이 0.05 이하.
- 배경 기반 방법이 실패한 원인 후보는 다음과 같습니다. 원본 유지 영역이 43~62%라 발밑 지면이 남았습니다. 흐리기 후에도 색이 남았습니다. 배경 교체는 합성 경계가 뚜렷했습니다. Running→Jumping 오류는 대부분 전형적인 도로 장면에서 발생해 배경만으로 설명되지 않았습니다.
- CenterCrop은 인물 확대, 가장자리 제거, Padding 제거가 **동시에** 일어납니다. 그래서 개선의 원인을 하나로 단정하지 않습니다. 08번(224, Seed 42)에서는 CenterCrop이 Padding보다 낮았으므로(0.8965 vs 0.9052), 해상도와 학습 설정에 따라 효과가 달라질 수 있습니다.

### 6.7 최종 결과 및 해석

- **개인 최종 후보:** IMP-CROP01. 설정은 ResNet18 `IMAGENET1K_V1`, layer3+layer4+fc 학습(고정 레이어 BN eval), Adam(backbone 1e-4 / fc 1e-3), WD 0, 30 epoch, batch 32입니다. 입력은 짧은 변 320 Resize + CenterCrop 320이고, Train 증강은 HorizontalFlip(p=0.5)과 ColorJitter(0.2, 0.2, 0.2, 0.02)입니다.
  - Validation Macro F1은 **0.9366 ± 0.0065** (Seed 42/123/2026)입니다.
  - 공통 기준선 Full FT(0.8913, Seed 42)와 비교하면 큰 차이지만, 전처리·학습 범위·하이퍼파라미터가 함께 바뀐 누적 결과입니다.
- **사전 규칙과의 관계:** 사전 규칙에 따른 결론은 PFT-02 유지였습니다. IMP-CROP01 제안은 Validation 결과를 본 뒤의 사후 판단이며, 4개 조건을 같은 Validation으로 비교해 하나를 고른 것이므로 **낙관 편향**이 있을 수 있습니다.
- **팀 최종 모델:** `TODO` — 팀 논의(Validation 기준)에서 확정합니다. 다른 팀원 결과와 조합한다면, 조합한 설정을 다시 학습·검증한 뒤 확정합니다.
- **Test 성능:** `TODO` — 최종 모델 확정 후 Test 1,231장에 **1회만** 평가합니다. Test 결과로 모델·전처리·Seed를 다시 고르지 않습니다. 평가에 쓸 Seed·체크포인트 선정 방식은 Test 전에 정합니다.

| 지표 (Test) | 값 |
|---|---|
| Accuracy | `TODO` |
| Macro F1 | `TODO` |
| 클래스별 Recall | `TODO` |

### 6.8 주요 결과 시각화

#### 공통 기준선 학습 곡선

![Baseline Learning Curves](figures/baseline_learning_curves.png)

Scratch는 Train F1이 1.0에 도달한 뒤에도 Validation이 크게 흔들렸습니다. 사전학습 모델은 초반 몇 epoch 안에 Validation 성능이 올라왔습니다. Full FT는 후반부에 Validation Loss가 다시 상승했습니다.

#### 공통 기준선 Confusion Matrix

![Baseline Confusion Matrices](figures/baseline_confusion_matrix_comparison.png)

Scratch의 주요 혼동은 승마→여러 클래스, 활쏘기↔프리스비, 점프↔달리기였습니다. Transfer Learning에서는 Running과 Throwing Frisbee에 오류가 집중되었습니다.

#### 후보별 Multi-Seed 성능

![Candidate Mean F1](results/multi_seed_validation/figures/candidate_mean_f1.png)

TL 후보들은 0.91~0.92 구간에 몰려 있고, Scratch는 평균이 낮고 변동이 컸습니다.

#### 지속 오류의 Grad-CAM

![Grad-CAM Common Errors](figures/qualitative_gradcam_common_errors.png)

Running 지속 오류는 배경 구조물에 반응했습니다. 이 관찰에서 배경 가설이 나왔습니다(가설일 뿐 원인으로 확정하지 않음).

#### 개선 실험 Macro F1

![Improvement Macro F1](results/error_based_improvement/figures/improvement_macro_f1.png)

배경 흐리기·교체는 기준과 비슷하거나 낮았습니다. CenterCrop만 3개 Seed 모두에서 기준보다 높았습니다.

#### 최종 모델 평가 (Test)

`TODO`: 17번 실행 후 `figures/final_test_confusion_matrix.png` 추가

---

## 7. 한계 및 배운 점

### 한계
- **Validation 재사용:** 전처리, 하이퍼파라미터, 학습 범위, 개선 방법을 모두 같은 Validation 160장으로 반복 선택했습니다. 또한 모든 조건에서 최고 Validation F1 checkpoint를 골랐으므로, Validation 점수는 낙관적일 수 있습니다.
- **Seed 3개:** 같은 Validation 이미지를 3번 평가한 것이라 독립 표본이 늘어난 것이 아닙니다. "평균 차이 > 표준편차" 규칙은 보수적인 채택 기준일 뿐 통계적 유의성 검정이 아닙니다.
- **재현성:** 같은 설정의 FT 기준선이 05번에서 0.8913, 08번 EXP00에서 0.8659로 달랐습니다. Seed를 고정해도 GPU 연산의 비결정성 때문에 결과가 달라질 수 있습니다.
- **여러 요인 동시 변경:** 전략 간 비교에서는 학습률·학습 범위·BN 처리가 함께 달랐습니다. Stage2 Optimizer 실험은 Optimizer와 WD를 함께 바꿨고, CenterCrop은 확대·크롭·Padding 제거를 함께 바꿨습니다. 그래서 각 요인의 단독 효과를 분리하지 못했습니다.
- **학습 시간:** 같은 GPU였지만 세션이 달랐고, 일부 이상치(한 epoch 1,936초 지연 등)는 제외했습니다. 시간 차이를 설정 차이만의 효과로 해석하지 않습니다.
- **VLM:** `gpt-6-luna`는 날짜가 고정된 스냅샷이 없어 재현이 보장되지 않습니다. 정보를 주면 판단을 보류하는 쪽으로 유도 편향이 있었고, 정분류 이미지에도 오류 요인을 제시했습니다. 육안 관찰은 관찰자 1인이 했고, 14번에서 이미지를 이미 본 뒤라 완전한 블라인드가 아니었습니다.
- **데이터:** `group_id`는 사람 ID가 아니라서 인물 단위 누수를 완전히 배제할 수 없습니다. 비전형 장면 표본이 매우 적었습니다(Val Frisbee 4장 등).
- **정지 이미지의 한계:** Running↔Jumping, 프리스비 투구 자세↔다른 자세처럼 시간 맥락이 필요한 구분은 한 장의 이미지로 어렵습니다(Q11, Q19).
- **데이터 이용 조건:** `TODO` — Stanford 40 Actions 이용 조건과 OpenAI API 입력 데이터 정책 확인 결과·확인 일자를 기록해야 합니다(15번 4.3 표 미작성).

### 배운 점
- **단일 Seed 1위는 후보일 뿐이다.** 단일 Seed 순위가 Multi-Seed 후 역전되고, Seed 42에서 보인 튜닝 효과가 다른 Seed에서 사라지는 것을 직접 확인했습니다. 이후에는 채택 기준을 실험 **전에** 정하고, 같은 Seed끼리 비교했습니다.
- **판단 기준도 가설에 맞게 설계해야 한다.** 배경 가설용 기준(Running·Frisbee 동시 향상)을 다른 근거로 한 CenterCrop에도 적용해서, 결과를 본 뒤 기준과 판단이 어긋나는 상황이 생겼습니다. 조건마다 근거에 맞는 기준을 따로 정했어야 했습니다.
- **VLM은 관찰 도구로 쓰기 전에 검증해야 한다.** 반복 안정성, 사람과의 일치도, 정보 제공 시의 변화를 확인한 뒤에야 블라인드 관찰 결과만 데이터로 쓸 수 있었습니다.
- **효율 지표는 성능과 따로 봐야 한다.** FE는 파라미터를 99.96% 줄였지만 학습 시간은 그만큼 줄지 않았고, 성능 차이는 1%p 안쪽이었습니다. "가장 높은 F1"과 "가장 합리적인 선택"은 다를 수 있습니다.

### 다음 접근
- Test 평가 전, Train+Val 교차검증이나 별도 hold-out으로 Validation 선택 편향의 크기를 추정해 봅니다.
- CenterCrop의 효과를 분해하는 통제 실험을 합니다(예: Padding을 유지하고 인물 영역만 확대 / CenterCrop에 Padding을 다시 추가).
- 원본 사람 바운딩 박스를 쓸 수 있다면, 전체 이미지와 인물 중심 Crop을 비교해 배경과 자세 정보의 기여를 분리합니다.

---

**데이터 출처:** B. Yao, X. Jiang, A. Khosla, A. L. Lin, L. Guibas, L. Fei-Fei. *Human Action Recognition by Learning Bases of Action Attributes and Parts.* ICCV 2011. 데이터와 이미지의 이용·배포는 원본 이용 조건을 따릅니다.
