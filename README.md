# 정지 이미지 기반 사람 행동 분류 — ResNet18 Scratch vs Transfer Learning

Stanford 40 Actions에서 고른 8개 행동(Train 640장)을 ResNet18로 분류했습니다. 사전학습 가중치 없이 처음부터 학습한 Scratch와 Transfer Learning(Feature Extraction / Partial / Full Fine-tuning)을 같은 데이터 분할과 같은 지표(Validation Macro F1)로 비교했습니다.

공통 기준선(224 Padding)을 3개 Seed로 검증한 결과, Macro F1은 Scratch 0.5104 ± 0.0181, Feature Extraction 0.8837 ± 0.0106, Full Fine-tuning 0.8851 ± 0.0169였습니다. 사전학습 가중치의 효과는 분명했지만, 백본 전체를 학습하는 추가 효과는 기준선 단계에서 확인되지 않았습니다. 이후 전처리, 하이퍼파라미터, 학습 범위를 차례로 바꾸고 각 단계를 3개 Seed로 검증했습니다. 오류 분석(정량 분석, 블라인드 육안 관찰, VLM, Grad-CAM)에서 세운 가설로 개선 실험도 진행했습니다. 개인 최종 후보는 **Partial Fine-tuning(layer3+layer4+fc) + CenterCrop 320**(IMP-CROP01)이며, Validation Macro F1은 **0.9366 ± 0.0065**(3 Seed)입니다.

> 팀 최종 모델을 Validation 기준으로 확정한 뒤, 개인 후보 IMP-CROP01을 참고용으로 Test에 1회 평가했습니다(17번, Macro F1 0.9284 ± 0.0025). 이 Test 결과는 모델 선택이나 튜닝 등 어떤 결정에도 사용하지 않았습니다. 별도 표기가 없는 수치는 모두 Validation 결과입니다.

---

## 1. 프로젝트 개요

- **해결하려던 문제:** 스포츠·활동 콘텐츠 플랫폼에서 이미지 속 사람의 행동을 자동으로 태깅하는 상황을 가정했습니다. 정지 이미지 한 장으로 8개 행동을 분류합니다. 같은 행동도 촬영 각도, 인물 크기, 가림, 배경에 따라 다르게 보이고, 다른 행동(예: 점프 vs 달리기)이 비슷한 자세로 보일 수 있습니다.
- **목표:** 학습 데이터가 적을 때(클래스별 80장) Scratch와 Transfer Learning이 성능, 학습 효율, 과적합에서 어떻게 다른지 확인합니다. 오류 분석에서 얻은 가설로 모델을 개선합니다.
- **평가 기준**
  - 핵심 지표는 **Validation Macro F1**입니다. Train·Validation은 클래스가 균등하지만 Test는 클래스별 85~196장으로 불균형하고, 특정 클래스가 무너지는 것을 놓치지 않아야 하기 때문입니다.
  - 보조 지표는 클래스별 Precision·Recall·F1, Confusion Matrix, Train–Val F1 차이, 학습 가능 파라미터 수, epoch당·총 학습 시간입니다.
  - Validation이 160장(1장 ≈ 0.6%p)이라 단일 Seed의 작은 차이는 판단에 쓰지 않습니다. 주요 비교는 **Seed 42 / 123 / 2026의 평균 ± 표본 표준편차**로 하고, 같은 Seed끼리 짝지어 비교합니다.
  - 처음에 중요하게 본 오류는 자세가 비슷한 클래스 간 혼동(Running↔Jumping)과 작은 도구 클래스(Shooting Arrow, Throwing Frisbee)의 Recall 저하입니다. 이 중 "작은 도구" 가설은 이후 실험에서 지지되지 않았습니다(5.5 참고).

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
├── notebooks/
│   ├── 01_eda.ipynb ~ 06_baseline_comparison.ipynb   # 공통 기준선 (공통 함수 없이 절차형 코드, 03~05는 정리 후 재학습)
│   ├── 07_basic_tuning.ipynb                          # 07번 이후 공통 함수는 각 노트북 상단 "공통 함수" 셀에 정의
│   ├── 08 ~ 10                                        # 전처리 탐색 및 Multi-Seed 검증
│   ├── 11_hyperparameter_tuning.ipynb
│   ├── 12_partial_fine_tuning.ipynb
│   ├── 13_multi_seed_validation.ipynb
│   ├── 14_quantitative_error_analysis.ipynb
│   ├── 15_qualitative_error_analysis.ipynb           # 육안 관찰 + VLM + Grad-CAM
│   ├── 16_error_based_improvement.ipynb              # 배경 흐리기/교체, CenterCrop
│   ├── 16-1_centercrop_resolution.ipynb
│   └── 17_personal_test.ipynb                        # 개인 후보 Test 참고 평가 (팀 모델 확정 후 1회)
├── results/
│   ├── baseline/                 # 03~06 결과 (전략별 history·summary·예측·클래스별 지표, 10번 EXP00 3-Seed 결과)
│   └── ...                       # 07번 이후 실험별 history/summary/예측/클래스별 지표 CSV, VLM 원문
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
3. 원본 데이터와 이미지의 이용·배포는 Stanford 40 Actions 원본 이용 조건을 따릅니다. 이 저장소에는 원본 이미지 파일을 포함하지 않습니다.

### 실행 순서

| 순서 | 파일 | 내용 |
|---|---|---|
| 1 | `01_eda.ipynb` | 데이터 구조, 품질(중복·누수), 해상도·종횡비, 정성 관찰, 전처리 방식 비교 |
| 2 | `02_preprocessing.ipynb` | 기준선 전처리 Resize+Padding(224), 정규화, Dataset/DataLoader |
| 3~5 | `03_scratch` / `04_feature_extraction` / `05_fine_tuning` | 세 학습 전략 기준선 |
| 6~7 | `06_baseline_comparison` / `07_basic_tuning` | 기준선 비교(Multi-Seed·McNemar 포함), LR·Weight Decay 기본 튜닝 |
| 8~10 | `08`~`10` | 전처리 26개 조합 탐색 → 전략별 검증 → 3 Seed 검증 |
| 11~13 | `11`~`13` | 하이퍼파라미터 단계별 탐색, Partial FT, 후보 Multi-Seed 검증 |
| 14~15 | `14`~`15` | 정량 오류 분석, 블라인드 육안 관찰·VLM·Grad-CAM |
| 16 | `16`, `16-1` | 오류 분석 기반 개선 실험, CenterCrop 해상도 비교 |
| 17 | `17_personal_test.ipynb` | 개인 후보 Test 1회 평가 (팀 모델 확정 후, 참고용) |

- 08번 이후 노트북은 설정과 코드의 해시로 결과 폴더를 나누고 `DONE` 마커를 확인합니다. 이미 끝난 실험은 다시 학습하지 않습니다.
- 01~06번은 공통 함수 없이 절차형 코드로 정리했고, 03~05번은 정리한 코드로 다시 학습했습니다(결과는 `results/baseline/`). 07번 이후는 `src` 모듈의 함수를 노트북 상단 "공통 함수" 셀로 옮기기 전에 실행한 결과이며, 다시 실행하지 않았습니다. 07번의 기준선 비교값은 재학습 전 03~05번 결과입니다(07번 상단 주의 참고).
- 학습 시간은 노트북 GPU에서 측정했습니다. 전원 연결 상태와 세션에 따라 달라질 수 있습니다.
- 17번은 Test 평가를 1회만 하도록 막혀 있습니다. 다시 실행하지 마세요.

---

## 4. 수행 내역

| 작업 구분 | 직접 수행한 작업 | 근거 자료 |
|---|---|---|
| 문제 정의·EDA | 메타데이터·파일 무결성 점검, SHA-256 파일/픽셀 해시와 pHash(거리 ≤5)로 중복·유사 이미지 및 split 간 누수 점검, 해상도·종횡비·RGB 분포 분석, 클래스별 정성 관찰과 가설 H1~H5 수립 | `01_eda.ipynb` |
| 전처리 | Direct Resize / Center Crop / Resize+Padding을 정성·정량 비교한 뒤 224 Padding을 공통 기준선으로 정함, 02번에서 전처리·Dataset·DataLoader를 구현하고 03~05번에 같은 코드를 사용 | `01`, `02` |
| 기준선 학습·검증 | Scratch, Feature Extraction(백본·BN 고정), Full FT(차등 LR) 기준선 학습과 비교. 절차형 코드로 정리한 뒤 재학습하고, 체크포인트 재평가가 저장값과 같은지 확인. ImageNet 가중치와 비교해 FE의 백본·BN 고정(변경 0개)과 FT의 백본 학습(전체 변경)을 확인. 같은 코드로 두 번 실행해 재현성 확인 | `03`~`06` |
| 튜닝 | 기본 튜닝 11회, 전처리 탐색(FT 26개 조합 + 전략별 18회 + 3 Seed 검증 24회), 단계별 하이퍼파라미터 탐색 23회, Partial FT 5회 | `07`~`12` |
| Multi-Seed 검증 | 전략별 후보 8개 × 3 Seed, 평균±표준편차, 같은 Seed끼리 비교, McNemar 검정, 클래스별·효율 비교 | `06`, `10`, `13` |
| 오류 분석 | 이미지 단위 예측 변화, Seed 반복 오류, Confidence, 해상도·Padding과 오류의 관계, 정성 분석 대상 28장 선정 | `14` |
| VLM·Grad-CAM | 블라인드 육안 관찰 기준 설계, VLM 2단계(블라인드/정보 제공) 분석, 사람–VLM 일치도와 유도 편향 검증, Grad-CAM 반응 영역 분석 | `15` |
| 개선 실험 | 배경 가설 검증(VLM 300장 배경 관찰 + 사람 검수 30장), 배경 흐리기·전체 흐리기·배경 교체·CenterCrop을 각 3 Seed로 실험, 판단 기준은 실험 전에 정함 | `16`, `16-1` |
| Test 평가 | 팀 모델 확정 후 개인 후보를 1회 평가. Seed·체크포인트 사용 방식을 평가 전에 정하고, Validation 재현을 확인한 뒤 진행 | `17` |
| 문서화 | 실험별 설정·결과·체크포인트 경로 자동 기록, 노트북마다 결과 해석과 한계 정리 | `results/`, 각 노트북 결론 셀 |

---

## 5. 문제 해결 과정

### 5.1 데이터 이해와 전처리 결정 (EDA)

- **품질:** 결측, 라벨 매핑 불일치, 손상 이미지, 완전 중복(파일·픽셀 해시)이 없었습니다. pHash 거리 5 이하인 유사 이미지 후보도 없었고, split을 가로지르는 `group_id`도 없었습니다. 그래서 제공된 분할을 그대로 썼습니다. 다만 `group_id`는 사람 ID가 아니므로 **인물 단위 분리는 보장되지 않습니다.**
- **종횡비:** 0.46~2.79로 넓게 분포했습니다(가로형 56.6%, 세로형 42.3%). 클래스별 방향 차이도 컸습니다(Rowing Boat 가로형 93.75%, Running 세로형 66.25%).
- **전처리 선택:** 정사각형 입력으로 바꾸면 평균 27.33%의 영역이 잘리거나(Center Crop) 여백이 됩니다(Padding). 신체와 도구, 둘 사이의 공간 관계를 보존하려고 **224 Resize + Padding**(여백색은 ImageNet mean)을 공통 기준선으로 정했습니다. 이것은 최적 전처리가 아니라 세 전략을 같은 조건에서 비교하기 위한 기준점이었고, 성능상 더 나은 전처리는 이후 실험으로 찾았습니다(→ 5.4에서 판단이 바뀜).
- **분석 가설(H1~H5):** 점프↔달리기 자세 혼동, 자전거·말에서 사전학습 객체 특징의 효과, 작은 도구(활·프리스비)의 정보 손실, 배경 의존, 가림·다수 인물의 영향.

### 5.2 Scratch vs Transfer Learning — 왜 Partial Fine-tuning까지 갔는가

- 기준선에서 Scratch는 Train F1이 1.0에 도달했지만 Val F1은 0.57 수준이었습니다(격차 42.51%p). 클래스당 80장으로는 일반화가 어려웠습니다.
- Feature Extraction은 학습 파라미터가 4,104개(0.037%)뿐이었는데도 Macro F1 0.8765를 기록했고, Validation Loss가 가장 낮았으며 Confidence 0.9 이상인 오분류가 없었습니다.
- Full FT의 단일 실행 결과는 실행마다 바뀌었습니다. 리팩터링 전에는 0.8913으로 FE보다 정분류가 2장 많았고, 재실행에서는 0.8659로 2장 적었습니다. 3 Seed 평균은 FE 0.8837, FT 0.8851로 거의 같았고, 두 모델의 판정이 엇갈린 이미지로 McNemar 검정을 하면 p ≈ 0.77이었습니다. FT는 4 epoch에 Train F1 1.0에 도달한 뒤 Validation F1이 더 오르지 않고 Validation Loss가 상승해, 빠르게 과적합되었습니다.
- 그래서 FE와 Full FT 사이의 **학습 범위**를 바꿔 보는 Partial FT(layer4+fc, layer3+layer4+fc)를 추가했습니다. 3 Seed 평균에서 PFT-02(layer3+layer4+fc)가 가장 높았지만, Transfer Learning 전략 간 차이는 1%p 미만이었습니다.

### 5.3 중요한 문제와 판단 ① — 단일 Seed 결과는 뒤집힌다

- **문제·관찰:** 같은 FT 기준선 설정이 리팩터링 전 05번에서는 0.8913, 10번 Seed 42에서는 0.8659가 나왔습니다. Scratch도 같은 노트북을 다시 실행했더니 0.5837에서 0.5248이 되었습니다.
- **원인 추적:** 처음에는 GPU 비결정성을 의심했습니다. 그런데 12번에서 Partial FT를 같은 설정으로 다시 학습했을 때(PFT-02와 PFT-EP01의 처음 30 epoch) Loss와 F1이 모든 epoch에서 소수점 끝자리까지 같아, 학습 전에 Train 배치를 꺼내 확인한 셀 같은 **난수 소모 순서의 차이**를 원인으로 추정했습니다. 이 추정을 직접 확인하려고 03~05번을 배치 확인 셀 없이 절차형 코드로 정리하고, 같은 코드로 두 번씩 다시 실행했습니다. 그 결과 Scratch(0.4993 / 0.5749)와 Full FT(0.8656 / 0.8659)는 1 epoch의 Validation Loss부터 달랐고, 백본으로 역전파하지 않는 FE만 모든 실행에서 같았습니다(0.8765). 데이터 순서가 같은데도 결과가 달랐으므로, **GPU 연산의 비결정성(cuDNN 결정론 미설정)**이 주된 원인이라고 판단을 바꿨습니다. 12번의 완전 재현은 layer3·layer4까지만 역전파하는 조건이었고, 어떤 연산이 비결정적이었는지는 확인하지 않았습니다.
- **판단 근거:** Validation 1장이 0.6%p이고, 같은 설정에서도 실행에 따라 Scratch는 최대 약 8%p(0.4993~0.5837), Full FT는 약 2.6%p(0.8656~0.8913) 차이가 났습니다.
- **수행한 작업:** 이후 주요 후보는 모두 3 Seed로 다시 학습했습니다. 채택 규칙은 "평균 차이가 표준편차보다 크고, 같은 Seed끼리 비교해 3개 모두 개선"으로 정했습니다.
- **판단의 변화:**
  - FE 후보 순위가 Multi-Seed 이후 **역전**되었습니다(단일 Seed 1위 FE-OPT01 → 3 Seed 1위 FE-LR02).
  - Full FT의 튜닝 효과(Seed 42에서 +1.38%p)는 Seed 123에서 오히려 하락했습니다. 대신 Seed 간 표준편차가 0.0105에서 0.0009로 줄어, 튜닝의 실제 효과는 성능 향상보다 **안정화**에 가까웠습니다.
  - 반대로 Scratch의 튜닝(AdamW + WD 0.01)은 Seed별 값이 0.52~0.64로 크게 흔들렸지만, 같은 Seed끼리 비교하면 +3.1~+4.3%p로 세 번 모두 개선되었습니다. 같은 Seed끼리 비교해야 Seed 간 변동에 가려지지 않고 효과를 볼 수 있었습니다.
  - 그래서 단일 Seed 결과는 "후보 선정용"으로만 썼습니다.

### 5.4 중요한 문제와 판단 ② — 배경 가설은 지지됐지만 개선은 다른 곳에서 나왔다

- **문제·관찰:** Transfer Learning 모델 공통으로 Running(Recall 약 0.68)과 Throwing Frisbee가 가장 약했습니다. Seed 42 기준 세 TL 전략이 모두 틀린 이미지는 8장이었고(Running 4, Frisbee 4), 그중 6장은 3전략 × 3 Seed = 9회 모두 오분류되었습니다.
- **판단 근거:**
  - 라벨을 가린 채 관찰했을 때, 사람과 VLM 모두 이 6장을 정답 클래스로 판단했습니다. 즉 이미지 자체가 모호한 것이 아니라, 모델이 정보를 활용하지 못한 것으로 보았습니다.
  - Grad-CAM을 보면 Running 지속 오류 3장은 배경(철교, 운동기구, 잔디)에 반응했고, 안정적인 정분류 사례는 인물에 반응했습니다.
  - Train 배경 분포를 보면 Running의 66.2%가 도로·트랙, Frisbee의 75.0%가 탁 트인 잔디였습니다. Validation에서 전형적이지 않은 장면의 Frisbee 정분류율은 0.333으로, 전형 장면(0.938)보다 훨씬 낮았습니다.
- **수행한 작업:** "모델이 행동보다 클래스별 전형 장면을 학습한다"는 가설을 세웠습니다. Mask R-CNN으로 사람·도구를 검출한 뒤 **배경 흐리기**와 **배경 교체**를 증강으로 실험했고, **전체 흐리기**를 대조군으로 두었습니다. 팀원 제안과 인물 크기(자세 구분) 근거로 **CenterCrop 320**도 함께 실험했습니다. 판단 기준은 실험 전에 정했습니다.
- **판단의 변화:**
  - 배경 흐리기와 배경 교체는 모두 기준(PFT-02)보다 낮았습니다. 발밑 지면이 남고 합성 경계가 생기는 등 구현상의 한계가 있었으므로, 이 결과를 "배경은 원인이 아니다"라는 근거로 쓰지는 않았습니다.
  - CenterCrop은 3개 Seed 모두에서 개선되었습니다. Running→Jumping 오분류가 10건에서 4건으로 줄었습니다. 이는 08·09번에서 이미 보였던 "인물과 도구를 입력에 크게 담는 전처리가 유리하다"는 경향과 같은 방향입니다.
  - 다만 사전 기준 2(Running과 Frisbee Recall이 **모두** 향상)는 Frisbee 1장 때문에 충족하지 못했습니다. 사전 규칙에 따른 결론은 PFT-02 유지이며, 이 사실을 그대로 기록했습니다. 기준 2는 배경 가설용으로 설계된 것이라 CenterCrop의 근거와 맞지 않았다는 점을 함께 적고, IMP-CROP01을 **개인 최종 후보로 제안**했습니다. 이 결정은 Validation 결과를 본 뒤에 내린 판단이므로 선택 편향 가능성이 있습니다.

### 5.5 가설의 변화 — "도구가 뚜렷한 클래스가 쉬울 것"

| 단계 | 관찰 | 판단 |
|---|---|---|
| Scratch 기준선 (03) | 자세 위주인 등반이 높고, 도구 클래스인 승마·활쏘기가 가장 낮음 | 가설 지지 안 됨 |
| Feature Extraction (04) | 보트·자전거·승마·활쏘기가 높고, 자세 위주인 달리기가 가장 낮음 | 사전학습 특징이 생기자 도구·배경 단서를 활용하는 것으로 보임 |
| 해상도 실험 (08) | 320으로 올리면 활쏘기 F1은 0.87 → 0.95~1.00, 프리스비는 0.82~0.84로 변화 없음 | "작은 도구가 잘 안 보인다"는 활쏘기에서만 부합 |
| 원본 해상도 분석 (14) | 원본이 작은 이미지가 특별히 더 틀리지 않음 | 원본 해상도로는 오류를 설명할 수 없음 |
| 육안·VLM·Grad-CAM (15) | 프리스비 오류 사례에서도 프리스비가 잘 보임. 오류는 투구 자세와 장면에 연관 | 도구 가시성 가설 **지지 안 됨** → 장면 의존·자세 유사성 가설로 전환 |

---

## 6. 주요 실험 및 결과

> 별도 표기가 없으면 모두 **Validation (160장, 클래스당 20장)** 결과입니다. Checkpoint는 최고 Validation Macro F1 epoch 기준입니다.

### 6.1 학습 전략 비교 — 공통 기준선 (224 Padding, 증강 없음, 30 epoch)

| 비교 항목 | Scratch | Feature Extraction | Full Fine-tuning |
|---|---|---|---|
| 초기 가중치 | 무작위 (`weights=None`) | `IMAGENET1K_V1` | `IMAGENET1K_V1` |
| 학습 범위 | 전체 | fc만 (백본·BN 통계 고정) | 전체 (BN 통계 업데이트) |
| Optimizer / LR | Adam 1e-3 | Adam 1e-3 | Adam, backbone 1e-4 / fc 1e-3 |
| 전체 / 학습 가능 파라미터 | 11,180,616 / 11,180,616 | 11,180,616 / 4,104 (0.037%) | 11,180,616 / 11,180,616 |
| Best Epoch (Seed 42) | 28 | 17 | 2 |
| Accuracy (Seed 42) | 0.5813 | 0.8812 | 0.8688 |
| Macro F1 (Seed 42, 단일 실행) | 0.5749 | 0.8765 | 0.8659 |
| **Macro F1 (3 Seed 평균 ± 표준편차, 10번)** | **0.5104 ± 0.0181** | **0.8837 ± 0.0106** | **0.8851 ± 0.0169** |
| Validation Loss (Seed 42) | 1.8333 | 0.4087 | 0.4991 |
| Train–Val F1 격차 (Seed 42) | 42.51%p | 10.49%p | 10.74%p |
| 오분류 수 / Confidence 0.9 이상 오분류 (Seed 42) | 67 / 21 | 19 / 0 | 21 / 1 |
| 총 학습 시간 (30 epoch) | 118.37초 | 96.96초 | 118.46초 |

- Seed 42 단일 실행 값은 03~05번을 절차형 코드로 다시 학습한 결과입니다. 같은 코드로 다시 실행하면 Scratch(0.4993 / 0.5749)와 Full FT(0.8656 / 0.8659)는 달라지고 FE만 같습니다(5.3 참고). 그래서 단일 실행의 우열이 아니라 3 Seed 평균으로 판단합니다.
- 공통 조건은 batch 32, CrossEntropyLoss, weight decay 0, scheduler 없음, ImageNet mean/std 정규화입니다. 세 전략은 학습률·학습 범위·BN 처리도 다르므로, **성능 차이를 사전학습 가중치만의 효과로 해석하지 않습니다.**
- FE와 FT의 차이는 3 Seed 평균 0.14%p, McNemar p ≈ 0.77로, 기준선 단계에서 백본 전체 학습의 추가 효과는 확인되지 않았습니다.
- FE는 학습 파라미터가 99.96% 줄었지만 학습 시간은 Scratch 대비 약 18%만 줄었습니다. 이미지 로딩과 백본 forward 연산은 여전히 필요하기 때문입니다. 03 → 04 → 05를 연달아 실행한 1차 측정(117.18초 / 96.96초 / 111.16초)에서도 FE가 가장 짧았습니다.
- 이미지 단위로 보면 Scratch→FE에서 50장이 개선되고 2장이 악화되었습니다(McNemar p < 0.0001). FE→Full FT에서는 5장이 개선되고 7장이 악화되어, 정분류는 2장 줄었지만 실제로 바뀐 이미지는 12장이었습니다(p ≈ 0.77). 악화된 7장 중 4장은 FT가 Jumping으로 예측한 경우였습니다.

### 6.2 주요 실험 및 개선 결과

| 시도 또는 방법 | 목적·변경 내용 | 검증 결과 | 해석 및 결정 |
|---|---|---|---|
| Scratch — 기본 튜닝 (07) | LR 5e-4·1e-4, WD 1e-4·1e-3을 하나씩 변경 | LR 5e-4·1e-4, WD 1e-3은 기준 설정의 실행 간 범위(0.495~0.584)보다 낮음. WD 1e-4(0.5412)는 범위 안 | 개선 근거가 없어 단순한 기준 설정 유지 |
| FE / Full FT — 기본 튜닝 (07) | FE: LR 5e-4·3e-3, WD 1e-4 / FT: backbone LR 5e-5·1e-5, WD 1e-4·1e-3 | FE LR 3e-3: +0.42%p (Loss·격차 증가). 변화는 모두 Seed 간 표준편차 이내 | 기준 유지 |
| 전처리 탐색 (08→09→10) | FT 26개 조합(Seed 42) → 상위 후보를 Scratch/FE로 확장 → 4개 조건 × 3 전략 × 3 Seed | 아래 표 6.3 | Scratch: **256 Padding**, FE·FT: **320 Padding + Flip + ColorJitter** |
| 하이퍼파라미터 단계 탐색 (11) | Stage1 LR → Stage2 Optimizer·WD → Stage3 Cosine (Seed 42, 23회) | Scratch 0.6010→0.6375 (AdamW+WD 0.01+Cosine), FE 개선 없음(0.9152), FT 0.9040→0.9178 (backbone LR 3e-5). 단일 Seed 변화는 같은 설정의 Seed 간 범위 안 | 전략별 후보 2개씩 Multi-Seed로 |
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

- 사전학습 모델은 입력 해상도를 키우면 3개 Seed 모두 개선되었습니다. 320 계열은 가장 낮은 Seed도 기준선의 가장 높은 Seed보다 높았습니다.
- Scratch는 반대로 320에서 하락했습니다. 증강이나 320이 들어간 조합은 30 epoch가 끝날 때 Train F1이 1.0에 도달하지 못해(예: 0.75~0.88), 과적합보다는 학습 부족에 가까웠습니다. 256 Padding의 개선은 2/3 Seed에서만 나타나 불확실합니다.
- 320_flip_color와 320 Padding의 차이는 평균 0.7%p 수준이고 Seed별로 2/3에서만 앞섰지만, 학습 시간은 약 1.7배였습니다.
- 이 단계부터 **전략별로 전처리가 달라졌습니다.** 이후 전략 간 비교는 "전략별 최적 설정끼리의 비교"이며, 6.1의 공통 기준선 비교와는 구분해야 합니다.

### 6.4 학습 전략별 대표 모델 (13번, 3 Seed)

| 전략 | 대표 모델 | 설정 요약 | Macro F1 (평균 ± 표준편차) | 학습 가능 파라미터 | Train–Val 격차 | epoch당 시간 |
|---|---|---|---|---|---|---|
| Scratch | SC-OPT02 | 256 Pad, AdamW 1e-3, WD 0.01 | 0.5796 ± 0.0578 | 11,180,616 (100%) | 41.73%p | 4.31초 |
| Feature Extraction | FE-LR02 | 320 Pad+Flip+Color, fc LR 3e-3 | 0.9155 ± 0.0006 | 4,104 (0.037%) | 4.49%p | 6.89초 |
| **Partial FT** | **PFT-02** | 320 Pad+Flip+Color, layer3+4+fc, Adam (backbone 1e-4 / fc 1e-3) | **0.9218 ± 0.0040** | 10,497,544 (93.9%) | 7.30%p | 7.21초 |
| Full FT | FT-LR01 | 320 Pad+Flip+Color, backbone LR 3e-5 / fc 1e-3 | 0.9175 ± 0.0009 | 11,180,616 (100%) | 7.68%p | 7.61초 |

- Transfer Learning 3전략 간 평균 차이는 1%p 미만입니다. **FE-LR02는 0.037%의 파라미터로 가장 안정적인(표준편차 0.0006) 결과**를 냈습니다. 학습 효율까지 고려하면 FE도 충분히 경쟁력 있는 선택지입니다.
- FT-OPT01(AdamW + WD 0.001)과 FT-LR01(Adam)은 3개 Seed 모두 160장의 예측이 완전히 같았습니다. 이 정도 WD는 학습 경로를 바꾸지 못했습니다.
- Scratch는 해상도(256)가 달라서 epoch당 시간을 TL과 직접 비교하지 않습니다. FT-OPT01은 Seed 123에서 한 epoch가 비정상적으로 지연되어(1,936.59초) 시간 비교에서 제외했습니다.
- TL 공통 취약 클래스는 **Running(Recall 0.65~0.70), Throwing Frisbee, Jumping(Precision 낮음 = 다른 클래스가 Jumping으로 흡수됨)**이었습니다.

### 6.5 오류 분석 → VLM → 개선 가설

**정량 분석 (14번)**
- 3 Seed 모두 정분류된 이미지 비율은 Scratch 39.4%, FE 90.0%, Partial FT 90.0%, Full FT 88.75%였습니다.
- 원본 해상도와 Padding 비율이 커질수록 오류율이 단조롭게 증가하는 관계는 없었습니다(Rowing Boat는 High Padding 60%여도 안정적). 이는 08~10번의 해상도 효과와 다른 질문입니다. 08~10번은 같은 이미지의 **입력 크기**를 키운 효과이고, 14번은 **원본이 작은 이미지**가 더 어려운지를 본 것입니다.
- 정분류·오분류·개선 사례를 섞어 정성 분석 대상 **28장**을 골랐습니다. 공통 오분류, Seed 반복 오류, 고확신 오분류, 전략별 개별 오류, Running Medium Padding, 개선 사례, 안정적 정분류가 포함됩니다.

**VLM 분석 (15번)**

| 항목 | 내용 |
|---|---|
| 모델 | `gpt-6-luna` (OpenAI Responses API, Structured Outputs strict, image detail high) |
| 대상 | Validation 28장 (Test 미사용) |
| 설계 | A단계: 이미지 + 클래스 정의만 제공(블라인드, 2회 반복) / B단계: 실제 클래스와 모델의 경쟁 클래스를 추가로 제공(1회) |
| 호출·비용 | 84회, 실패 0, 입력 117,421 / 출력 54,820 토큰, 약 $0.039 |
| 기록 | 프롬프트 버전 `c5da9a7cbc`, 응답 원문, 모델명, 호출 시각 (`results/qualitative_error_analysis/vlm/`) |
| 데이터 이용 조건 | API 입력은 별도 동의 없이 모델 학습에 쓰이지 않음, 오남용 모니터링 로그는 최대 30일 보관 (2026-12-04 확인, VLM 호출 이후에 확인함) |

- **VLM 출력 검증:** 반복 호출(A1 vs A2)에서 12개 항목 중 9개가 28장 중 26장 이상 일치했습니다. 그러나 정답 정보를 주면(B단계) `ground_contact` 6건이 unclear로, `static_ambiguity` 4건이 ambiguous로 바뀌었습니다. 이 **유도 편향** 때문에 B단계 결과는 "가설"로만 사용했습니다.
- 육안 관찰과 VLM이 불일치한 57건을 재검토했습니다. VLM이 타당한 경우 33건, 육안이 타당한 경우 14건, 둘 다 가능한 경우 10건이었습니다. B단계의 `pose_similarity`는 28장 모두에 제시되어 구분력이 없었습니다.
- **결론:** 오류와 정분류를 가른 것은 관찰 항목(인물 크기, 도구 가시성, 인원수)이 아니라 **Grad-CAM 반응 영역(인물 vs 배경)**이었습니다. 이를 근거로 배경 가설을 세웠습니다.
- 사람과 VLM의 판단도 엇갈린 Q11(광각 저각 Running)과 Q19(계단 위 뒷모습 Running)는 **정지 이미지의 한계**로 기록했습니다.

**배경 가설 검증 (16번 1단계)** — Running·Frisbee·Jumping 300장(Train 240 + Val 60)의 배경을 VLM으로 블라인드 관찰했습니다(프롬프트 버전 `dec93b399e`, 호출 300회, 약 $0.035, 사람 검수 30장, 파생 변수 일치율 0.933).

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
- CenterCrop은 인물 확대, 가장자리 제거, Padding 제거가 **동시에** 일어납니다. 그래서 개선의 원인을 하나로 단정하지 않습니다. 08번(FT, 224, Seed 42)에서도 CenterCrop(0.8965)은 224 Padding 기준선(0.8659)보다 높았지만, Padding 256·320(0.9052, 0.9062)보다는 낮았습니다. CenterCrop의 효과는 입력 해상도와 함께 봐야 합니다.

### 6.7 최종 결과 및 해석

- **개인 최종 후보:** IMP-CROP01. 설정은 ResNet18 `IMAGENET1K_V1`, layer3+layer4+fc 학습(고정 레이어 BN eval), Adam(backbone 1e-4 / fc 1e-3), WD 0, 30 epoch, batch 32입니다. 입력은 짧은 변 320 Resize + CenterCrop 320이고, Train 증강은 HorizontalFlip(p=0.5)과 ColorJitter(0.2, 0.2, 0.2, 0.02)입니다.
  - Validation Macro F1은 **0.9366 ± 0.0065** (Seed 42/123/2026)입니다.
  - 3 Seed 기준선(Full FT 0.8851)과 비교하면 큰 차이지만, 전처리·학습 범위·하이퍼파라미터가 함께 바뀐 누적 결과입니다.
- **사전 규칙과의 관계:** 사전 규칙에 따른 결론은 PFT-02 유지였습니다. IMP-CROP01 제안은 Validation 결과를 본 뒤의 사후 판단이며, 4개 조건을 같은 Validation으로 비교해 하나를 고른 것이므로 **낙관 편향**이 있을 수 있습니다.
- **팀 최종 모델:** 팀 논의를 거쳐 팀원(태상)의 모델로 확정했습니다. Test는 확정 이후에만 평가했습니다. 아래 설정과 수치는 태상 브랜치 README에서 가져온 것입니다.
  - **구조:** 검출 모델(고정) → 사진 변환 → ResNet18의 직렬 구조입니다. COCO로 사전학습한 Faster R-CNN v2가 프리스비를, Keypoint R-CNN이 사람을 찾습니다. 프리스비 점수가 0.5 이상이면 원반 주변을 원본에서 잘라 확대한 창(inset)을 사진 구석에 붙입니다. 검출 모델은 사진을 바꾸는 데만 쓰고 분류에는 쓰지 않습니다.
  - **분류 모델:** ResNet18 `IMAGENET1K_V1`, 입력 448(비율 유지 Resize + 검은 Padding), layer4+fc만 학습(나머지 고정, BN eval), SGD(모멘텀 0.9, LR 0.01), 30 epoch, batch 32, 증강 없음, 마지막 epoch 가중치 사용.
  - **성능:** Validation Macro F1 0.962(seed 42) / 0.964(seed 42·43·44 평균), Train 5겹 교차검증 0.945, **Test Macro F1 0.938**(95% 구간 0.923~0.952, 1회 평가).
  - **내 실험과의 관계:** 입력 해상도를 키우면 Transfer Learning 성능이 오른다는 경향(내 08~10번)과 백본 일부만 학습하는 Partial FT가 가장 높았다는 점(내 13번, 다만 차이는 1%p 미만)은 팀 모델의 선택(448 입력, layer4+fc 학습)과 같은 방향입니다. 반면 내 오류 분석에서는 "작은 도구 가시성" 가설이 지지되지 않았지만(5.5), 팀 모델은 프리스비를 확대해 보여 주는 방식으로 큰 개선을 얻었습니다. 같은 질문을 다른 방식으로 검증한 결과가 달랐던 점은 팀 통합 때 함께 정리할 부분입니다. 두 결과 모두 점프↔달리기가 마지막까지 남은 오류라는 점은 같았습니다.
- **개인 후보 Test 참고 평가 (17번):** 팀 최종 모델을 확정한 뒤, IMP-CROP01을 Test 1,231장에 1회 평가했습니다. 3개 Seed 체크포인트를 모두 평가해 평균을 보고하고, 최고 Seed 선택이나 앙상블은 하지 않기로 평가 전에 정했습니다. 이 결과는 어떤 결정에도 사용하지 않았습니다.

| 지표 (Test, 3 Seed 평균 ± 표준편차) | 값 |
|---|---|
| Accuracy | 0.9331 ± 0.0023 |
| Macro F1 | 0.9284 ± 0.0025 (Validation 0.9366 ± 0.0065) |

| 클래스 (Test, 3 Seed 평균) | Climbing | Jumping | Riding Bike | Riding Horse | Rowing Boat | Running | Shooting Arrow | Throwing Frisbee |
|---|---|---|---|---|---|---|---|---|
| Recall | 0.991 | 0.821 | 0.978 | 0.997 | 0.984 | 0.868 | 0.953 | 0.863 |
| F1 | 0.980 | 0.876 | 0.978 | 0.992 | 0.973 | 0.845 | 0.966 | 0.819 |
| Test 장수 | 195 | 195 | 193 | 196 | 85 | 151 | 114 | 102 |

- Test Macro F1은 Validation보다 0.0082 낮았고, 3개 Seed 모두 하락했습니다. 최고 Validation 체크포인트 선택과 Validation 기반 사후 선택이 겹친 결과로 보입니다.
- Test에서 F1이 가장 낮은 세 클래스(Throwing Frisbee, Running, Jumping)는 14~16번에서 Validation으로 찾은 취약 클래스와 같았습니다. 반면 클래스별 Recall 수치는 Validation과 차이가 컸습니다(Jumping −0.113, Running +0.068). "어떤 클래스가 어려운가"는 1,231장에서도 유지되었지만, 클래스당 20장인 Validation의 개별 수치는 흔들릴 수 있음을 보여줍니다.
- Test의 최다 혼동은 Jumping → Running(3 Seed 합계 48건)으로, Validation의 주요 혼동(Running → Jumping)과 방향이 반대였습니다. CenterCrop이 판단 경계를 Running 쪽으로 옮겼을 가능성이 있지만, PFT-02의 Test 결과가 없으므로 가설로만 기록합니다.

### 6.8 주요 결과 시각화

#### 공통 기준선 학습 곡선

![Baseline Learning Curves](figures/baseline_learning_curves.png)

Scratch는 Train F1이 1.0에 도달한 뒤에도 Validation이 크게 흔들렸습니다. 사전학습 모델은 초반 몇 epoch 안에 Validation 성능이 올라왔습니다. Full FT는 후반부에 Validation Loss가 다시 상승했습니다.

#### 공통 기준선 Confusion Matrix

![Baseline Confusion Matrices](figures/baseline_confusion_matrix_comparison.png)

Scratch의 주요 혼동은 활쏘기→프리스비(6건), 점프→승마(5건), 점프↔달리기(7건), 승마→자전거(4건)였습니다. Transfer Learning에서는 Running과 Throwing Frisbee에 오류가 집중되었고, Full FT는 다른 클래스를 Jumping으로 예측하는 오류가 늘었습니다.

#### 후보별 Multi-Seed 성능

![Candidate Mean F1](results/multi_seed_validation/figures/candidate_mean_f1.png)

TL 후보들은 0.91~0.92 구간에 몰려 있고, Scratch는 평균이 낮고 변동이 컸습니다.

#### 지속 오류의 Grad-CAM

![Grad-CAM Common Errors](figures/qualitative_gradcam_common_errors.png)

Running 지속 오류는 배경 구조물에 반응했습니다. 이 관찰에서 배경 가설이 나왔습니다(가설일 뿐 원인으로 확정하지 않음).

#### 개선 실험 Macro F1

![Improvement Macro F1](results/error_based_improvement/figures/improvement_macro_f1.png)

배경 흐리기·교체는 기준과 비슷하거나 낮았습니다. CenterCrop만 3개 Seed 모두에서 기준보다 높았습니다.

#### 개인 후보 Test 평가 (참고용)

![Test Confusion Matrix](results/personal_test/figures/IMP-CROP01_test_confusion_matrix.png)

3개 Seed의 예측을 합산한 행 정규화 Confusion Matrix입니다. 오류의 대부분이 Jumping · Running · Throwing Frisbee 사이에 몰려 있습니다(전체 오류 247건 중 세 클래스 간 혼동 169건).

---

## 7. 한계 및 배운 점

### 한계
- **Validation 재사용:** 전처리, 하이퍼파라미터, 학습 범위, 개선 방법을 모두 같은 Validation 160장으로 반복 선택했습니다. 또한 모든 조건에서 최고 Validation F1 checkpoint를 골랐으므로, Validation 점수는 낙관적일 수 있습니다. Test에서 0.0082 낮게 나온 것도 이와 맞는 결과입니다.
- **Seed 3개:** 같은 Validation 이미지를 3번 평가한 것이라 독립 표본이 늘어난 것이 아닙니다. "평균 차이 > 표준편차" 규칙은 보수적인 채택 기준일 뿐 통계적 유의성 검정이 아닙니다.
- **재현성:** Seed를 고정해도 Scratch와 Full FT는 같은 코드로 다시 실행하면 결과가 달랐습니다(Scratch 0.4993 / 0.5749, Full FT 0.8656 / 0.8659). cuDNN 결정론 설정을 켜지 않아 GPU 연산이 비결정적이었던 것으로 판단하며, 그래서 단일 실행의 작은 차이로 판단하지 않았습니다. 07번 이후 실험은 다시 실행하지 않았으므로 같은 비결정성의 영향을 받습니다.
- **여러 요인 동시 변경:** 전략 간 비교에서는 학습률·학습 범위·BN 처리가 함께 달랐습니다. Stage2 Optimizer 실험은 Optimizer와 WD를 함께 바꿨고, CenterCrop은 확대·크롭·Padding 제거를 함께 바꿨습니다. 그래서 각 요인의 단독 효과를 분리하지 못했습니다.
- **학습 시간:** 같은 GPU였지만 세션이 달랐고, 절전 등으로 한 epoch가 약 3시간 걸린 기록(08번 EXP10·EXP18·EXP24)과 1,936초 지연(13번 FT-OPT01 Seed 123)은 시간 비교에서 제외했습니다. 시간 차이를 설정 차이만의 효과로 해석하지 않습니다.
- **VLM:** `gpt-6-luna`는 날짜가 고정된 스냅샷이 없어 재현이 보장되지 않습니다. 정보를 주면 판단을 보류하는 쪽으로 유도 편향이 있었고, 정분류 이미지에도 오류 요인을 제시했습니다. 육안 관찰은 관찰자 1인이 했고, 14번에서 이미지를 이미 본 뒤라 완전한 블라인드가 아니었습니다.
- **데이터:** `group_id`는 사람 ID가 아니라서 인물 단위 누수를 완전히 배제할 수 없습니다. 비전형 장면 표본이 매우 적었습니다(Val Frisbee 4장 등).
- **정지 이미지의 한계:** Running↔Jumping, 프리스비 투구 자세↔다른 자세처럼 시간 맥락이 필요한 구분은 한 장의 이미지로 어렵습니다(Q11, Q19). Test에서도 오류의 68%가 Jumping · Running · Throwing Frisbee 사이의 혼동이었습니다.
- **데이터 이용 조건 확인 순서:** Stanford 40 Actions 원본 페이지에는 별도 라이선스나 이용 약관이 적혀 있지 않고, 연구에 사용할 때 논문 인용을 요청합니다. OpenAI API는 입력을 별도 동의 없이 학습에 쓰지 않습니다. 다만 이 확인(2026-12-04)은 VLM 호출(2026-12-03) 이후에 했습니다. 외부 전송 전에 확인해야 하는 절차상의 순서를 지키지 못했습니다.

### 배운 점
- **단일 Seed 1위는 후보일 뿐이다.** 단일 Seed 순위가 Multi-Seed 후 역전되고, Seed 42에서 보인 튜닝 효과가 다른 Seed에서 사라지는 것을 직접 확인했습니다. 이후에는 채택 기준을 실험 **전에** 정하고, 같은 Seed끼리 비교했습니다.
- **원인 추정은 다시 돌려서 확인해야 한다.** 같은 설정의 결과가 달랐을 때, 12번의 재현 사례를 근거로 "학습 전에 배치를 꺼내 본 셀 때문"이라고 추정했습니다. 그런데 그 셀을 없애고 같은 코드로 두 번 다시 돌려 보니 여전히 달랐고, 판단은 GPU 비결정성 쪽으로 바뀌었습니다. 재현성은 추론이 아니라 실제 재실행으로 확인해야 하며, 결정론 설정은 처음부터 켜 두었어야 했습니다.
- **가설은 여러 번 기각될 수 있고, 그 과정이 결과다.** "작은 도구는 잘 안 보인다"는 가설은 해상도 실험(08), 원본 해상도 분석(14), 육안·VLM·Grad-CAM(15)에서 차례로 지지되지 않았고, 그 결과 장면 의존과 자세 유사성 가설로 바뀌었습니다.
- **판단 기준도 가설에 맞게 설계해야 한다.** 배경 가설용 기준(Running·Frisbee 동시 향상)을 다른 근거로 한 CenterCrop에도 적용해서, 결과를 본 뒤 기준과 판단이 어긋나는 상황이 생겼습니다. 조건마다 근거에 맞는 기준을 따로 정했어야 했습니다.
- **VLM은 관찰 도구로 쓰기 전에 검증해야 한다.** 반복 안정성, 사람과의 일치도, 정보 제공 시의 변화를 확인한 뒤에야 블라인드 관찰 결과만 데이터로 쓸 수 있었습니다.
- **효율 지표는 성능과 따로 봐야 한다.** FE는 파라미터를 99.96% 줄였지만 학습 시간은 그만큼 줄지 않았고, 성능 차이는 1%p 안쪽이었습니다. "가장 높은 F1"과 "가장 합리적인 선택"은 다를 수 있습니다.

### 다음 접근
- 처음부터 cuDNN 결정론 설정을 켜고, 학습 노트북은 Restart & Run All로만 실행해 재현성을 보장합니다.
- Train+Val 교차검증이나 별도 hold-out으로 Validation 선택 편향의 크기를 미리 추정합니다.
- CenterCrop의 효과를 분해하는 통제 실험을 합니다(예: Padding을 유지하고 인물 영역만 확대 / CenterCrop에 Padding을 다시 추가).
- 원본 사람 바운딩 박스를 쓸 수 있다면, 전체 이미지와 인물 중심 Crop을 비교해 배경과 자세 정보의 기여를 분리합니다.

---

**데이터 출처:** Stanford 40 Actions — B. Yao, X. Jiang, A. Khosla, A. L. Lin, L. Guibas, L. Fei-Fei. *Human Action Recognition by Learning Bases of Action Attributes and Parts.* ICCV 2011. ([원본 페이지](https://vision.stanford.edu/Datasets/40actions.html)) 원본 페이지에는 별도 라이선스가 명시되어 있지 않으며, 데이터와 이미지의 이용·배포는 원본 제공자의 조건을 따릅니다.
