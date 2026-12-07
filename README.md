# 정지 이미지 기반 스포츠 행동 분류 — 학습 전략 비교와 객체·자세 Feature Fusion

ResNet18의 학습 전략 4종, 전처리 6종, 입력 해상도 3종을 3개 Seed로 모두 조합해 216회 학습했습니다. Transfer Learning의 Validation Macro F1은 0.92대로, Training from Scratch(최고 0.517)보다 크게 높았습니다. 오류 분석에서 달리기·프리스비·점프가 약한 클래스로 확인되어, 사전학습된 YOLO로 추출한 객체·자세 특징을 이미지 특징과 결합(Feature Fusion)했습니다. Feature Extraction 기반 모델에 클래스별로 결합 모델을 다르게 적용한 Selective_Fusion_3에서 Validation Macro F1이 0.924에서 0.956으로 높아졌습니다.

> Stanford 40 Actions 중 스포츠 관련 8개 행동을 활용하여 이미지 분류 모델의 학습·평가와 객체탐지·자세추정 기반 특징 결합 실험을 진행했습니다.

*이 README는 정현진이 작성한 Notebook 13개(`01_eda_hyeonjin.ipynb` ~ `06_08_final_comparison_hyeonjin.ipynb`)의 내용을 정리했습니다. 같은 Notebook이 팀 저장소 `main` 브랜치의 `experiments/`(보기용)와 이 `현진` 브랜치의 `notebooks/`(실행용)에 있으며, 파일 이름 대응은 [3. 설치 및 실행 방법](#3-설치-및-실행-방법)의 표에 정리했습니다. 표의 수치는 각 Notebook의 실제 출력값이며, 그래프는 `figures/`에 저장했습니다.*

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [프로젝트 구조](#2-프로젝트-구조)
3. [설치 및 실행 방법](#3-설치-및-실행-방법)
4. [수행 내역](#4-수행-내역)
5. [문제 해결 과정](#5-문제-해결-과정)
   - [5-1. 데이터 살펴보기](#5-1-데이터-살펴보기-01_eda)
   - [5-2. 전처리 설계](#5-2-전처리-설계-02_preprocessing)
   - [5-3. 학습 전략 × 전처리 × 해상도 전체 비교](#5-3-학습-전략--전처리--해상도-전체-비교-03-04)
   - [5-4. 오류 분석](#5-4-오류-분석-05_error_analysis)
   - [5-5. 객체·자세 특징 추출](#5-5-객체자세-특징-추출-06_01-06_02)
   - [5-6. Feature Fusion과 Ablation](#5-6-feature-fusion과-ablation-06_03-06_04)
   - [5-7. 개선 분석과 선택적 Fusion](#5-7-개선-분석과-선택적-fusion-06_05-06_06)
   - [5-8. Feature Extraction 기준 적용과 Selective_Fusion_3](#5-8-feature-extraction-기준-적용과-selective_fusion_3-06_07-06_08)
   - [5-9. 데이터 누수·과적합 검증](#5-9-데이터-누수과적합-검증-06_08)
6. [주요 실험 및 결과](#6-주요-실험-및-결과)
7. [한계 및 배운 점](#7-한계-및-배운-점)

## 1. 프로젝트 개요

- **해결하려던 문제:** 사람이 등장하는 정지 이미지 한 장으로 8개 행동(등반, 점프, 자전거 타기, 승마, 보트 노 젓기, 달리기, 활쏘기, 프리스비 던지기)을 분류하는 문제입니다. 같은 ResNet18에서 Training from Scratch와 Transfer Learning 3종(Feature Extraction, Partial Fine-tuning, Full Fine-tuning)을 비교하고, 이미지 크기 조절 방식과 해상도가 성능에 미치는 영향을 함께 확인했습니다.
- **목표와 평가 기준:** 클래스별 이미지 수가 같은 Validation에서 **Macro F1**을 우선 평가 지표로 정했습니다. 클래스별 F1, Confusion Matrix, Train / Validation Loss, 학습 시간을 함께 기록했습니다. 모델 선택과 개선 실험은 Validation으로 진행하고, Test는 최종 모델을 정한 뒤 평가합니다.

| 항목 | 내용 |
|---|---|
| 기간 | 2026.11.26 ~ 2026.12.07 |
| 사용 데이터 | Stanford 40 Actions 중 8개 행동 ([데이터셋 출처](http://vision.stanford.edu/Datasets/40actions.html)) — Yao et al., *Human Action Recognition by Learning Bases of Action Attributes and Parts*, ICCV 2011 |
| 주요 기술 | Python 3.14, PyTorch 2.10, torchvision 0.25, Ultralytics 8.4 (YOLO-World v2, YOLO11-pose), scikit-learn 1.9, pandas, Matplotlib, seaborn, uv, Jupyter Notebook |
| 실행 환경 | NVIDIA GeForce RTX 3060 Laptop GPU, CUDA 12.8 |

## 2. 프로젝트 구조

```text
human-action-classification/  (현진 브랜치)
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── notebooks/                             # 01_EDA.ipynb ~ 06_08_Final_Comparison.ipynb (13개)
├── action_dataset/
│   ├── metadata.csv                       # 이미지 경로, split, 정답(target_id)
│   ├── class_mapping.csv
│   └── images/
│       ├── train/                         # 640장
│       ├── val/                           # 160장
│       └── test/                          # 1,231장
├── figures/                               # README 그래프
├── results/
│   ├── full_factorial_v4/                 # 216회 학습의 설정·history·Validation 예측
│   ├── error_analysis/                    # Baseline 오분류 분석
│   ├── feature_fusion_v1/                 # 객체·자세 추출 결과, Partial Fine-tuning 기반 Feature Fusion
│   ├── feature_fusion_v2/                 # Feature Extraction 기반 Feature Fusion
│   └── feature_fusion_comparison_v2/      # 전체 비교, Selective_Fusion_3, 누수·과적합 검증(final_audit/)
└── src/                                   # 현재 비어 있음
```

아래 파일은 용량 때문에 GitHub에 올리지 않았습니다(`.gitignore`의 `*.pt`).

| 파일 | 용도 |
|---|---|
| `yolov8s-worldv2.pt` | 객체탐지 (YOLO-World v2) |
| `yolo11n-pose.pt` | 자세추정 (YOLO11-pose) |
| `weights/clip/ViT-B-32.pt` | YOLO-World 클래스 지정용 텍스트 인코더 |
| `results/full_factorial_v4/*/*.pt` | 216회 학습의 체크포인트 (약 27GB) |

## 3. 설치 및 실행 방법

### 환경 설치

Python 버전은 `.python-version`(3.14), 패키지와 버전은 `pyproject.toml` 및 `uv.lock`을 기준으로 합니다. PyTorch는 CUDA 12.8용 인덱스에서 설치하도록 설정되어 있습니다.

[uv 공식 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)에 따라 uv를 설치한 뒤 실행합니다.

```bash
git clone -b 현진 https://github.com/takkoyakki143/human-action-classification.git
cd human-action-classification
uv sync
```

### 데이터 준비 및 실행

1. `action_dataset/` 폴더에 `metadata.csv`, `class_mapping.csv`, `images/train`, `images/val`, `images/test`가 들어 있습니다. 클래스별 하위 폴더가 없으므로 `metadata.csv`의 `image_path`와 `target_id`로 Dataset을 구성합니다. 클래스명·원본 파일명·경로는 모델 입력으로 사용하지 않습니다.
2. 프로젝트 폴더에 `yolov8s-worldv2.pt`, `yolo11n-pose.pt`를 두고, `weights/clip/`에 `ViT-B-32.pt`를 둡니다. 인터넷이 연결되어 있으면 처음 실행할 때 자동으로 내려받습니다.
3. Notebook은 `notebooks/` 폴더에 있지만, 코드 안의 경로(`action_dataset/`, `results/` 등)는 **프로젝트 최상위 폴더 기준**으로 작성했습니다. VS Code 설정(`Ctrl + ,`)에서 **Jupyter: Notebook File Root**를 `${workspaceFolder}`로 바꾼 뒤 실행합니다. 이미 열려 있는 Notebook은 **Restart**로 커널을 다시 시작해야 적용됩니다.
4. VS Code에서 Notebook을 열고 **Select Kernel**에서 프로젝트 **`.venv`의 Python 환경**을 선택합니다.
5. 아래 순서대로 Notebook을 실행합니다. 팀 저장소 `main` 브랜치의 `experiments/`에는 같은 Notebook이 오른쪽 이름으로 올라가 있습니다(보기용).

| 순서 | 현진 브랜치 (`notebooks/`) | 팀 `main` (`experiments/`) | 내용 |
|---|---|---|---|
| 1 | `01_EDA.ipynb` | `01_eda_hyeonjin.ipynb` | 데이터 구성, 결측·중복, 클래스 분포, 분할 간 그룹 중복, 해상도·종횡비 확인 |
| 2 | `02_Preprocessing.ipynb` | `02_preprocessing_hyeonjin.ipynb` | 전처리 6종 × 해상도 3종(18개 조합) 정의와 시각 비교, 입력 Tensor 검사 |
| 3 | `03_Full_Experiment.ipynb` | `03_full_experiment_hyeonjin.ipynb` | 학습 전략 4종 × 전처리 6종 × 해상도 3종 × Seed 3종 = 216회 학습 |
| 4 | `04_Full_Factorial_Analysis.ipynb` | `04_full_factorial_analysis_hyeonjin.ipynb` | Seed 평균 결과로 이후 실험의 기준 모델(Baseline) 설정 |
| 5 | `05_Error_Analysis.ipynb` | `05_error_analysis_hyeonjin.ipynb` | Baseline의 클래스별 성능, Confusion Matrix, 반복 오분류 이미지 분석 |
| 6 | `06_01_Object_Pose_Extraction.ipynb` | `06_01_object_pose_extraction_hyeonjin.ipynb` | YOLO-World로 도구 5종 탐지, YOLO11-pose로 관절 17개 추출 |
| 7 | `06_02_Feature_Engineering.ipynb` | `06_02_feature_engineering_hyeonjin.ipynb` | 관절 각도·손목 위치·객체 크기 등 파생변수 30개 생성 |
| 8 | `06_03_Feature_Fusion_Experiment.ipynb` | `06_03_feature_fusion_experiment_hyeonjin.ipynb` | 이미지 특징 + 자세·객체 특징 결합(EXP01~05)과 Ablation(ABL01~05) 학습 |
| 9 | `06_04_Ablation_Study.ipynb` | `06_04_ablation_study_hyeonjin.ipynb` | 특징 그룹별 효과와 제거 시 성능 변화 분석 |
| 10 | `06_05_Improvement_Analysis.ipynb` | `06_05_improvement_analysis_hyeonjin.ipynb` | 개선 전후 오분류 변화, 추론 비용, 선정 기준 적용 |
| 11 | `06_06_Selective_Fusion.ipynb` | `06_06_selective_fusion_hyeonjin.ipynb` | Partial Fine-tuning 기준 선택적 Fusion(Protect_Arrow, Selective_Fusion) |
| 12 | `06_07_Feature_Extraction_Fusion.ipynb` | `06_07_feature_extraction_fusion_hyeonjin.ipynb` | 같은 Fusion 실험을 Feature Extraction 기준 모델에 적용 |
| 13 | `06_08_Final_Comparison.ipynb` | `06_08_final_comparison_hyeonjin.ipynb` | 26개 조건 통합 비교, Selective_Fusion_3, 데이터 누수·과적합 검증 |

`06_03`, `06_07`, `06_08`은 `results/full_factorial_v4/`의 체크포인트(`.pt`)를 불러오므로, 다시 실행하려면 `03`을 먼저 실행해 체크포인트를 만들어야 합니다.

`03_Full_Experiment.ipynb`는 Smoke Test(전략별 2 Epoch)를 먼저 확인한 뒤, `RUN_FULL = True`로 바꾼 셀만 따로 실행합니다. 이미 완료한 조합은 건너뛰며, 결과 폴더에는 약 29GB 이상의 여유 공간이 필요합니다. 각 실험의 설정, 실행 GPU, 라이브러리 버전, `metadata.csv`의 SHA256은 `results/full_factorial_v4/<실험명>/config.json`에 기록했습니다.

## 4. 수행 내역

| 작업 구분 | 수행한 작업 | 근거 자료 |
|---|---|---|
| 데이터 분석 | 2,031장의 결측·중복과 클래스 분포를 확인했습니다. 분할 간 같은 그룹이 섞이지 않았는지 검사하고, Train·Validation 800장의 해상도와 종횡비를 분석했습니다. | `01_eda_hyeonjin.ipynb` |
| 전처리 설계 | Resize, Padding, CenterCrop, ZoomCrop, Crop+Resize, Crop+Padding 6종을 224·256·320 해상도로 구현하고, 18개 조합의 입력 Tensor를 검사했습니다. | `02_preprocessing_hyeonjin.ipynb`, `03_full_experiment_hyeonjin.ipynb` STEP 5~7 |
| 모델 학습 및 비교 | ResNet18 학습 전략 4종의 전체 조합 216회를 30 Epoch씩 학습하고, 15 / 30 / 30+Early Stopping 시점의 결과 648개를 기록했습니다. | `03_full_experiment_hyeonjin.ipynb`, `04_full_factorial_analysis_hyeonjin.ipynb` |
| 오류 분석 | Baseline의 3개 Seed 예측 480건에서 클래스별 성능과 혼동 쌍, 3개 Seed 모두에서 틀린 이미지를 확인했습니다. | `05_error_analysis_hyeonjin.ipynb` |
| 특징 추출 및 결합 | 사전학습된 YOLO-World와 YOLO11-pose로 도구·관절 정보를 추출해 파생변수 30개를 만들었습니다. ResNet18의 512차원 이미지 특징과 결합한 Logistic Regression 10종을 학습했습니다. | `06_01`~`06_04` |
| 개선 실험 및 선정 | 기존 모델과 결합 모델의 예측을 클래스별로 다르게 적용하는 선택적 Fusion을 비교하고, 두 기준 모델(Partial Fine-tuning, Feature Extraction)에 같은 조건으로 적용했습니다. | `06_05`~`06_08` |
| 검증 | 분할 간 ID·경로·그룹·파일 해시 중복, 결측치 처리·표준화 통계의 Train 전용 학습 여부, Train–Validation 성능 차이를 검사했습니다. | `06_08_final_comparison_hyeonjin.ipynb` — 데이터 누수 검증 |

## 5. 문제 해결 과정

### 5-1. 데이터 살펴보기 (`01_eda`)

#### 데이터 구성

`metadata.csv`는 2,031행 × 12열이며, 모든 열에 결측값이 없고 `image_id`·`image_path` 중복도 0건입니다. 정답은 `target_id`(0~7)입니다.

| target_id | class_name | 한글명 | Train | Val | Test |
|---|---|---|---|---|---|
| 0 | climbing | 등반 | 80 | 20 | 195 |
| 1 | jumping | 점프 | 80 | 20 | 195 |
| 2 | riding_a_bike | 자전거 타기 | 80 | 20 | 193 |
| 3 | riding_a_horse | 승마 | 80 | 20 | 196 |
| 4 | rowing_a_boat | 보트 노 젓기 | 80 | 20 | 85 |
| 5 | running | 달리기 | 80 | 20 | 151 |
| 6 | shooting_an_arrow | 활쏘기 | 80 | 20 | 114 |
| 7 | throwing_frisby | 프리스비 던지기 | 80 | 20 | 102 |
| | **합계** | | **640** | **160** | **1,231** |

![Class Distribution](figures/01_class_distribution.png)

Train과 Validation은 클래스별 80장, 20장으로 균형이 맞습니다. Test는 클래스별 85~196장으로 차이가 있지만, 모델 선택에는 사용하지 않습니다. 분할 간 같은 `group_id`가 섞인 경우는 0개였습니다. 다만 사람 ID가 없어 같은 인물이 다른 분할에 있을 가능성까지 배제하지는 못합니다.

#### 해상도와 종횡비 (Train + Validation 800장)

| 항목 | width | height | aspect_ratio (가로/세로) |
|---|---|---|---|
| 평균 | 439.3 | 416.7 | 1.12 |
| 최소 | 200 | 200 | 0.46 |
| 중앙값 | 400 | 400 | 1.25 |
| 최대 | 925 | 928 | 2.79 |

![Aspect Ratio](figures/01_aspect_ratio.png)

- 세로형(종횡비 < 1) 336장, 정사각형 10장, 가로형(> 1) 454장으로, 그래프에서 0.7 부근과 1.33~1.5 부근 두 곳에 몰려 있습니다.
- 클래스별 종횡비 중앙값은 등반 0.75, 달리기 0.76, 점프 0.84처럼 사람이 서 있는 행동은 세로형이고, 보트 1.50, 승마·활쏘기 1.33은 가로형입니다.
- 짧은 변이 224보다 작은 이미지가 67장, 320보다 작은 이미지가 502장입니다.

이렇게 종횡비가 다양해서, 정사각형 입력으로 바꿀 때 **이미지를 늘릴지(Resize), 여백을 채울지(Padding), 가장자리를 자를지(Crop)**를 실험 변수로 정했습니다.

#### 클래스별 원본 이미지 (Train, 클래스별 3장)

<img src="figures/01_class_samples.jpg" width="600">

자전거·승마·보트·활쏘기는 도구가 크게 보이지만, 달리기·점프·프리스비는 비슷한 야외 배경에서 사람 자세로 구분해야 하는 경우가 많았습니다. 프리스비는 원반이 작게 찍힌 사진도 있었습니다.

### 5-2. 전처리 설계 (`02_preprocessing`)

이미지 크기 조절 방식 6종 × 해상도 3종 = 18개 조합을 만들었습니다. 모든 Resize는 bilinear이고, Train과 Validation에 같은 전처리를 적용했습니다. 증강은 사용하지 않았습니다.

| 전처리 | 방법 | 224 | 256 | 320 | 특징 |
|---|---|---|---|---|---|
| `resize` | 가로·세로를 강제로 정사각형으로 | Resize(224,224) | Resize(256,256) | Resize(320,320) | 전체 이미지 유지, 종횡비 왜곡 |
| `padding` | 비율 유지 Resize 후 ImageNet 평균색 (124,116,104) 여백 | Pad 224 | Pad 256 | Pad 320 | 전체 이미지와 종횡비 유지 |
| `center_crop` | 짧은 변을 목표 크기로 맞추고 중앙 Crop | 224 → 224 | 256 → 256 | 320 → 320 | 종횡비 유지, 가장자리 일부 제거 |
| `zoom_crop` | 짧은 변을 목표의 256/224배로 키우고 중앙 Crop | 256 → 224 | 293 → 256 | 366 → 320 | 중앙을 상대적으로 확대 |
| `crop_resize` | 가로·세로 87.5%만 남기고 강제 Resize | 87.5% → 224 | 87.5% → 256 | 87.5% → 320 | 가장자리 제거, 종횡비 왜곡 |
| `crop_padding` | 87.5% Crop 후 비율 유지 Resize + 여백 | 87.5% → Pad 224 | 87.5% → Pad 256 | 87.5% → Pad 320 | 가장자리 제거, 종횡비 유지 |

```python
def get_transform(method, size, normalize=True):
    if method == "resize":
        ops = [resize_op((size, size))]
    elif method == "padding":
        ops = [transforms.Lambda(partial(resize_padding, size=size, fill=PADDING_FILL))]
    elif method == "center_crop":
        ops = [resize_op(size), transforms.CenterCrop(size)]
    elif method == "zoom_crop":
        ops = [resize_op(round(size * ZOOM_RATIO)), transforms.CenterCrop(size)]
    elif method == "crop_resize":
        ops = [transforms.Lambda(partial(center_crop_ratio, ratio=CROP_RATIO)),
               resize_op((size, size))]
    elif method == "crop_padding":
        ops = [transforms.Lambda(partial(center_crop_ratio, ratio=CROP_RATIO)),
               transforms.Lambda(partial(resize_padding, size=size, fill=PADDING_FILL))]

    if normalize:
        ops += [transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    return transforms.Compose(ops)
```

아래는 같은 달리기 이미지(원본 451×300)에 18개 조합을 적용한 결과입니다. 행은 전처리 방식, 열은 원본·224·256·320입니다.

<img src="figures/02_preprocessing_running.jpg" width="700">

`padding`은 가로형 이미지의 위아래에 회색 여백이 생기고, `zoom_crop`은 사람이 가장 크게 보이는 대신 좌우 배경이 잘립니다. 18개 조합 모두 `(3, size, size)` 크기의 `float32` Tensor로 변환되고 NaN·Inf가 없는 것을 확인했습니다(클래스별 1장 × 18조합 = 144개 검사 통과).

### 5-3. 학습 전략 × 전처리 × 해상도 전체 비교 (`03`, `04`)

#### 실험 설계

| 항목 | 설정 |
|---|---|
| 모델 | torchvision ResNet18, 마지막 FC를 512 → 8로 교체 |
| 학습 전략 | Scratch(무작위 초기화) / Feature Extraction(`fc`만 학습) / Partial Fine-tuning(`layer4` + `fc`) / Full Fine-tuning(전체) |
| 사전학습 가중치 | ImageNet `IMAGENET1K_V1` (Scratch 제외) |
| 학습률 | Scratch·Feature Extraction 1e-3, Partial·Full Fine-tuning 1e-4 |
| 공통 설정 | Adam, Batch Size 32, CrossEntropyLoss, weight decay 0, 증강·Dropout·Scheduler 없음 |
| Epoch 조건 | 30 Epoch까지 학습하며 15 / 30 / 30+Early Stopping(patience 5, min_delta 0.001) 시점을 기록 |
| 체크포인트 | 각 조건 범위 안에서 Validation Loss가 가장 낮은 Epoch |
| Seed | 42, 123, 2026 |
| 전체 규모 | 4 × 6 × 3 × 3 = 216회 독립 학습, 6,480 Epoch, 비교 결과 648개 |

Feature Extraction과 Partial Fine-tuning은 고정한 층의 BatchNorm 통계도 바뀌지 않도록 학습 모드를 따로 설정했습니다.

```python
def build_model(strategy, seed):
    weights = (None if strategy == "scratch"
               else models.ResNet18_Weights.IMAGENET1K_V1)
    model = models.resnet18(weights=weights)

    # 전략 간 새 분류기 초기값도 동일 seed 기준으로 맞춤
    torch.manual_seed(seed)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    if strategy in ["feature_extraction", "partial_finetuning"]:
        model.requires_grad_(False)
        model.fc.requires_grad_(True)
        if strategy == "partial_finetuning":
            model.layer4.requires_grad_(True)

    return model.to(DEVICE), LEARNING_RATES[strategy]


def set_train_mode(model, strategy):
    if strategy == "feature_extraction":
        model.eval()
        model.fc.train()
    elif strategy == "partial_finetuning":
        model.eval()
        model.layer4.train()
        model.fc.train()
    else:
        model.train()
```

#### Smoke Test (Padding 320, Seed 42, 2 Epoch)

본 실험 전에 가장 큰 해상도로 전략별 2 Epoch를 돌려 학습 과정과 시간을 확인했습니다.

| 전략 | 전체 파라미터 | 학습 가능 파라미터 | 2 Epoch 후 Val Loss | 2 Epoch 후 Val F1 | Epoch당 시간 |
|---|---|---|---|---|---|
| Scratch | 11,180,616 | 11,180,616 | 2.322 | 0.223 | 9.6초 |
| Feature Extraction | 11,180,616 | 4,104 | 1.018 | 0.836 | 4.6초 |
| Partial Fine-tuning | 11,180,616 | 8,397,832 | 0.414 | 0.883 | 5.5초 |
| Full Fine-tuning | 11,180,616 | 11,180,616 | 0.431 | 0.882 | 6.3초 |

사전학습 가중치를 쓴 3종은 2 Epoch 만에 F1 0.84~0.88에 도달했지만, Scratch는 0.22였습니다. 이 시간으로 전체 학습을 약 11.7시간으로 추정했고, 실제 216회의 30 Epoch 누적 학습 시간은 약 9.3시간이었습니다.

#### 학습 전략 비교

![Strategy Comparison](figures/03_strategy_comparison.png)

| 전략 | 30 Epoch, 18개 설정 평균 F1 | 최고 F1 | 최고 조건 |
|---|---|---|---|
| Scratch | 0.428 | 0.517 | Resize 256 |
| Feature Extraction | 0.898 | **0.924** | ZoomCrop 320 |
| Partial Fine-tuning | **0.905** | 0.923 | Resize 320 |
| Full Fine-tuning | 0.900 | 0.922 | ZoomCrop 320 |

Train 640장으로 처음부터 학습한 Scratch는 F1 0.5를 넘기 어려웠고, Transfer Learning 3종은 최고 조건 기준 0.922~0.924로 차이가 0.002 이내였습니다. 평균으로는 Partial Fine-tuning이 가장 높았습니다. 전략마다 학습률이 달라, 결과 차이를 학습 범위 하나의 효과로 단정하지 않았습니다.

#### 전처리 × 해상도 (Transfer Learning 3종 평균, 30 Epoch)

![Preprocess x Resolution](figures/03_preprocess_resolution_heatmap.png)

- **해상도:** 224 → 256 → 320으로 갈수록 평균 F1이 0.892 → 0.901 → 0.909로 꾸준히 높아졌습니다.
- **전처리:** ZoomCrop(0.909)과 CenterCrop(0.906)이 높고, Padding(0.887)이 가장 낮았습니다. 여백이 늘어나는 만큼 사람과 도구가 작아진 영향일 수 있습니다.
- **가장 높은 칸:** ZoomCrop 320(0.921), 가장 낮은 칸: Padding 224(0.880)입니다.

#### 상위 조건 (Seed 3개 평균, 216개 집계 조건 중)

| 순위 | 전략 | 전처리 | 해상도 | Epoch 조건 | Macro F1 | 표준편차 | Val Loss | 학습 시간 |
|---|---|---|---|---|---|---|---|---|
| 1 | Feature Extraction | ZoomCrop | 320 | 30 | 0.9241 | 0.0041 | 0.318 | 3.2분 |
| 3 | Partial Fine-tuning | Resize | 320 | 30 | 0.9232 | 0.0127 | 0.275 | 2.6분 |
| 4 | Full Fine-tuning | ZoomCrop | 320 | 30 | 0.9218 | 0.0041 | 0.353 | 3.2분 |
| 5 | **Partial Fine-tuning** | **CenterCrop** | **320** | **15** | **0.9212** | **0.0035** | **0.272** | **1.3분** |
| 6 | Full Fine-tuning | ZoomCrop | 320 | 30+ES | 0.9198 | 0.0076 | 0.356 | 1.5분 |
| 9 | Partial Fine-tuning | Crop+Padding | 256 | 15 | 0.9192 | 0.0077 | 0.309 | 1.0분 |

*2위는 1위와 같은 학습 기록의 30+Early Stopping 조건(같은 체크포인트)이라 표에서 생략했습니다.*

상위 10개 조건이 모두 0.919~0.924 안에 있어, Validation 160장 기준으로 1~2장 차이입니다. `04_full_factorial_analysis_hyeonjin.ipynb`에서는 이후 오류 분석과 개선 실험의 기준 모델(Baseline)을 **Partial Fine-tuning, CenterCrop 320, 15 Epoch**로 정했습니다(F1 0.921 ± 0.003, 학습 1.3분).

### 5-4. 오류 분석 (`05_error_analysis`)

Baseline 3개 Seed의 Validation 예측 480건(160장 × 3)을 분석했습니다.

#### 클래스별 성능 (3개 Seed 평균)

| 클래스 | Precision | Recall | F1 | F1 표준편차 |
|---|---|---|---|---|
| running (달리기) | 0.916 | **0.717** | **0.804** | 0.006 |
| throwing_frisby (프리스비) | 0.844 | 0.800 | **0.821** | 0.021 |
| jumping (점프) | 0.814 | 0.933 | **0.868** | 0.020 |
| riding_a_bike (자전거) | 0.921 | 0.950 | 0.935 | 0.026 |
| climbing (등반) | 0.952 | 1.000 | 0.976 | 0.000 |
| shooting_an_arrow (활쏘기) | 0.984 | 0.983 | 0.983 | 0.015 |
| rowing_a_boat (보트) | 0.968 | 1.000 | 0.984 | 0.014 |
| riding_a_horse (승마) | 1.000 | 1.000 | 1.000 | 0.000 |

![Baseline Class Performance](figures/05_baseline_class_performance.png)

달리기는 Precision(0.916)에 비해 Recall(0.717)이 낮아, 달리기 사진을 다른 행동으로 놓치는 경우가 많았습니다. 점프는 반대로 Recall(0.933)보다 Precision(0.814)이 낮아, 다른 행동이 점프로 잘못 들어왔습니다.

#### Confusion Matrix (Seed별)

![Baseline Confusion Matrix](figures/05_baseline_confusion_matrix.png)

| 실제 → 예측 | 3개 Seed 합계 |
|---|---|
| 프리스비 → 점프 | 8 |
| 달리기 → 프리스비 | 6 |
| 달리기 → 점프 | 5 |
| 달리기 → 자전거 | 4 |
| 프리스비 → 달리기 | 3 |
| 점프 → 프리스비 | 3 |
| 자전거 → 등반 | 3 |
| 달리기 → 보트 | 2 |
| 기타 3쌍 | 각 1 |
| **전체 오분류** | **37** |

오분류 37건 중 33건(89%)이 실제 정답이 달리기·점프·프리스비인 이미지에서 나왔습니다. 오분류된 이미지는 16장이며, 그중 **9장은 3개 Seed 모두에서**, 3장은 2개 Seed에서, 4장은 1개 Seed에서 틀렸습니다. Seed가 바뀌어도 같은 이미지가 반복해서 틀린다는 것은, 학습의 우연보다 이미지 자체가 어렵다는 뜻으로 해석했습니다.

#### 대표 오분류 사례 (Seed 42)

![Error Examples](figures/05_error_examples.jpg)

- 왼쪽: 원반을 던지는 프리스비 사진을 달리기로 예측했습니다. 원반은 크게 보이지만 몸이 앞으로 기울고 한 발이 앞에 나와 있습니다.
- 가운데: 뒷모습이 작게 찍힌 달리기를 점프로 예측했습니다.
- 오른쪽: 트랙 옆 잔디밭의 달리기를, 프리스비 사진에 많은 잔디 배경 때문에 프리스비로 예측한 것으로 보입니다.

이 관찰로 **"이미지 전체의 분위기보다, 사람의 팔·다리 자세와 작은 도구(원반)의 존재를 명시적인 숫자로 알려주면 약한 3클래스의 혼동이 줄어들 것"**이라는 가설을 세웠습니다.

### 5-5. 객체·자세 특징 추출 (`06_01`, `06_02`)

ResNet18을 다시 학습하지 않고, 사전학습된 모델 두 개로 원본 이미지에서 정보를 추출했습니다. 두 모델 모두 정답 라벨은 사용하지 않습니다.

| 항목 | 설정 |
|---|---|
| 객체탐지 | `yolov8s-worldv2.pt` (YOLO-World v2) — 텍스트로 클래스를 지정하는 모델 |
| 탐지 대상 | frisbee, archery bow, bicycle, horse, boat |
| 자세추정 | `yolo11n-pose.pt` — COCO 17개 관절 |
| 탐지 신뢰도 기준 | 0.25 (관절 신뢰도 0.5 미만은 결측 처리) |
| 입력 크기 | 640 |
| 사람 선택 | 사람이 여러 명이면 박스가 가장 큰 사람 |
| 처리 시간 (Val 평균) | 객체탐지 0.011초, 자세추정 0.012초 / 장 |

![YOLO Examples](figures/06_yolo_examples.jpg)

위에서부터 달리기, 프리스비, 활쏘기 예시입니다(원본 / 객체탐지 / 자세추정). 프리스비 사진에서는 원반을 0.76으로 탐지했고, 달리기 사진에서는 뒤쪽 자전거를 탐지하고 여러 사람 중 가장 큰 사람의 관절을 잡았습니다. 활쏘기 사진에서는 활을 찾지 못하고 bicycle을 0.31로 잘못 탐지했습니다.

#### 파생변수 30개

| 그룹 | 개수 | 변수 |
|---|---|---|
| 다리 (Leg) | 5 | `left_knee_angle`, `right_knee_angle`, `knee_angle_diff`, `ankle_distance`, `ankle_height_diff` |
| 팔 (Arm) | 5 | `left_elbow_angle`, `right_elbow_angle`, `elbow_angle_diff`, `wrist_above_eye`, `wrist_height` |
| 기타 자세 | 3 | `torso_tilt`, `pose_detected`, `person_count` |
| 객체 (Object) | 15 | 5종 × `_detected`, `_confidence`, `_area_ratio` |
| 관계 (Relation) | 2 | `hand_frisbee_distance`, `hand_bow_distance` |

관절 각도는 세 관절(예: 엉덩이–무릎–발목)로 만든 두 벡터의 사이각으로 계산했고, 거리는 사람 박스의 대각선 길이로 나눠 이미지 크기와 무관하게 만들었습니다.

```python
angle_points = {
    "left_knee_angle": [11, 13, 15],
    "right_knee_angle": [12, 14, 16],
    "left_elbow_angle": [5, 7, 9],
    "right_elbow_angle": [6, 8, 10]
}

for name, (a, b, c) in angle_points.items():
    v1 = xy[a] - xy[b]
    v2 = xy[c] - xy[b]
    denominator = np.linalg.norm(v1) * np.linalg.norm(v2)
    if np.isfinite(denominator) and denominator > 0:
        cosine = np.dot(v1, v2) / denominator
        features[name] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
```

#### 추출 결과 점검 (Train 640장, `features_train.csv` 집계)

![Object Detection Rate](figures/06_object_detection_rate.png)

- 자전거(98.8%), 말(98.8%), 보트(93.8%), 프리스비(82.5%)는 해당 클래스에서 잘 탐지되었고, 다른 클래스에서는 거의 탐지되지 않았습니다.
- **활(archery bow)은 Train 640장과 Validation 160장 모두에서 한 번도 탐지되지 않았습니다.** 그래서 `bow_detected`·`bow_confidence`·`bow_area_ratio`는 항상 0이고, `hand_bow_distance`는 항상 결측입니다. 활 관련 특징은 실제로는 정보가 없는 상태로 실험에 들어갔습니다.
- 자세는 모든 이미지에서 사람이 1명 이상 검출되었습니다. 2명 이상이 찍힌 비율은 프리스비 42.5%, 활쏘기 35.0%, 달리기 31.2%로 높았습니다.
- 관절 신뢰도 기준 때문에 무릎 각도는 약 29%, `wrist_above_eye`는 17.5%가 결측입니다. 결측값은 이후 Train의 중앙값으로 채우고, 결측 여부 표시 변수를 함께 추가했습니다.

*이 점검 표는 README 작성 시 `results/feature_fusion_v1/features_train.csv`를 클래스별로 집계해 추가했습니다.*

### 5-6. Feature Fusion과 Ablation (`06_03`, `06_04`)

Baseline ResNet18에서 FC를 떼어낸 512차원 이미지 특징에 파생변수를 붙이고, 모든 조합에 같은 Logistic Regression을 학습했습니다.

| 실험 | Image (512) | Pose (13) | Object (15) | Relation (2) | 변수 수 |
|---|---|---|---|---|---|
| EXP01_Image | O | | | | 512 |
| EXP02_Image_Pose | O | O | | | 525 |
| EXP03_Image_Object | O | | O | | 527 |
| EXP04_Image_Pose_Object | O | O | O | | 540 |
| EXP05_All | O | O | O | O | 542 |

| Ablation | EXP05_All에서 제거한 특징 | 검증 목적 |
|---|---|---|
| ABL01_No_Leg | 다리 5개 | 달리기·점프 구분 효과 |
| ABL02_No_Arm | 팔 5개 | 팔 위치·자세 효과 |
| ABL03_No_Frisbee | 프리스비 탐지 3개 + 손–원반 거리 | 원반 정보의 효과 |
| ABL04_No_Bow | 활 탐지 3개 + 손–활 거리 + 팔꿈치 3개 | 활쏘기 구분 효과 |
| ABL05_No_Wrist_Above_Eye | `wrist_above_eye` 1개 | 팀에서 제안한 이진 속성의 효과 |

```python
classifier = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(C=1.0, max_iter=3000, random_state=seed))
])

# Train에서만 결측치 처리 기준, 정규화 기준 및 모델을 학습
classifier.fit(X_train, y_train)

# Validation은 학습하지 않고 예측만 수행
pred = classifier.predict(X_val)
```

#### 결과 (Partial Fine-tuning 기준, Seed 3개 평균)

| 실험 | Macro F1 | 표준편차 | 약한 3클래스 F1 | 나머지 5클래스 F1 | 점프 | 달리기 | 프리스비 |
|---|---|---|---|---|---|---|---|
| Original_ResNet18 | 0.9212 | 0.0035 | 0.8307 | 0.9755 | 0.8675 | 0.8036 | 0.8209 |
| EXP01_Image | 0.9147 | 0.0042 | 0.8215 | 0.9706 | 0.8591 | 0.7918 | 0.8137 |
| EXP02_Image_Pose | 0.9170 | 0.0004 | 0.8277 | 0.9706 | 0.8658 | 0.8036 | 0.8137 |
| EXP03_Image_Object | 0.9213 | 0.0070 | 0.8310 | 0.9755 | 0.8658 | 0.8036 | 0.8235 |
| EXP04_Image_Pose_Object | 0.9212 | 0.0068 | 0.8333 | 0.9740 | 0.8728 | 0.8036 | 0.8235 |
| **EXP05_All** | **0.9253** | 0.0033 | **0.8442** | 0.9740 | **0.8885** | 0.8036 | **0.8405** |
| ABL01_No_Leg | 0.9253 | 0.0094 | 0.8362 | 0.9789 | 0.8742 | 0.8036 | 0.8307 |
| ABL04_No_Bow | 0.9253 | 0.0033 | 0.8442 | 0.9740 | 0.8885 | 0.8036 | 0.8405 |

- 이미지 특징만 Logistic Regression으로 다시 학습한 EXP01(0.915)은 기존 FC(0.921)보다 낮았고, 자세·객체·관계를 모두 더한 EXP05_All에서 0.925로 가장 높았습니다.
- 점프(+2.1%p)와 프리스비(+2.0%p)는 올랐지만, 달리기(0.804)는 어떤 조합에서도 변하지 않았습니다.

#### 특징 그룹별 효과 (EXP01 대비, Seed 3개 평균 %p)

| 효과 | 계산 | 평균 | 표준편차 |
|---|---|---|---|
| Pose 효과 | EXP02 − EXP01 | +0.23 | 0.45 |
| Object 효과 | EXP03 − EXP01 | +0.66 | 0.62 |
| Pose + Object | EXP04 − EXP01 | +0.65 | 0.61 |
| Pose × Object 상호작용 | EXP04 − EXP02 − EXP03 + EXP01 | −0.24 | 0.44 |
| Relation 추가 효과 | EXP05 − EXP04 | +0.41 | 0.35 |

#### Ablation — 특징을 뺐을 때 F1 하락 (%p, 양수일수록 중요)

![Ablation Heatmap](figures/06_ablation_heatmap.png)

- **프리스비 특징을 빼면(ABL03) 가장 크게 떨어졌습니다:** 전체 −0.62%p, 점프 −2.27%p, 프리스비 −2.68%p.
- 다리 특징을 빼도(ABL01) 전체 F1은 같았고, 나머지 5클래스 F1은 오히려 0.49%p 올랐습니다.
- 활 특징을 뺀 ABL04는 EXP05_All과 모든 수치가 같았습니다. 위에서 확인했듯 활이 한 번도 탐지되지 않아 제거해도 바뀌는 정보가 없었습니다. 또한 제거 조건 `"bow" not in c`가 `elbow`가 들어간 팔꿈치 특징 3개까지 함께 제거했는데, 이 팔꿈치 특징도 Partial 기준 결과를 바꾸지 않았습니다.

### 5-7. 개선 분석과 선택적 Fusion (`06_05`, `06_06`)

#### 기존 오분류가 실제로 고쳐졌나 (EXP05_All vs Original, Partial Fine-tuning 기준)

| Seed | 고친 이미지 | 새로 틀린 이미지 | 순수 개선 | Accuracy |
|---|---|---|---|---|
| 42 | 0 | 0 | 0 | 92.50% → 92.50% |
| 123 | 2 | 1 | +1 | 92.50% → 93.13% |
| 2026 | 1 | 0 | +1 | 91.88% → 92.50% |
| **합계** | **3** | **1** | **+2** | **92.29% → 92.71%** |

기존 오분류 37건 중 3건을 고쳤고, 기존에 맞히던 1건이 새로 틀렸습니다.

#### 선정 기준과 결과

다음 세 조건을 모두 만족하는 모델 중 Macro F1 → 표준편차 → 추론 시간 순으로 정했습니다.

```python
eligible = comparison[
    (comparison["f1_gain_pp"] > 0)          # 전체 Macro F1 개선
    & (comparison["weak_gain_pp"] > 0)      # 약한 3클래스 F1 개선
    & (comparison["other_gain_pp"] >= -1.0) # 나머지 5클래스 하락은 1%p 이내
]
```

6개 실험(ABL01, EXP05, ABL04, ABL05, EXP03, EXP04)이 조건을 만족했고, 정렬 결과 **ABL01_No_Leg**(0.9253, 약한 클래스 +0.55%p, 나머지 +0.33%p)가 1순위였습니다. 이미지당 예상 추론 시간은 이미지 특징만 쓸 때 0.0066초, 객체·자세를 모두 쓸 때 0.0301초입니다.

#### 클래스별로 다른 모델을 적용하는 선택적 Fusion

EXP05_All은 활쏘기 F1이 기존보다 1.67%p 낮아졌습니다. 그래서 기존 ResNet18이 예측한 클래스를 보고, 결합 모델을 쓸지 정했습니다.

```python
# 활쏘기 예측 유지
comparison["Protect_Arrow"] = np.where(
    comparison["Original_ResNet18"] == 6,
    comparison["Original_ResNet18"],
    comparison["EXP05_All"]
)

# 등반·점프·프리스비 예측만 개선 모델 적용
comparison["Selective_Fusion"] = np.where(
    comparison["Original_ResNet18"].isin([0, 1, 7]),
    comparison["EXP05_All"],
    comparison["Original_ResNet18"]
)
```

| 모델 (Partial Fine-tuning 기준) | Macro F1 | Accuracy | 고친 이미지 / 새로 틀린 이미지 (Seed 평균) |
|---|---|---|---|
| Original_ResNet18 | 0.9212 | 0.9229 | — |
| EXP05_All | 0.9253 | 0.9271 | 1.00 / 0.33 |
| ABL01_No_Leg | 0.9253 | 0.9271 | 0.67 / 0.00 |
| **Protect_Arrow** | **0.9273** | **0.9292** | 1.00 / 0.00 |
| **Selective_Fusion** | **0.9273** | **0.9292** | 1.00 / 0.00 |

두 선택적 Fusion은 새로 틀린 이미지 없이 기존 오분류만 고쳤습니다.

### 5-8. Feature Extraction 기준 적용과 Selective_Fusion_3 (`06_07`, `06_08`)

216회 실험의 1위였던 **Feature Extraction, ZoomCrop 320, 30 Epoch** 모델에도 같은 특징 결합과 선택적 Fusion을 적용했습니다. 한쪽 기준 모델에서만 비교하면 공정한 비교가 아니기 때문입니다. 전처리는 짧은 변을 366으로 Resize한 뒤 중앙 320×320을 자르는 방식입니다.

#### Feature Extraction 기준 결과 (Validation)

| 모델 | Macro F1 | Accuracy | 약한 3클래스 F1 |
|---|---|---|---|
| Original_ResNet18 | 0.9242 | 0.9271 | 0.8327 |
| EXP01_Image | 0.9047 | 0.9063 | 0.8207 |
| EXP02_Image_Pose | 0.9100 | 0.9125 | 0.8244 |
| EXP03_Image_Object | 0.9241 | 0.9250 | 0.8553 |
| EXP04_Image_Pose_Object | 0.9426 | 0.9438 | 0.8709 |
| EXP05_All | 0.9430 | 0.9438 | 0.8806 |
| **ABL01_No_Leg** | **0.9495** | **0.9500** | **0.9055** |
| Protect_Arrow | 0.9491 | 0.9500 | 0.8883 |
| Selective_Fusion | 0.9426 | 0.9438 | 0.8764 |

같은 특징을 더해도 Partial Fine-tuning 기준(+0.4%p)보다 Feature Extraction 기준(EXP05 +1.9%p, ABL01 +2.5%p)에서 개선 폭이 컸습니다. `fc`만 학습한 이미지 특징에는 행동 정보가 덜 들어 있어, 자세·도구 정보를 더한 효과가 크게 나타난 것으로 해석했습니다.

#### Selective_Fusion_3 — 클래스별로 가장 좋았던 모델 연결

클래스별 Validation F1을 비교해, 기존 모델의 예측 클래스마다 가장 좋았던 모델을 연결했습니다.

| 기존 모델의 예측 | 적용 모델 |
|---|---|
| 점프, 승마, 보트, 달리기, 프리스비 | ABL01_No_Leg |
| 등반, 자전거 타기 | EXP05_All |
| 활쏘기 | 기존 ResNet18 유지 |

```python
ABL01_CLASSES = [1, 3, 4, 5, 7]
EXP05_CLASSES = [0, 2]
ARROW_ID = 6

original_pred = fe_selective2["Original_ResNet18"]

fe_selective2["Selective_Fusion_3"] = np.select(
    [
        original_pred.isin(ABL01_CLASSES),
        original_pred.isin(EXP05_CLASSES),
        original_pred == ARROW_ID
    ],
    [
        fe_selective2["ABL01_No_Leg"],
        fe_selective2["EXP05_All"],
        fe_selective2["Original_ResNet18"]
    ],
    default=original_pred
).astype(int)
```

![FE Macro F1](figures/06_fe_macro_f1.png)

| 모델 | Macro F1 | Accuracy | 약한 3클래스 F1 | 기존 대비 |
|---|---|---|---|---|
| **Selective_Fusion_3** | **0.9556** | **0.9563 (153/160)** | 0.9055 | **+3.14%p** |
| Selective_Fusion_2_ABL01 | 0.9509 | 0.9521 | 0.8985 | +2.67%p |
| ABL01_No_Leg | 0.9495 | 0.9500 | 0.9055 | +2.53%p |
| Protect_Arrow | 0.9491 | 0.9500 | 0.8883 | +2.50%p |
| Selective_Fusion_2 | 0.9443 | 0.9458 | 0.8809 | +2.01%p |
| EXP05_All | 0.9430 | 0.9438 | 0.8806 | +1.89%p |
| Selective_Fusion | 0.9426 | 0.9438 | 0.8764 | +1.85%p |
| Original_ResNet18 | 0.9242 | 0.9271 | 0.8327 | — |

*Selective_Fusion_2는 승마·달리기·프리스비 예측에만 EXP05_All을, Selective_Fusion_2_ABL01은 같은 세 클래스에 ABL01_No_Leg를 적용한 비교 조건입니다.*

#### 클래스별 개선량 (기존 Feature Extraction 모델 대비, %p)

![FE Class Improvement](figures/06_fe_class_improvement.png)

| 클래스 | Original | Selective_Fusion_3 | 변화 |
|---|---|---|---|
| 등반 | 0.992 | 1.000 | +0.8%p |
| 점프 | 0.936 | 0.950 | +1.4%p |
| 자전거 타기 | 0.976 | 0.976 | 0.0%p |
| 승마 | 0.975 | 1.000 | +2.5%p |
| 보트 노 젓기 | 1.000 | 1.000 | 0.0%p |
| 달리기 | 0.752 | 0.872 | **+12.0%p** |
| 활쏘기 | 0.952 | 0.952 | 0.0%p |
| 프리스비 던지기 | 0.810 | 0.895 | **+8.5%p** |

ABL01과 EXP05_All은 각각 자전거(−2.3%p)와 활쏘기(−2.6%p)를 떨어뜨렸지만, Selective_Fusion_3은 그 클래스에 다른 모델을 연결해 **낮아진 클래스 없이** 달리기와 프리스비를 크게 올렸습니다.

#### 두 기준 모델 전체 비교 (26개 조건)

<img src="figures/06_all_models_macro_f1.png" width="700">

Feature Extraction 기준 결합 모델들이 Partial Fine-tuning 기준 모델들보다 전반적으로 높았습니다. Feature Extraction 기준 Logistic Regression의 오차 막대가 0인 이유는 [한계](#7-한계-및-배운-점)에 정리했습니다.

### 5-9. 데이터 누수·과적합 검증 (`06_08`)

#### 분할 간 중복 검사

| 검사 항목 | train–val | train–test | val–test |
|---|---|---|---|
| image_id | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| image_path | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| group_id | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| 파일 내용 SHA256 | 0 (PASS) | — | — |

#### 전처리 통계 검사

두 기준 모델 × 10개 결합 모델 × 3개 Seed = 60개 Pipeline 모두에서 다음을 확인했습니다.

- 결측치 대체값(`imputer.statistics_`)이 Train 640장의 중앙값과 같음 → 60개 모두 True
- 표준화 평균(`scaler.mean_`)이 Train 640장의 평균과 같음 → 60개 모두 True
- 표준화에 사용한 표본 수가 640 → 60개 모두 True
- 모델 입력에 `target_id`, `class_name`, `image_id`, `image_path`, `split`, `group_id`가 없음
- 저장된 모델로 다시 계산한 Validation 예측이 기존 결과와 모두 일치

#### Train–Validation 차이 (Feature Extraction 기준 주요 모델)

| 모델 | Train F1 | Val F1 | 차이 | Train Loss | Val Loss |
|---|---|---|---|---|---|
| Selective_Fusion_3 | 1.000 | 0.956 | 4.4%p | 0.013 | 0.285 |
| ABL01_No_Leg | 1.000 | 0.949 | 5.1%p | 0.004 | 0.310 |
| Protect_Arrow | 1.000 | 0.949 | 5.1%p | 0.013 | 0.275 |
| EXP05_All | 1.000 | 0.943 | 5.7%p | 0.004 | 0.294 |
| Original_ResNet18 | 0.982 | 0.924 | 5.8%p | 0.131 | 0.318 |

![Train vs Val F1](figures/06_fe_train_vs_val_f1.png)

결합 모델은 모두 Train F1이 1.000으로, 특징 537~542개를 Train 640장에 거의 완벽히 맞췄습니다. Train–Validation 차이는 기존 모델과 비슷한 4~6%p 수준이었습니다.

#### 기존 ResNet18의 학습 곡선 (Seed 3개 평균)

![Loss Curves](figures/06_loss_curves.png)

- **Partial Fine-tuning(왼쪽):** Train Loss는 5 Epoch에 약 0.04까지 떨어진 뒤 거의 0이 되고, Validation Loss는 약 0.27에서 더 내려가지 않았습니다. 선택한 15 Epoch 이후로는 큰 변화가 없습니다.
- **Feature Extraction(오른쪽):** Train과 Validation Loss가 30 Epoch까지 함께 천천히 내려갔고(Train 0.13, Validation 0.32), 최저 Validation Loss 체크포인트는 평균 28 Epoch였습니다.

## 6. 주요 실험 및 결과

모든 수치는 Validation 160장에서 3개 Seed 평균입니다.

| 단계 | 시도 또는 방법 | 검증 결과 | 해석 및 결정 |
|---|---|---|---|
| 03 | Full Factorial 216회 | 최고 0.924 (Feature Extraction, ZoomCrop 320) / Scratch 최고 0.517 | Transfer Learning 3종은 차이 0.002 이내. 해상도 320, ZoomCrop·CenterCrop이 유리 |
| 04 | Baseline 설정 | Partial Fine-tuning, CenterCrop 320, 15 Epoch — 0.921 ± 0.003 / 1.3분 | 1위와 0.003 차이, 학습 시간은 절반 이하 |
| 05 | 오류 분석 | 달리기 0.804, 프리스비 0.821, 점프 0.868 / 오분류 37건 중 33건이 이 3클래스 | 자세·도구 정보 부족을 가설로 세움 |
| 06_01~02 | 객체·자세 특징 추출 | 자전거·말·보트·원반 탐지율 82~99%, 활 0% | 파생변수 30개 생성 |
| 06_03~04 | Feature Fusion (Partial 기준) | 0.921 → EXP05_All 0.925 | 프리스비 특징의 기여가 가장 큼 |
| 06_05~06 | 선택적 Fusion (Partial 기준) | Protect_Arrow·Selective_Fusion 0.927 | 새로 틀린 이미지 없이 개선 |
| 06_07 | Feature Fusion (FE 기준) | 0.924 → EXP05_All 0.943, ABL01_No_Leg 0.949 | Partial 기준보다 개선 폭이 큼 |
| 06_08 | **Selective_Fusion_3 (FE 기준)** | **0.956 / Accuracy 0.956 (153/160)** | 26개 조건 중 Validation 최고. 최종 후보로 선정 |

### 최종 결과 및 해석

- **최종 후보:** Feature Extraction(ZoomCrop 320, 30 Epoch) 기반 Selective_Fusion_3을 Validation Macro F1 기준으로 선정했습니다.
- **결과의 의미:** 이미지 특징만으로 구분하기 어려웠던 달리기(+12.0%p)와 프리스비(+8.5%p)가 사전학습 YOLO의 자세·도구 정보를 더했을 때 가장 크게 개선되었습니다. 같은 특징이라도 `fc`만 학습한 Feature Extraction 기준에서 효과가 더 컸습니다.
- **근거 자료:** `06_08_final_comparison_hyeonjin.ipynb`의 Selective_Fusion_3 비교와 데이터 누수 검증, `results/feature_fusion_comparison_v2/`의 결과표를 참고합니다.

## 7. 한계 및 배운 점

- **한계:**
  - **선택 편향:** Validation이 160장(클래스당 20장)인데 216개 학습 조건, 26개 결합 조건, 클래스별 연결 규칙을 모두 같은 Validation으로 비교했습니다. 특히 Selective_Fusion_3의 연결 규칙은 클래스별 Validation F1을 보고 정했고, ABL01_No_Leg와의 Validation 예측 차이는 1장이었습니다.
  - **Seed 표준편차의 의미:** Feature Extraction은 backbone을 고정하므로 3개 Seed의 512차원 이미지 특징이 같고, Logistic Regression도 같은 입력에서 같은 결과를 냅니다. 따라서 Feature Extraction 기준 결합 모델의 표준편차 0은 안정성의 근거가 아닙니다.
  - **활 특징:** archery bow가 Train·Validation에서 한 번도 탐지되지 않아, 활 관련 특징 4개는 정보가 없었습니다. 또 ABL04_No_Bow는 문자열 조건 때문에 팔꿈치 특징 3개도 함께 제거되어, 그 결과는 활이 아니라 팔꿈치 특징을 뺀 효과입니다.
  - **결합 모델 과적합:** Train Macro F1이 1.000이고, Logistic Regression의 규제 강도는 C=1.0으로 고정해 조정하지 않았습니다.
  - **사람 선택:** 자세 특징은 가장 큰 사람 한 명만 기준으로 계산해, 여러 사람이 찍힌 이미지(프리스비 42.5%)에서는 행동하는 사람을 놓칠 수 있습니다.
  - **Epoch 조건:** 15 / 30 / Early Stopping 결과는 같은 학습 과정에서 시점만 다르게 기록한 것이라 독립적인 반복 실험이 아닙니다.
- **배운 점:**
  - 전체 성능보다 클래스별 오류를 먼저 보면서 "무엇이 부족한가"를 가설로 세우니, 자세·도구 특징이라는 구체적인 개선 방향을 찾을 수 있었습니다.
  - 같은 특징이라도 어떤 기준 모델에 더하느냐에 따라 효과가 달랐습니다(Partial +0.4%p, Feature Extraction +1.9%p).
  - 특징을 만든 뒤에는 실제로 값이 채워졌는지(탐지율, 결측 비율)를 먼저 확인해야 Ablation 결과를 올바르게 해석할 수 있었습니다.
- **다음 접근:** Validation 대신 Train 교차검증으로 규제 강도와 클래스별 연결 규칙을 정해 선택 편향을 줄이고, 활 탐지 문구("bow", "bow and arrow" 등)를 바꿔 탐지율을 다시 확인할 계획입니다. 최종 모델은 별도의 Test 데이터에서 다시 검증합니다.