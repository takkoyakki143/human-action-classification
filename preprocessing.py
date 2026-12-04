# ============================================================
# 공통 이미지 전처리 모듈
# preprocessing.py
# ============================================================
# 수행 목적:
# 기존 02_image_preprocessing.ipynb에서 검증한 전처리 코드,
# Dataset 및 DataLoader 구성 코드를 Baseline에서 재사용한다.
#
# 기존 전처리 조건 유지
# 원본 이미지 및 CSV 파일 수정 없음
# Test 이미지 로딩 및 전처리 없음
# ============================================================
# Memo
# AI의 모듈화 구현 방식, 팀에서 결정한 전처리 및 실험 조건은 변경하지 않았음.
# Seed별 DataLoader 재현성 관리는 이후 공통 학습 환경 구성 단계에서 협의하여 적용. 현재는 기존 코드를 유지
#   데이터 누수 방지 확인
# - Train과 Validation의 기존 분할 유지
# - ImageNet 평균과 표준편차 사용
# - Train과 Validation의 합산 통계 계산 없음
# - Test Dataset 및 DataLoader 생성 없음
# - Test 이미지 로딩 없음
# - 원본 이미지와 CSV 수정 없음
# - 데이터 증강 없음
# - feature_df 사용 없음
#

# ------------------------------------------------------------
# 1. 라이브러리 불러오기
# ------------------------------------------------------------

import torch
import pandas as pd

from pathlib import Path
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


# ------------------------------------------------------------
# 2. 프로젝트 경로 및 CSV 불러오기
# ------------------------------------------------------------

BASE_DIR = Path(r"C:\human-action-classification")
DATA_DIR = BASE_DIR / "data" / "action_dataset"

class_counts = pd.read_csv(DATA_DIR / "class_counts.csv")
class_mapping = pd.read_csv(DATA_DIR / "class_mapping.csv")
metadata = pd.read_csv(DATA_DIR / "metadata.csv")


# ------------------------------------------------------------
# 3. Train 및 Validation 데이터 분리
# ------------------------------------------------------------

train_meta = metadata[
    metadata["split"] == "train"
].copy().reset_index(drop=True)

val_meta = metadata[
    metadata["split"] == "val"
].copy().reset_index(drop=True)

# 실제 이미지 파일 경로 생성

train_meta["full_path"] = train_meta["image_path"].apply(
    lambda p: DATA_DIR / p
)

val_meta["full_path"] = val_meta["image_path"].apply(
    lambda p: DATA_DIR / p
)


# ------------------------------------------------------------
# 4. 공통 이미지 전처리 설정
# ------------------------------------------------------------

IMAGE_SIZE = 224
PADDING_COLOR = (124, 116, 104)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------
# 5. Resize + Padding 함수
# ------------------------------------------------------------

def resize_and_pad(image):

    # 1. 원본 이미지 크기 확인
    original_width, original_height = image.size

    # 2. 종횡비를 유지하기 위한 크기 조정 비율 계산
    scale = IMAGE_SIZE / max(original_width, original_height)

    # 3. Resize 이후 이미지 크기 계산
    new_width = max(1, round(original_width * scale))
    new_height = max(1, round(original_height * scale))

    # 4. 이미지 Resize
    resized_image = image.resize(
        (new_width, new_height),
        resample=Image.Resampling.BILINEAR
    )

    # 5. Padding 배경 생성
    padded_image = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        PADDING_COLOR
    )

    # 6. 이미지가 중앙에 위치하도록 좌표 계산
    left = (IMAGE_SIZE - new_width) // 2
    top = (IMAGE_SIZE - new_height) // 2

    # 7. 배경 중앙에 Resize 이미지 배치
    padded_image.paste(
        resized_image,
        (left, top)
    )

    return padded_image


# ------------------------------------------------------------
# 6. Tensor 변환 및 ImageNet 정규화
# ------------------------------------------------------------

to_tensor = transforms.ToTensor()

normalize = transforms.Normalize(
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD
)


# ------------------------------------------------------------
# 7. 통합 전처리 함수
# ------------------------------------------------------------

def preprocess_image(image):

    # Resize + Padding
    image = resize_and_pad(image)

    # Tensor 변환
    image = to_tensor(image)

    # ImageNet 정규화
    image = normalize(image)

    return image


# ------------------------------------------------------------
# 8. 사용자 정의 Dataset 클래스
# ------------------------------------------------------------

class ActionDataset(Dataset):

    # 1. 초기 설정
    def __init__(self, metadata, transform):

        self.metadata = metadata.copy().reset_index(drop=True)
        self.transform = transform

    # 2. 전체 데이터 수 반환
    def __len__(self):

        return len(self.metadata)

    # 3. 개별 데이터 불러오기
    def __getitem__(self, idx):

        # 메타데이터에서 해당 이미지 정보 선택
        row = self.metadata.iloc[idx]

        # 이미지 파일 경로
        image_path = row["full_path"]

        # 정답 레이블
        target_id = int(row["target_id"])

        # 이미지 식별자
        image_id = row["image_id"]

        # 원본 이미지 불러오기 및 전처리
        with Image.open(image_path) as im:
            image = self.transform(im)

        # 정답 레이블을 Tensor로 변환
        target = torch.tensor(
            target_id,
            dtype=torch.long
        )

        # 이미지, 정답, 식별자 반환
        return image, target, image_id


# ------------------------------------------------------------
# 9. Train 및 Validation Dataset 생성
# ------------------------------------------------------------

train_dataset = ActionDataset(
    metadata=train_meta,
    transform=preprocess_image
)

val_dataset = ActionDataset(
    metadata=val_meta,
    transform=preprocess_image
)


# ------------------------------------------------------------
# 10. DataLoader 공통 설정
# ------------------------------------------------------------

BATCH_SIZE = 32
NUM_WORKERS = 0
DROP_LAST = False

TRAIN_SHUFFLE = True
VAL_SHUFFLE = False


# ------------------------------------------------------------
# 11. Train 및 Validation DataLoader 생성
# ------------------------------------------------------------

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=TRAIN_SHUFFLE,
    num_workers=NUM_WORKERS,
    drop_last=DROP_LAST
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=VAL_SHUFFLE,
    num_workers=NUM_WORKERS,
    drop_last=DROP_LAST
)

