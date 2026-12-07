# 행동 분류 최종 모델 데모: 검출 모델 2개 → 원반 확대 창 + 448 여백 → ResNet18 → 8개 행동 확률
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
from torchvision.models import resnet18
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights, KeypointRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn_v2, keypointrcnn_resnet50_fpn,
)

st.set_page_config(page_title="행동 분류 모델 데모", layout="wide")
torch.set_num_threads(2)

# ---------- 설정 (노트북 22·25번과 같은 값) ----------
MODEL_PATH = Path(__file__).parent / "model_seed42.pt"
IMG_SIZE = 448
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PAD_FILL = (0, 0, 0)
PERSON_SCORE_THRESH = 0.5
FRISBEE_LABEL = 34              # COCO frisbee
BOX_SCORE_THRESH = 0.01         # 원반 검출 모델 설정 (20·25번과 같음)
INSET_THRESH = 0.5
INSET_SIZE = 160
INSET_CONTEXT = 1.6
INSET_BORDER = 3
INSET_COLOR = (0, 255, 255)
MARK_WIDTH_448 = 3
CORNERS = ["top-right", "top-left", "bottom-right", "bottom-left"]   # 점수가 같을 때 고르는 순서
CORNER_KO = {"top-right": "오른쪽 위", "top-left": "왼쪽 위", "bottom-right": "오른쪽 아래", "bottom-left": "왼쪽 아래"}
CLASS_NAMES = ["climbing", "jumping", "riding_a_bike", "riding_a_horse",
               "rowing_a_boat", "running", "shooting_an_arrow", "throwing_frisby"]
CLASS_KO = ["등반", "점프", "자전거 타기", "승마", "보트 노 젓기", "달리기", "활쏘기", "프리스비 던지기"]


@st.cache_resource(show_spinner="모델을 불러오는 중 (처음에는 검출 모델 가중치를 내려받아 오래 걸림)")
def load_models():
    person = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1).eval()
    obj = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                     box_score_thresh=BOX_SCORE_THRESH).eval()
    clf = resnet18(weights=None)
    clf.fc = nn.Linear(512, len(CLASS_NAMES))
    clf.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    return person, obj, clf.eval()


@torch.inference_mode()
def detect(img, person_model, obj_model):
    # 원본 크기 그대로 검출 → 점수 0.5 이상 중 가장 높은 사람 1명, 원반 1개
    x = TF.to_tensor(img)
    po = person_model([x])[0]
    oo = obj_model([x])[0]
    persons = [(float(s), [float(v) for v in b]) for s, b, l in zip(po["scores"], po["boxes"], po["labels"])
               if int(l) == 1 and float(s) >= PERSON_SCORE_THRESH]
    frisbees = [(float(s), [float(v) for v in b]) for s, b, l in zip(oo["scores"], oo["boxes"], oo["labels"])
                if int(l) == FRISBEE_LABEL and float(s) >= INSET_THRESH]
    person = max(persons, key=lambda d: d[0]) if persons else None
    frisbee = max(frisbees, key=lambda d: d[0]) if frisbees else None
    return person, frisbee


def canvas_geom(w, h, size=IMG_SIZE):
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return scale, (size - nw) // 2, (size - nh) // 2, nw, nh


def to_canvas(box, geom):
    s, ox, oy, _, _ = geom
    x1, y1, x2, y2 = box
    return (x1 * s + ox, y1 * s + oy, x2 * s + ox, y2 * s + oy)


def overlap(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def corner_rect(name, size=INSET_SIZE, S=IMG_SIZE):
    x = S - size if "right" in name else 0
    y = 0 if "top" in name else S - size
    return (x, y, x + size, y + size)


def inset_plan(w, h, person, frisbee):
    # 원반이 없으면 None (확대 창 없이 448 여백 사진 그대로)
    if frisbee is None:
        return None
    x1, y1, x2, y2 = frisbee[1]
    side = max(x2 - x1, y2 - y1, 1.0) * INSET_CONTEXT
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    src = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    geom = canvas_geom(w, h)
    s, ox, oy, nw, nh = geom
    img_rect = (ox, oy, ox + nw, oy + nh)
    fr_c = to_canvas((x1, y1, x2, y2), geom)
    m = 3 * MARK_WIDTH_448 * IMG_SIZE / 448
    keep = [(fr_c[0] - m, fr_c[1] - m, fr_c[2] + m, fr_c[3] + m)]
    if person is not None:
        keep.append(to_canvas(person[1], geom))

    def cost(c):   # 원반·사람 상자를 가장 적게 가리는 구석, 같으면 여백 쪽
        r = corner_rect(c)
        return sum(overlap(r, k) for k in keep) + 0.01 * overlap(r, img_rect)

    corner = min(CORNERS, key=cost)
    return dict(src=src, corner=corner, rect=corner_rect(corner))


def letterbox_img(img, size=IMG_SIZE):
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), PAD_FILL)
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def paste_inset(canvas, clean, plan):
    inner = INSET_SIZE - 2 * INSET_BORDER
    patch = clean.crop(tuple(int(round(v)) for v in plan["src"])).resize((inner, inner), Image.BILINEAR)
    framed = Image.new("RGB", (INSET_SIZE, INSET_SIZE), INSET_COLOR)
    framed.paste(patch, (INSET_BORDER, INSET_BORDER))
    canvas.paste(framed, (int(plan["rect"][0]), int(plan["rect"][1])))
    return canvas


@torch.inference_mode()
def classify(canvas, clf):
    x = torch.from_numpy(np.asarray(canvas, dtype=np.uint8).copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return torch.softmax(clf((x - mean) / std), dim=1)[0].numpy()


# ---------- 화면 ----------
st.title("사진 한 장으로 8가지 행동을 분류한다")
st.caption("객체 검출(Keypoint R-CNN, Faster R-CNN v2) → Inset 및 448×448 Padding → "
           "ResNet18(layer4·fc 학습, SGD) → 8가지 행동 분류 및 예측 확률")

with st.expander("모델 정보 (발표 자료 기준)"):
    st.markdown(
        "- Test 1,231장 한 번 평가: Macro F1 0.938 (95% 구간 0.923~0.952), Accuracy 0.939\n"
        "- Validation Macro F1 0.961 (seed 42)\n"
        "- Test 오답 75장 중 32장이 점프↔달리기 혼동\n"
        "- 데이터: Stanford 40 Actions 중 8개 행동, 연구·교육용"
    )

if not MODEL_PATH.exists():
    st.error("model_seed42.pt가 없습니다. app.py와 같은 폴더에 넣어 주세요.")
    st.stop()

file = st.file_uploader("사진 올리기 (jpg, png)", type=["jpg", "jpeg", "png"])
if file is not None:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")   # 휴대폰 사진 회전 정보 반영
    person_model, obj_model, clf = load_models()
    with st.spinner("검출하고 분류하는 중"):
        person, frisbee = detect(img, person_model, obj_model)
        plan = inset_plan(img.width, img.height, person, frisbee)
        canvas = letterbox_img(img)
        if plan is not None:
            canvas = paste_inset(canvas, img, plan)
        probs = classify(canvas, clf)


    top = int(np.argmax(probs))

    # 화면 표시용 원본 이미지 크기 조정
    display_img = ImageOps.pad(
        img.copy(),
        (448, 448),
        color=(255, 255, 255)
    )

    # 원본 이미지와 전처리 이미지 비교
    c1, c2 = st.columns(2)

    c1.image(
        display_img,
        caption="원본 이미지",
        width=350
    )

    c2.image(
        canvas,
        caption="전처리 이미지 (448×448)",
        width=350
    )

    # 예측 결과 출력
    st.subheader(f"예측: {CLASS_KO[top]} ({CLASS_NAMES[top]}) · {probs[top]:.1%}")

    for i in np.argsort(probs)[::-1]:
        st.progress(float(probs[i]), text=f"{CLASS_KO[i]} ({CLASS_NAMES[i]}) {probs[i]:.1%}")

    # 객체 검출 결과 출력
    info = [f"사람: {'점수 %.2f' % person[0] if person else '못 찾음'}",
            f"원반: {'점수 %.2f' % frisbee[0] if frisbee else '못 찾음 (확대 창 없음)'}"]

    if plan is not None:
        info.append(f"확대 창 위치: {CORNER_KO[plan['corner']]}")

    st.caption(" · ".join(info))