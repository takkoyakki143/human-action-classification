# 정지 이미지의 행동 분류 프로젝트
입력은 RGB 이미지, 정답은 metadata.csv의 target_id입니다.
image_path는 이 폴더 기준 상대 경로입니다. 클래스명/원본 파일명/경로를 모델 입력 특징으로 사용하지 마세요.
클래스별 하위 폴더가 없으므로 CSV 기반 Dataset을 사용하세요.

같은 Train/Val/Test로 ResNet18 Scratch와 ImageNet 사전학습 Transfer Learning을 비교합니다.
Accuracy, Macro F1, 클래스별 Recall, Confusion Matrix, Train/Val loss, 학습 시간과 GPU를 기록합니다.
모델 선택과 개선 실험은 Val로 하고 Test는 최종 모델 결정 후 평가합니다.
증강은 Train에만 적용하고 입력 Resize/정규화 조건을 기록하세요.

공식 Train에서 Val을 분리하고 정확 중복/수동 검수 그룹을 정리한 교육용 분할입니다.
사람 ID가 없으므로 인물 단위 분할을 보장하지 않습니다. 유사 이미지/배경 편향을 검수해야 합니다.
XML의 사람 박스 정보는 사용하지 않으며 전체 이미지로 분류합니다.
스포츠 관련 행동을 선택했어도 jumping/running 같은 클래스에는 일상 장면이 포함될 수 있습니다.
모델은 자세의 정확성, 운동 숙련도, 경기 전술을 평가하지 않습니다.

출처: Yao et al., Human Action Recognition by Learning Bases of Action Attributes and Parts, ICCV 2011.
데이터/이미지 이용과 배포는 원본의 이용 조건에 따릅니다.
