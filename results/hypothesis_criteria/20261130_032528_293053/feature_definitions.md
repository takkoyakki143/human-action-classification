# 이미지 특성 변수 정의

## 기존 EDA 변수 15개

| 변수 | 정의 및 계산 방법 |
| --- | --- |
| width | 이미지 너비(px) |
| height | 이미지 높이(px) |
| megapixels | width * height / 1,000,000 |
| aspect_ratio | width / height |
| file_size_kb | file_size_bytes / 1024 (KiB) |
| R_mean | R 채널 픽셀값 평균 |
| G_mean | G 채널 픽셀값 평균 |
| B_mean | B 채널 픽셀값 평균 |
| R_std | R 채널 픽셀값 표준편차 |
| G_std | G 채널 픽셀값 표준편차 |
| B_std | B 채널 픽셀값 표준편차 |
| brightness | Grayscale 픽셀값 평균 |
| contrast | Grayscale 픽셀값 표준편차 |
| mean_channel_diff | 픽셀별 RGB 채널 차이의 이미지 전체 평균 |
| max_channel_diff | 픽셀별 RGB 채널 차이의 이미지 전체 최댓값 |

## 계산 원칙

- 원본 이미지의 RGB 픽셀값 범위: 0~255
- Grayscale 변환: PIL convert("L")
- 이미지 내부 픽셀 표준편차: ddof=0
- 클래스별 특성 표준편차: ddof=1
- 픽셀별 RGB 채널 차이:
  (abs(R-G) + abs(G-B) + abs(B-R)) / 3
- 가설 기준 설정에 Resize, Padding, 정규화된 픽셀값을 사용하지 않음

## 가설 검증용 파생 변수

| 변수 | 계산 방법 |
| --- | --- |
| aspect_deviation | abs(ln(width / height)) |
| abs_z_megapixels | 절댓값 클래스 기준 해상도 Z-score |
| abs_z_aspect_ratio | 절댓값 클래스 기준 종횡비 Z-score |
| abs_z_brightness | 절댓값 클래스 기준 밝기 Z-score |
| abs_z_contrast | 절댓값 클래스 기준 명암 대비 Z-score |
| abs_z_mean_channel_diff | 절댓값 클래스 기준 RGB 평균 채널 차이 Z-score |
| atypicality_score | 대표 변수 5개의 절댓값 Z-score 평균 |
| H5_group | Train Q3 이상이면 high, 미만이면 comparison |

## 공통 원칙

- Train 640장만 기준 설정에 사용
- 기준값은 반올림하지 않은 원래 정밀도로 저장
- Validation에서는 Train 기준값과 클래스 통계량을 그대로 적용
- 표본 부족을 이유로 가설 또는 기준을 변경하지 않음
- 표본 10장은 탐색적 분석을 위한 내부 기준
- 오분류율 비교를 인과관계로 확대 해석하지 않음
- 학습 전략과 Seed별 결과 종합 방법은 별도로 사전 확정
