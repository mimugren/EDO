# 단일 채널 높이맵 생성 및 CPU AutoEncoder

2026-11-09 사용자 정정에 따라 입력은 **0~1 연속 높이를 가진 2차원 단일 채널 평면**이다. 3차원 이진 복셀을 학습하지 않는다. 각 픽셀의 값은 바닥판 위의 추가 높이를 나타낸다. `0`은 추가 높이 없음, `1`은 지정할 최대 추가 높이다. 바닥판 두께는 배열에 포함하지 않는다.

실제 단위가 필요할 때 `height_mm = H * maximum_height_mm`로 해석한다. 현재 데이터는 무차원이며, 최대 높이나 실제 가로·세로 길이를 임의로 확정하지 않았다. 각 샘플을 최대값 1로 개별 재정규화하지 않으므로 샘플마다 다른 최대 높이가 보존된다.

## 데이터

- 파일: `data/heightmaps_20261109/heightmaps.npy`
- 배열: **(12000, 1, 64, 64), float32**
- 학습 9,600 / 검증 1,200 / 시험 1,200개. 모든 형상군에서 80/10/10 비율로 분리한다.
- 12,000개 모두 해시 기준 중복 없이 생성했다. 회전 등으로 기존 샘플을 증강해 분할하지 않고 각 샘플을 독립 시드로 생성한다.
- `samples.jsonl`: 형상군, 랜덤 시드, SHA256, 평균·최대 높이, 점유 면적 비율.
- `splits.npz`: 학습·검증·시험 인덱스. `manifest.json`: 설정·형식·전체 데이터 해시.
- 생성된 높이맵의 가장자리 2픽셀은 0이며, 게이트 0.05 기준 점유 면적이 2~88%인 샘플을 채택한다. 이는 이번 합성 데이터 분포를 정하기 위한 조건이며 물리적 제작 한계가 아니다.

형상군은 각 2,000개다.

| 형상군 | 구성 |
|---|---|
| straight_angular | 직선 띠, 회전된 직사각형, 꺾인 선, 경사진 높이 |
| curved_ribbons | S자, 곡선 띠, 열린 호; 위치별 폭·높이 변화 |
| branching_ridges | 여러 방향으로 분기하는 능선과 가는 가지 |
| stepped_platforms | 각진 영역을 겹친 계단형 높이 |
| smooth_relief | 연속 봉우리·불규칙한 굴곡과 등고선 |
| mixed | 선·곡선·분기 구조와 면·연속 높이 구조의 혼합 |

body는 최대 높이 연산으로 합친다. 픽셀마다 바닥에서 해당 높이까지 채워지는 구조이므로 공중에 떠 있는 고체나 아래가 빈 돌출부는 표현하지 않는다. 형상군은 현재의 절차적 생성 분포이며 모든 가능한 형상의 다양성을 포괄한다는 주장은 하지 않는다.

[데이터 미리보기](../data/heightmaps_20261109/preview.png)

## AE와 학습

`Conv2d` 인코더 3단(채널 8/16/32), 128차원 선형 잠재층, 대칭적인 `ConvTranspose2d` 디코더를 사용한다. 출력은 sigmoid로 [0,1]에 둔다. 모델은 547,281개 파라미터다.

64×64의 4,096개 값을 128개 값으로 압축하므로 **값 개수 기준 32:1**이다. 모델 가중치와 파일 형식의 저장 비용을 포함한 압축률은 아니다.

- 학습 입력과 목표는 동일한 원본 연속 높이맵이다.
- 손실: 높이 MSE + 0.05 × 가로·세로 높이 차분의 평균 L1 오차.
- AdamW, 학습률 0.001, batch 128, 최대 100 epoch.
- 검증 손실로 최고 체크포인트를 선택한다. 시험 데이터는 최종 복원 평가에만 사용한다.
- CPU 전용 PyTorch `2.9.1+cpu`, CPU thread 4개. CUDA 빌드가 설치된 경우 이 스크립트는 실행을 거부한다.
- 전용 환경은 `.venv-ae`다. 기존 OpenFOAM 후처리 `.venv`와 전역 Python·GPU 환경은 변경하지 않았다.

설정은 [configs/heightmap_ae.json](../configs/heightmap_ae.json)에 있다. 일반 AE 압축·복원만 수행한다. CFD·GP·BO나 잠재 공간 샘플링 실험은 수행하지 않는다.

## 실제 완료 결과 (2026-11-09)

데이터 생성 14.60초, CPU 4 thread로 100 epoch 학습·최종 평가·그림 저장까지 211.43초가 걸렸다. 검증 손실로 선택한 모델은 99 epoch 체크포인트다.

| 시험 데이터 1,200개 기준 | 결과 |
|---|---:|
| 원본 연속 높이 복원 MAE | 0.020491 |
| 원본 연속 높이 복원 RMSE | 0.064729 |
| 입력과 출력 모두 gate 적용 후 MAE | 0.020109 |
| gate 기준 점유 영역 평균 IoU | 0.828748 |

MAE 0.020491은 전체 정규화 높이 범위의 약 2.05%에 해당한다. 배경 픽셀을 포함한 평균이므로 가는 선의 복원 품질까지 이 수치 하나로 설명하지 않는다. 직선·곡선·분기 형상군의 점유 영역 IoU는 각각 0.740, 0.746, 0.704다. 실제 그림에서도 가는 가지가 소실되거나 모서리가 둥글어지는 현상이 보인다. 현재 모델은 첫 압축·복원 기준 결과다.

[전체 평가 수치](../outputs/heightmap_ae_20261109/metrics.json) · [복원 그림](../outputs/heightmap_ae_20261109/reconstruction_examples.png)

저장 모델을 별도 복원 명령으로 다시 불러와 첫 시험 샘플을 확인했다. 일괄 평가 결과와의 최대 절대 차이는 8.05e-7이며, 게이트 출력은 정의한 연산과 정확히 일치했다. 코드 검사 3개도 통과했다. 통합 PowerShell 실행기의 구문은 확인했으며, 이번 데이터 생성과 학습은 각각 Python 명령으로 실행했다.

## 적용 시 게이트

기본 임계값은 사용자 후속 요구를 반영한 초기 설정 **0.05**다.

```text
H_applied = 0,       H < 0.05
H_applied = H,       H >= 0.05
```

임계값 이상의 높이는 원래 소수값을 유지한다. 전체를 이진화하거나 반올림하지 않는다. 예를 들어 0.01은 0으로, 0.37은 그대로 0.37로 남긴다. 실제 높이 단위를 정한 후 임계값의 물리적 의미를 조정할 수 있다.

학습은 원본 연속 높이로 수행하며, 복원 후 원본 출력과 게이트 적용 출력을 각각 저장한다. 게이트 평가에서는 입력에도 같은 게이트를 적용한 값과 비교한다.

## 파일

- `runs/heightmap_ae_20261109/best.pt`: 검증 손실이 가장 낮은 모델.
- `latest.pt`: 모델·optimizer·scheduler·학습 이력 포함 재개 체크포인트.
- `training.log`, `history.json`, `status.json`: 진행·종료 상태와 epoch별 기록.
- `provenance/`: 학습 시작 시점의 코드, 환경 패키지와 데이터 manifest.
- `outputs/heightmap_ae_20261109/metrics.json`: 최종 시험 오차 및 형상군별 결과.
- `latent_codes.npy`: 원본 데이터 순서에 대응하는 (12000,128) 잠재 표현.
- `test_indices.npy`: 시험 데이터의 원본 인덱스.
- `test_reconstructed_raw.npy`, `test_reconstructed_gated.npy`: 시험 데이터 순서의 복원값.
- `training_curve.png`, `dataset_examples.png`, `reconstruction_examples.png`: 학습과 실제 복원 그림.

복원 그림은 형상군별 시험 오차 중앙값에 해당하는 예시와 전체 시험에서 오차가 가장 큰 예시를 포함한다. 잘 된 사례만 선택하지 않는다.

## 재실행

프로젝트에서 새 실행 이름을 사용한다. 기존 결과는 덮어쓰지 않는다.

```powershell
Set-Location C:\26\EDO
.\scripts\run_heightmap_ae.ps1 -RunName heightmap_ae_repeat -DatasetPath C:\26\EDO\data\heightmaps_20261109
```

`DatasetPath`를 생략하면 새 실행 이름으로 데이터를 생성한다. 설정의 dataset 부분이 기존 데이터와 다르면 학습을 중단한다. 중단된 실행을 재개할 때는 동일한 이름·데이터·설정에 `-Resume`을 붙인다. 자동 재개 분기는 이번 최초 완료 실행과 별도로 전체 검증하지 않았다.

높이맵 하나를 복원하려면 `.npy`로 저장하고 다음을 실행한다. 입력 크기는 64×64여야 하며 자동 크기 변경은 하지 않는다.

```powershell
.\.venv-ae\Scripts\python.exe .\scripts\heightmap_ae\reconstruct.py `
  --checkpoint .\runs\heightmap_ae_20261109\best.pt `
  --input .\my_heightmap.npy --output .\outputs\my_heightmap_reconstruction --gate 0.05
```

새 환경의 CPU 전용 설치는 다음 명령을 사용한다. 네트워크 다운로드가 필요할 수 있다.

```powershell
python -m venv .venv-ae
.\.venv-ae\Scripts\python.exe -m pip install -r requirements-ae.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

전체 패키지 버전을 고정했고 torch는 `+cpu` 빌드로 고정했다. 실행 기록 환경은 Python 3.14.0 / Windows다.

## 코드 검사

```powershell
.\.venv-ae\Scripts\python.exe -m unittest discover -s tests/heightmap_ae -v
```

형상별 재현성·연속 높이 범위, 게이트의 엄밀한 동작, CPU AE 순전파·역전파를 확인한다. 실제 품질은 별도 시험 데이터의 오차와 그림을 통해 확인한다. 이 결과가 실제 제작성이나 냉각 성능 검증을 의미하지는 않는다.

## 출력 디블러링 추가 (2026-11-09 후속 요청)

흐름은 `높이맵 → encoder → 128차원 잠재값 → decoder → 학습형 디블러링 → gate`다. 기존 decoder에도 전치합성곱이 들어 있으므로 전치합성곱을 추가하는 것만으로 흐림이 역변환된다고 가정하지 않았다. 알려진 블러 커널이 없는 상황에서, AE 출력과 원본 높이맵 쌍으로 보정을 학습하는 잔차 CNN을 추가했다. 이는 알려진 PSF에 대한 Wiener/Richardson–Lucy 역필터가 아니다. AE가 반드시 흐려야 하는 것은 아니며, 이번 결과의 흐림에는 압축과 손실함수·학습 상태가 함께 영향을 줄 수 있다.

보정망은 3×3 합성곱 4개, 내부 채널 8개이며 두 번째 층은 dilation 2다. 보정망 입력은 디코더의 단일 채널 출력뿐이다. 원본 높이맵이나 encoder 특징을 보정망으로 우회 전달하지 않으므로 최종 형상은 128개 잠재값만으로 복원할 수 있다. 보정값을 AE 출력에 더한 후 [0,1]로 제한한다.

기존 최고 모델에서 시작해 처음 8 epoch는 AE를 고정하고 보정망만 학습한다. 이후 AE와 보정망을 함께 최대 60 epoch까지 학습한다. **보정 후 최종 연속 높이맵과 원본** 사이의 `L1 + MSE + 0.3 × 높이 차분 L1`을 최소화한다. gate는 학습 손실 앞에 두지 않고 최종 적용 단계에 둔다. 잠재 차원, 데이터, 학습·검증·시험 분할, gate 0.05는 유지한다. 체크포인트 선택은 검증 손실로만 한다.

기존 시험 그림과 동일한 샘플을 `원본 / 이전 AE / 새 AE의 보정 전 / 보정 후` 순서로 비교한다. 전체·형상군별 높이 MAE, RMSE, 점유 IoU 외에 높이 차분 MAE와 원본의 높이 차분이 0.05를 넘는 경계에서의 차분 MAE를 기록한다. 추가 학습과 손실함수 변경이 함께 있으므로 기존 모델 대비 개선을 보정망 하나의 효과로 분리해 해석하지 않는다. 공동 학습된 보정 전 출력 역시 보정망과 함께 작동하도록 학습된 중간 결과다.

```powershell
.\.venv-ae\Scripts\python.exe scripts/heightmap_ae/train_deblur.py `
  --config configs/heightmap_ae_deblur.json `
  --dataset data/heightmaps_20261109 `
  --baseline runs/heightmap_ae_20261109/best.pt `
  --baseline-output outputs/heightmap_ae_20261109 `
  --run runs/heightmap_ae_deblur_repeat `
  --output outputs/heightmap_ae_deblur_repeat
```

새 체크포인트도 위의 `reconstruct.py --checkpoint ...` 명령으로 복원한다. 모델 종류를 체크포인트에서 읽어 디블러링까지 자동 적용한다. 잠재 표현도 새 encoder 기준으로 다시 저장하므로 이전 잠재값과 새 decoder를 섞지 않는다. 이번 디블러링 실행기는 재개 옵션을 제공하지 않으며 새 실행 이름으로 시작한다.

### 디블러링 실행 결과

CPU 4 thread에서 60 epoch와 최종 평가를 405.13초에 완료했다. 검증 손실 최저 모델은 44 epoch다. 파라미터는 548,602개이며 잠재 차원은 128로 유지했다. 같은 시험 샘플 1,200개의 비교 결과는 다음과 같다.

| 지표 | 기존 AE | AE + 디블러링 |
|---|---:|---:|
| 높이 MAE ↓ | 0.020491 | 0.018703 |
| 높이 RMSE ↓ | 0.064729 | 0.068217 |
| 점유 영역 IoU ↑ | 0.828748 | 0.852269 |
| 전체 높이 차분 MAE ↓ | 0.020944 | 0.019229 |
| 원본 경계의 높이 차분 MAE ↓ | 0.188753 | 0.183063 |

높이 MAE는 약 8.7% 감소했지만 RMSE는 약 5.4% 증가했다. 평균 오차와 점유 영역 일치는 개선됐으나 큰 높이 오차까지 개선된 것은 아니다. 그림에서는 곡선의 퍼진 가장자리가 줄어들고 더 또렷해졌지만, 가는 가지 소실과 모서리의 둥글어짐은 남는다. 원본 형상을 충분히 복원했다고 결론 내리지 않는다. 형상군별로는 곡선·직선·분기 경계 차분 오차가 감소했으나 연속 굴곡·혼합 형상의 해당 경계 오차는 증가했다.

- [동일 샘플 비교 그림](../outputs/heightmap_ae_deblur_20261109/comparison_all.png)
- [전체·형상군별 수치](../outputs/heightmap_ae_deblur_20261109/metrics.json)
- [최종 모델](../runs/heightmap_ae_deblur_20261109/best.pt)
- [새 잠재 표현](../outputs/heightmap_ae_deblur_20261109/latent_codes.npy)
- [검사 기록](../outputs/heightmap_ae_deblur_20261109/validation.json)

검사 6개 통과, 기존 체크포인트 호환성 확인, 새 모델 별도 복원 명령 재실행과 최종 gate의 정확한 연산 일치를 확인했다. 기존 데이터와 모델 결과는 보존했다.

## 마스크 손실 추가 실험 (2026-11-09)

원본의 점유 마스크는 `M = (H >= 0.05)`이며, 예측의 학습용 soft mask는 `sigmoid((H_pred - 0.05) / 0.01)`이다. 기존 디블러링 최종 출력의 높이 손실에 `0.01 × BCE + 0.05 × (1 - soft Dice)`를 더한다. BCE는 모든 픽셀 평균, soft Dice는 샘플별 영역 겹침을 계산한 후 샘플 평균이다. BCE는 logits 입력으로 계산해 수치적으로 안정화한다. 이진 마스크로 직접 잘라 역전파하지 않으며, 실제 적용과 평가는 기존의 `>= 0.05` 이진 마스크를 사용한다.

높이 손실은 `L1 + MSE + 0.3 × 높이 차분 L1`로 유지한다. 마스크는 높이 0.05 이상 영역의 존재 여부를 학습하고, 그 영역의 실제 높이는 기존 높이 손실로 학습한다. 마스크 항의 가중치와 온도는 첫 실험 설정이며 시험 데이터로 탐색해 선택하지 않았다. 이 손실은 연결성이나 모든 가지의 보존을 수학적으로 보장하지 않는다.

비교를 위해 기존 디블러링 최고 모델에서 이어 학습하지 않고, 기존 디블러링 실험과 동일한 최초 AE 체크포인트에서 다시 시작한다. 초기 시드, 네트워크, 128차원 잠재값, 데이터 분할, 학습률, 8 epoch 보정망 단독 학습 후 공동 학습, 최대 60 epoch 조건을 유지한다. 체크포인트는 새 전체 검증 손실이 가장 낮은 시점으로 선택한다. 단일 시드의 같은 합성 분포 내 비교다.

```powershell
.\.venv-ae\Scripts\python.exe scripts/heightmap_ae/train_deblur.py `
  --config configs/heightmap_ae_mask.json `
  --dataset data/heightmaps_20261109 `
  --baseline runs/heightmap_ae_20261109/best.pt `
  --baseline-output outputs/heightmap_ae_20261109 `
  --run runs/heightmap_ae_mask_repeat `
  --output outputs/heightmap_ae_mask_repeat
```

마스크 평가는 `scripts/heightmap_ae/evaluate_masks.py`를 사용한다. 8방향으로 붙은 점유 픽셀을 한 덩어리로, 4방향 배경 중 바깥에 닿지 않는 영역을 내부 구멍으로 센다. 작은 성분을 제거하지 않는다. 덩어리·구멍 수가 같아도 위치나 가지 형태까지 같다는 뜻은 아니므로 영역 오차 그림과 함께 본다. 경계 F1은 1픽셀 이내 오차를 허용한다.

### 마스크 손실 실행 결과

CPU로 60 epoch 학습·평가를 406.17초에 완료했고 검증 손실 최저 모델은 57 epoch다. 기존 디블러링 모델과 동일한 시험 데이터 1,200개, gate 0.05로 비교했다. 아래 비율과 점수는 샘플별 계산 후 평균이다.

| 지표 | 마스크 손실 없음 | 마스크 손실 추가 |
|---|---:|---:|
| 점유 IoU ↑ | 0.852269 | 0.858140 |
| Dice ↑ | 0.916800 | 0.920347 |
| 원본 점유 영역 중 누락 비율 ↓ | 6.733% | 7.307% |
| 예측 점유 영역 중 불필요한 추가 비율 ↓ | 9.582% | 8.404% |
| 경계 F1 (1픽셀 허용) ↑ | 0.946753 | 0.953001 |
| 덩어리 수 일치율 ↑ | 83.417% | 81.333% |
| 덩어리·구멍 수 모두 일치하는 비율 ↑ | 56.333% | 55.500% |
| 높이 MAE ↓ | 0.018703 | 0.018651 |
| 높이 RMSE ↓ | 0.068217 | 0.068190 |

영역 겹침과 경계 점수는 소폭 개선됐으나, 원본 영역 누락 및 덩어리 수 일치는 악화됐다. 불필요한 추가 영역이 줄어든 효과가 있으나 가는 가지 보존 문제는 해결하지 못했다. 같은 샘플의 직선 예시는 IoU가 0.761→0.756으로 낮아졌고, 곡선 예시는 0.846→0.863, 분기 예시는 0.696→0.716으로 높아졌다. 개선 사례로 그림을 다시 고르지 않았다. 이 한 번의 설정 결과로 마스크 손실 전체의 가능성을 부정하거나 충분한 복원이 됐다고 결론 내리지 않는다.

- [마스크 비교 그림](../outputs/heightmap_mask_loss_comparison_20261109/mask_all.png)
- [높이 비교 그림](../outputs/heightmap_mask_loss_comparison_20261109/height_preview.png)
- [비교 수치와 검사 기록](../outputs/heightmap_mask_loss_comparison_20261109/comparison_summary.json)
- [저장 모델](../runs/heightmap_ae_mask_20261109/best.pt)

검사 11개를 통과했고 저장 모델을 별도 명령으로 복원해 일괄 평가 출력과 허용 오차 1e-5 이내 일치함을 확인했다. gate 연산과 12,000×128 잠재값 저장을 확인했으며, 두 설정은 마스크 손실 항 외에 동일하다.

```powershell
.\.venv-ae\Scripts\python.exe scripts/heightmap_ae/evaluate_masks.py `
  --output outputs/heightmap_mask_compare_repeat `
  --reference-output outputs/heightmap_ae_deblur_20261109 `
  --candidate-output outputs/heightmap_ae_mask_20261109 `
  --reference-label "Without mask loss" --candidate-label "With mask loss" `
  --reference-key without_mask_loss --candidate-key with_mask_loss --threshold 0.05
```
