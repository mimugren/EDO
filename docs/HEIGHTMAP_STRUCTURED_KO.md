# 구조를 공유하는 높이맵과 z–디코더 형상 쌍

2026-11-09 사용자 요청: 무의미한 조각의 무작위 조합을 줄이고, 형상 전체에 공통 방향·곡률·간격·높이 변화가 있는 데이터를 만든다. 원본과의 완전한 일치보다 실제 디코더의 z–출력 형상 대응을 사용할 수 있도록 저장한다.

## 표현과 데이터

단일 채널 64×64, float32, 0~1 연속 높이다. 각 픽셀은 공통 바닥판 위에 쌓이는 추가 높이이며 바닥판 자체는 배열에서 제외한다. 최대 물리 높이와 가로·세로 길이는 아직 지정하지 않았다. GPU는 사용하지 않는다.

12,000개, 각 형상군 2,000개를 독립 시드로 생성했다. 학습 9,600 / 검증 1,200 / 시험 1,200개이며 배열 해시 기준 중복은 없다. 데이터 생성 시간은 23.17초다. 개별 샘플의 전체 회전, 높이 최대값·경사·중앙 상승, 폭·개수·곡률 등의 실제 매개변수는 `samples.jsonl`에 저장한다. 각 샘플의 높이를 최대값 1로 재정규화하지 않는다.

| 형상군 | 전체 형상을 조직하는 규칙 |
|---|---|
| parallel_ribs | 같은 방향과 간격을 공유하는 4~7개 리브; 두께와 높이는 연속 변화 |
| curved_ribs | 모든 리브가 같은 곡률장을 따라 휘며 간격을 유지 |
| branching_ribs | 공통 중심 리브에서 일정 순서로 분기; 분기의 기울기·곡률·폭을 공유 |
| radial_fins | 공통 허브와 일정 각도 간격; 같은 비틀림장을 따르는 7~11개 핀 |
| graded_pin_field | 4~6행·열의 각진 핀 배열; 공유된 전단 변형과 점진적인 크기·높이 변화 |
| warped_lattice | 두 방향 리브가 공유 변형장을 따라 휘며 교차 |

가장자리 3픽셀 여백, gate 0.05 기준 점유율 8~70%를 사용한다. 이는 이번 절차적 설계 분포의 선택이며 제작 한계나 성능 검증 조건이 아니다. 데이터는 특정 여섯 규칙에 기반한 초기 분포이며 모든 설계 가능성을 포괄하지 않는다. 공통 방향을 적용했지만 실제 공기 유입 방향을 확정한 것은 아니다.

- [입력 데이터 예시](../data/heightmaps_structured_20261109/preview.png)
- [생성 및 학습 설정](../configs/heightmap_structured.json)

## 학습

새 데이터에서 128차원 AE를 처음부터 최대 100 epoch 학습한 뒤, 그 최고 모델에 기존 디블러링·마스크 손실 학습을 최대 60 epoch 적용한다. 보정망 단독 8 epoch 이후 공동 학습한다. 모델 크기와 손실 구성은 기존 실험을 따른다. 현재 목적은 구조화된 데이터 분포와 사용할 수 있는 출력 쌍을 만드는 것이다. 이전 무작위 형상 실험과 데이터 분포가 달라 복원 수치를 동일 시험 집합의 성능 비교로 해석하지 않는다.

최종 손실은 높이 L1 + MSE + 0.3 × 높이 차분 L1 + 0.01 × mask BCE + 0.05 × soft Dice loss다. soft mask는 `sigmoid((H_pred - 0.05) / 0.01)`, 목표 mask는 `H >= 0.05`다. 실제 적용 gate는 0.05 미만만 0으로 만들고 그 이상 높이는 유지한다.

## z와 형상의 대응

실제 실행을 완료했다. 기본 AE 100 epoch에 203.34초, 디블러링·마스크 학습 60 epoch에 378.07초가 걸렸으며 모두 CPU 4 thread다. 최종 모델은 보정 학습의 56 epoch 체크포인트다.

새 시험 데이터 1,200개에서 높이 MAE 0.012660, RMSE 0.071837, gate 기준 평균 점유 IoU 0.933953이다. 같은 새 데이터의 기본 AE는 MAE 0.018130, RMSE 0.069268, IoU 0.884217이었다. 평균 오차·점유 겹침은 개선됐지만 RMSE는 증가했다. 수치만으로 모든 연결과 모서리가 보존됐다고 해석하지 않는다.

| 원본 형상군 | 최종 시험 점유 IoU |
|---|---:|
| 평행 리브 | 0.979337 |
| 곡선 리브 | 0.939580 |
| 분기 리브 | 0.931500 |
| 방사형 핀 | 0.943654 |
| 크기·높이가 변하는 핀 배열 | 0.927734 |
| 휘어진 격자 | 0.881914 |

- [실제 디코더 출력 갤러리](../outputs/heightmap_structured_20261109/pairs/decoded_gallery.png)
- [원본 → 디코더 → gate 비교](../outputs/heightmap_structured_20261109/pairs/pairs_preview.png)
- [시험 결과](../outputs/heightmap_structured_20261109/metrics.json)

아래 갤러리는 각 형상군의 첫 시험 샘플에 대응하는 실제 출력이다. 형상군별 대표 샘플을 성능 순위로 선별하지 않았다. 반복·분기·배열 구조가 보이지만 격자 등에서는 일부 연결·경계가 원본과 달라진다.

![실제 z 디코딩 형상](../outputs/heightmap_structured_20261109/pairs/decoded_gallery.png)

`outputs/heightmap_structured_20261109/pairs/` 안에서 같은 행 번호 `i`끼리 대응한다.

```text
z.npy[i] → decoder.pt의 decoder → decoder_raw.npy[i]
                                      ↓ gate 0.05
                               decoder_gated.npy[i]
```

원본 높이맵은 학습에 사용한 참조 데이터이며, 여기서 z와 쌍으로 저장하는 형상은 **실제 디코더 출력**이다. z는 데이터 12,000개를 최종 encoder로 압축한 값이다. 임의의 잠재좌표 전체가 유효하다는 검증이나 BO 실험은 하지 않는다.

- `z.npy`: (12000,128) 잠재값.
- `decoder_raw.npy`: (12000,1,64,64) 실제 연속 출력.
- `decoder_gated.npy`: 동일 크기, gate 적용 후 형상.
- `decoder.pt`: 해당 z를 해석하는 정확한 모델 복사본.
- `index.jsonl`: 행 번호, 원본 인덱스·형상군·시드·분할, 출력 점유율·높이·해시.
- `manifest.json`: 데이터 및 모델 해시, 쌍의 정의, 재로딩 검증과 중복·빈 형상 개수.
- `examples.npz`: 각 형상군에서 시험 순서상 처음 두 개의 실제 z와 입력·출력.

형상군 표기는 원본 생성 규칙의 출처이며 디코더 출력이 해당 규칙을 엄밀히 만족한다는 판정이 아니다. 디코더의 일부 모서리·연결은 원본과 달라질 수 있다. CFD 결과나 제작 가능 판정을 부여하지 않았다.

출력 쌍 12,000개 모두 저장했고 gate 적용 후 빈 형상은 0개, 배열 해시 기준 서로 다른 출력은 12,000개다. 코드 검사 13개를 통과했다. 저장 잠재값의 출처를 12개 샘플에서 encoder 출력과 대조해 최대 절대 차이 0을 확인했고, 재로딩한 모델의 decoder 출력 차이는 최대 1.28e-6이었다. 별도 `decode_latents.py` 실행으로 갤러리 예시 12개를 재현했으며 전체 12,000쌍의 gate 연산도 확인했다. 자세한 오차는 [검사 기록](../outputs/heightmap_structured_20261109/pairs/validation.json)에 저장했다.

## 재현

프로젝트 전용 `.venv-ae`를 사용한다. 기존 경로는 덮어쓰지 않으므로 새 실행 이름을 지정한다.

```powershell
.\.venv-ae\Scripts\python.exe scripts/heightmap_ae/generate_structured.py `
  --config configs/heightmap_structured.json --output data/structured_repeat

.\.venv-ae\Scripts\python.exe scripts/heightmap_ae/train.py `
  --config configs/heightmap_structured.json --dataset data/structured_repeat `
  --run runs/structured_repeat_base --output outputs/structured_repeat_base

.\.venv-ae\Scripts\python.exe scripts/heightmap_ae/train_deblur.py `
  --config configs/heightmap_structured.json --dataset data/structured_repeat `
  --baseline runs/structured_repeat_base/best.pt --baseline-output outputs/structured_repeat_base `
  --run runs/structured_repeat --output outputs/structured_repeat

.\.venv-ae\Scripts\python.exe scripts/heightmap_ae/export_latent_pairs.py `
  --checkpoint runs/structured_repeat/best.pt --latents outputs/structured_repeat/latent_codes.npy `
  --dataset data/structured_repeat --output outputs/structured_repeat/pairs
```

저장한 z에서 형상을 직접 다시 꺼내려면 다음 명령을 사용한다. 새 입력은 `(128,)` 또는 `(N,128)` 크기의 `.npy` 파일이다.

```powershell
.\.venv-ae\Scripts\python.exe scripts/heightmap_ae/decode_latents.py `
  --checkpoint outputs/heightmap_structured_20261109/pairs/decoder.pt `
  --latents my_z.npy --output outputs/my_decoded_shapes
```
