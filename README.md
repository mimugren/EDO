# EDO · 방열핀 형상 생성과 OpenFOAM 해석

잠재변수 `z`에서 핀 구조를 만들고, 그 구조를 사람이 해석할 수 있는 특징으로 요약하는 설계 과제다. 핀 개수와 다음 학습 방식은 아직 정하지 않았다.

**[현재 PC에서 다른 PC의 CPU와 RAM으로 계산하기](docs/SECOND_PC_KO.md)** · [VAE 형상 생성](VAE/prepare_cfd_grid.py) · [형상 특징 계산](VAE/share/code25/feats25.py) · [기존 CFD 결과표](outputs/vae_grid_cfd_20261209/results.csv)

![기존 VAE로 생성한 형상 배열](outputs/vae_grid_cfd_20261209/heightmap_grid.png)

아래는 시기별 실험 기록이다. 날짜별로 해석 조건과 검증 범위가 다르다.

## 서버 GPU 공랭 해석 (2026-12-13)

NVIDIA RTX PRO 6000 Blackwell Server Edition의 공랭 기준점으로 600 W 정상상태와 300–600 W 반복 부하를 시험한다. 형상과 덕트 크기는 연구용 가정이다. [설계 문제, 실제 계산 결과 및 재현 명령](docs/GPU_SERVER_CFD_KO.md)

평행 핀 채널과 방향성 열확산판을 모델링한 후속 3영역 해석은 제조사의 풍량–압력손실 곡선과 대조한다. [기준 방열판 및 VAE 비교](docs/GPU_SERVER_COOLER_BENCHMARK_KO.md)

2026-11-02: 프로젝트를 TopoDiff/격자 연구에서 OpenFOAM 방열판 해석으로 전환했다. 공식 OpenFOAM Windows 배포본을 프로젝트 안에 설치하고, **바닥판 + 직선 핀 하나**의 실제 3D 열·유동 계산을 완료했다.

## 최신 파이프라인 상태 (2026-11-05)

압력 선형계산을 PCG/DIC로 바꾸고, 같은 허용오차에서 전체 2,000회를 재실행했다. 압력 목표 미달 0회, 검사 21/21 통과, 경고 없는 `completed`다. 솔버 실행 시간은 62.36초이며, 물리 조건·격자는 유지하고 기존 온도·압력손실을 재현했다. 기본 엄격 검사는 모든 압력 계산의 목표 충족을 요구한다.

- [압력 정체의 원인과 수정 검증](docs/PRESSURE_CONVERGENCE_FIX_KO.md)
- [최신 결과](outputs/pressure_fixed_20261105/summary.json)

## 최초 POC 결과 (2026-11-02)

25°C 공기를 1 m/s로 흘리고 바닥에 1.2 W를 가한 조건이다.

| 항목 | 계산값 |
|---|---:|
| 바닥판 평균온도 | 57.1057°C |
| 바닥판 최고온도 | 57.7900°C |
| 입출구 압력손실 | 0.500156 Pa |
| 해석 시간 | 246.15초, CPU 직렬 |
| 격자 | 26,400개, 1 mm 직교 셀 |
| 가열량과 유체 순 엔탈피 증가의 차이 | 0.1218% |

![실제 형상·온도·유속·수렴 기록](outputs/basic_fin_20261102/basic_fin_results.png)

- [결과 설명과 조건](docs/BASIC_FIN_RESULTS_KO.md)
- [원본 결과 JSON](outputs/basic_fin_20261102/summary.json)
- 실제 솔버 로그 (원본 PC 보관) `runs/basic_fin_20261102/logs/solver_attempt02.log`
- [완료 기록](runs/basic_fin_20261102/completed.json)
- [설치 기록](docs/OPENFOAM_SETUP_KO.md)

온도·압력손실은 마지막 200회 반복에서 기록 정밀도 내 변화가 없었다. 첫 실행의 동작 확인이며, 격자독립성이나 실험 정확도를 검증한 결과는 아니다. 당시 압력 선형해석의 엄격한 잔차 목표는 미달했다. 2026-11-05 후속 실행에서 위와 같이 수정·검증했으며 최초 기록은 보존한다.

## 새 실행

기존 결과를 덮어쓰지 않고 새 이름으로 실행한다. 2026-11-04부터 실행기는 프로젝트 전용 `.venv`의 Python과 고정된 후처리 패키지를 사용한다. 기본 `python`에는 NumPy가 없었으므로 이를 직접 실행 환경으로 사용하지 않는다. 전역 Python과 드라이버는 변경하지 않았다.

```powershell
Set-Location C:\26\EDO
.\scripts\run_basic_case.ps1 -RunName basic_fin_repeat
```

이 통합 스크립트는 환경 확인, 케이스 생성, 격자 생성/검사, 솔버, 후처리를 순서대로 호출한다. 단계별 상태와 실패 이유는 `runs/<실행이름>/pipeline.json`에 저장한다. 격자 검사는 솔버 실행 전에 통과해야 하며, 압력 잔차 경고는 결과 상태에 별도로 남긴다.

- [설치·설정·실행·실패 처리 안내](docs/PIPELINE_KO.md)
- [기본 실행 설정](configs/basic_fin.json)

기존 2026-11-02 원본 입력과 로그는 `runs/basic_fin_20261102`, 결과는 `outputs/basic_fin_20261102`에 보존했다.

설치만 확인:

```powershell
.\scripts\install_openfoam.ps1 -VerifyOnly
```

새 환경에서 설치하려면 `-VerifyOnly`를 빼고 실행한다. 설치본은 고정 SHA256으로 확인한다.

## 파이프라인 검증 (2026-11-04)

통합 명령으로 새 케이스를 생성해 해석·후처리까지 실제 완료했다. CPU 직렬 250.17초, 기본 검사 19/19개 통과이며 주요 결과는 기존 POC와 동일했다. 압력 잔차 목표 미달은 `completed_with_warnings`로 기록한다. 회귀검사 10개와 격자 전용 실행, 엄격 잔차 실패 처리도 확인했다.

- [실행 기록](runs/pipeline_verified_20261104_02/pipeline.json)
- [결과 및 검증 기록](outputs/pipeline_verified_20261104_02/pipeline_validation.json)

## 이번 작업 범위

- 한국어 POC 제안 PPT (11장) (원본 PC 보관) `outputs/heat_sink_poc_presentation_20261102/방열판_최적설계_POC_제안_완성.pptx`: 실제 1회 해석 결과, 핀 단면 모양·배치 설계 제안, 생성모델·대리모델·BO를 붙이는 반복 계획. 핀 개수는 미정이며 현재 최적화 실행은 0회다.

- 기존 공개 솔버 `chtMultiRegionSimpleFoam` 실행. 물리 솔버 소스 수정 없음.
- HeatGen 재현, 핀 형상·배치 생성모델, BO 최적화는 아직 실행하지 않았다. 2026-11-09 후속 요청으로 아래 높이맵 AE 학습을 완료했다. 제안의 핀 개수는 미정이다.
- 이전 TopoDiff 및 격자 작업은 활성 경로에서 제거했다. 복구용 보관본은 `.archive/legacy_topodiff_20261102/`이며 영구삭제는 하지 않았다. 이전 vendor 폴더의 일부는 보관본의 `vendor_remaining/`에 분리되어 있다.

## 높이맵 생성 및 CPU AE (2026-11-09)

0~1 연속 높이를 갖는 단일 채널 64×64 높이맵 12,000개를 생성하고 CPU 전용 환경에서 AE를 100 epoch 학습했다. 직선·곡선·분기·계단·연속 굴곡·혼합 형상을 포함한다. 잠재 표현은 128차원이며 시험 데이터 1,200개의 높이 MAE는 0.02049다. 학습·최종 평가 소요 시간은 211.43초다. 가는 가지와 날카로운 경계는 흐려지는 한계가 있다.

적용 시 0.05 미만 높이만 0으로 만드는 게이트를 제공한다. GPU는 사용하지 않았다.

- [설정·결과·재실행 안내](docs/HEIGHTMAP_AE_KO.md)
- [실제 복원 비교](outputs/heightmap_ae_20261109/reconstruction_examples.png)
- [평가 수치](outputs/heightmap_ae_20261109/metrics.json)

후속 요청으로 AE 출력 뒤 학습형 디블러링을 붙여 CPU로 60 epoch 추가 학습했다. 보정 후 높이와 경계가 원본에 가깝도록 공동 학습하며 잠재 차원은 128로 유지했다. 동일 시험 데이터에서 MAE 0.02049→0.01870, 점유 IoU 0.82875→0.85227이지만 RMSE는 0.06473→0.06822로 증가했다. 곡선 가장자리는 더 또렷해졌으나 가는 가지 소실은 남는다.

- [디블러링 전후 비교](outputs/heightmap_ae_deblur_20261109/comparison_all.png)
- [디블러링 평가 수치](outputs/heightmap_ae_deblur_20261109/metrics.json)
- [디블러링 포함 모델](runs/heightmap_ae_deblur_20261109/best.pt)

추가로 같은 초기 모델·구조·시드·학습 예산에서 마스크 BCE + soft Dice 손실을 더해 CPU 60 epoch 학습했다. IoU는 0.85227→0.85814로 소폭 높아졌으나 원본 영역 누락은 6.73%→7.31%로 증가했다. 높이 오차는 거의 같으며 가는 가지 보존 문제는 해결되지 않았다.

- [마스크 손실 비교 그림](outputs/heightmap_mask_loss_comparison_20261109/mask_all.png)
- [마스크 손실 비교 수치](outputs/heightmap_mask_loss_comparison_20261109/comparison_summary.json)

## 구조화된 형상 분포와 z–출력 쌍 (2026-11-09 후속)

무작위 조각 조합 대신 전체 방향·곡률·간격·높이 변화를 공유하는 6개 형상군으로 새 데이터 12,000개를 생성했다. 평행·곡선·분기 리브, 방사형 핀, 점진적으로 변형되는 핀 배열, 휘어진 격자를 포함한다. CPU로 기본 AE 100 epoch와 보정·마스크 학습 60 epoch를 완료했다.

128차원 z와 실제 디코더 출력 형상 12,000쌍을 저장했다. `z.npy[i]`와 `decoder_gated.npy[i]`가 대응하며, 원본 학습 형상 대신 실제 디코더 출력을 쌍으로 사용한다. 새 시험 데이터의 점유 IoU는 0.93395, 높이 MAE는 0.01266이다. 데이터 분포가 바뀌었으므로 이전 무작위 형상 실험과의 동일 시험 조건 비교는 아니다.

- [출력 형상 갤러리](outputs/heightmap_structured_20261109/pairs/decoded_gallery.png)
- [형상쌍 정의와 사용법](docs/HEIGHTMAP_STRUCTURED_KO.md)
- [z 배열](outputs/heightmap_structured_20261109/pairs/z.npy)
- 대응 형상 배열 (원본 PC 보관) `outputs/heightmap_structured_20261109/pairs/decoder_gated.npy`
- [모델·쌍·검사 명세](outputs/heightmap_structured_20261109/pairs/manifest.json)

## 디코더 형상의 OpenFOAM 연결 확인 (2026-11-09)

곡선 리브 pair #2110의 실제 디코더 높이맵을 20×20 mm, 최대 추가 높이 10 mm로 치수화해 기존 공랭 조건에서 계산했다. 평면 64×64 픽셀을 유지하고 높이는 0.5 mm로 격자화했다. 총 292,864셀, CPU 직렬 2,000회, 솔버 시간 1,098.29초다.

바닥 평균 52.1174°C, 최고 53.0338°C, 압력손실 0.984206 Pa. 압력 목표 2,000/2,000회와 기본 수치 검사 21/21을 통과했고, 실제 고체 셀의 높이도 저장한 격자 높이맵과 일치했다. 단, 같은 모서리 접촉 1개가 양쪽 영역의 경계 검사에서 보고돼 상태는 `completed_with_warnings`다. 단일 격자 연결 시험이며 격자독립성·최적화 성능 검증은 아니다.

- [조건·결과·재실행 방법](docs/HEIGHTMAP_OPENFOAM_KO.md)
- [실제 계산 그림](outputs/decoded_2110_cfd_20261109/heightmap_cfd_results.png)
- [결과 JSON](outputs/decoded_2110_cfd_20261109/summary.json)

## 형상 10개 · 1,000회 고정 · GP/BO 초기 점검 (2026-11-09)

6개 형상군의 서로 다른 디코더 출력 10개를 CPU에서 각 1,000회 계산했다. 최대 두 케이스씩 직렬 솔버로 실행했으며 배치 시간은 70.7분이다. 전부 설정된 절대 또는 상대 압력 기준과 온도·압력 안정성 기준을 통과했다. 다만 #4296과 #11389는 최종 절대 압력 잔차 1e-9에 미달했고, 모든 형상에 경계 모서리 접촉 부가 경고가 있다. 엄격한 절대 잔차 통과는 8/10개다.

최고온도는 41.76~67.80°C, 압력손실은 0.708~2.151 Pa다. 128차원 z GP의 한 개씩 제외한 온도 예측 RMSE는 8.32°C(평균 기준 8.89°C), 순위상관 0.006으로 온도 BO를 신뢰할 근거는 약하다. 물리 형상 특성 4개 GP의 압력 RMSE는 0.073 Pa로 더 뚜렷한 신호가 있다. GP 학습과 미계산 풀의 EI 후보 순위까지 만들었으며, 새 BO 후보의 CFD 개선 검증은 실행하지 않았다.

- [실제 결과·수렴 진단·GP 평가·재현 방법](docs/CFD10_1000_20261109_KO.md)
- [10개 형상과 실제 응답](outputs/cfd10_1000_20261109/shapes_with_results.png)
- [CFD 수치 표](outputs/cfd10_1000_20261109/cfd_results.csv)
- [GP 교차검증 그림](outputs/cfd10_1000_20261109/gp_leave_one_out.png)
- [GP 지표 및 BO 후보 안정성](outputs/cfd10_1000_20261109/pilot_analysis.json)
