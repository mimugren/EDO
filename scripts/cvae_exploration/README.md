# CPU cVAE 형상 생성 코드

이 코드는 2D 높이맵용 실험 준비물이다. 학습, 형상 생성, CFD, BO는 이 코드를 작성하면서 실행하지 않았다. 조건 `c`의 종류는 아직 정하지 않았으며 아래 값과 명령은 사용법을 설명하기 위한 예시다.

## 설계

- CPU 전용 cVAE가 숫자 조건 벡터 `c`와 잠재변수 `z`를 받아 0~1 범위의 단일 채널 높이맵을 출력한다.
- 선택적인 잠재공간 판별자는 인코더의 `z`와 표준정규분포를 구분한다. **높이맵이나 패치를 보고 기존 형상처럼 만들도록 판별하지 않는다.** 이 보조항이 형상 노이즈를 직접 감지하거나 줄여준다는 보장은 없다.
- 기본 adversarial 가중치 0.01은 출발 설정일 뿐, 효과가 검증된 값이 아니다. `--adv-weight 0`으로 끌 수 있다. KL 가중치도 별도로 지정한다. 두 정규화가 중복되어 유용한 변화를 억제할 수 있으므로 비교가 필요하다.
- 선택적 TV 항은 `--tv-weight`로 지정하며 기본값은 0이다. 값을 늘리면 얇은 핀과 홈이 사라질 수 있다. 작은 핀을 일률적으로 제거하는 규칙은 없다.
- 학습 완료 후 모델 체크포인트를 고정해 생성과 향후 BO에서 같은 좌표계를 쓴다. 이 폴더에는 BO 또는 OpenFOAM 실행 코드가 없다.

미관측 연속 조건이나 조건 조합에서 잘 생성되는지 검증되지 않았다. 학습하지 않은 새로운 범주 이름을 추가해 그 형상군을 생성할 수 있다는 뜻도 아니다. 입력한 조건이 실제 생성 형상에서 만족되는지 자동으로 보장하지 않는다.

## 파일

- `prepare_data.py`: 명시한 조건 벡터 또는 선택한 높이맵 특성으로 입력 NPZ 준비.
- `model.py`: cVAE와 잠재공간 판별자.
- `train.py`: CPU 학습, 데이터 분할, 학습 부분 기준 조건 정규화와 체크포인트 저장.
- `generate.py`: 저장된 모델로 높이맵 생성. 출력에 `c`, `z`와 체크포인트 해시를 보관.

입력 NPZ는 `maps` `(N,1,64,64)` 또는 `(N,64,64)`, 숫자 `conditions` `(N,C)`, 조건 이름 `condition_names`, `split` `(N,)`을 사용한다. 분할값은 0=학습, 1=검증, 2=시험이다. 기존 데이터의 조건·형상 순서는 사용자가 확인해야 한다. 외부에서 받은 조건 배열의 각 행은 같은 행의 형상에 대응해야 한다.

## 나중에 사용할 명령 예시

PowerShell에서 프로젝트 루트 `C:\26\EDO`를 기준으로 실행한다. 기존 `.venv-ae`의 CPU PyTorch와 NumPy를 사용한다. 아래 조건 파일은 **아직 존재한다고 가정하지 않으며**, `c`를 정한 뒤 각 형상에 맞게 준비해야 한다.

```powershell
.\.venv-ae\Scripts\python.exe scripts/cvae_exploration/prepare_data.py `
  --maps data/heightmaps_structured_20261109/heightmaps.npy `
  --conditions PATH/conditions.npy --condition-names condition_1,condition_2 `
  --splits data/heightmaps_structured_20261109/splits.npz `
  --output data/cvae_example.npz

.\.venv-ae\Scripts\python.exe scripts/cvae_exploration/train.py `
  --data data/cvae_example.npz --run runs/cvae_example `
  --threads 4 --adv-weight 0.01

.\.venv-ae\Scripts\python.exe scripts/cvae_exploration/generate.py `
  --checkpoint runs/cvae_example/best.pt --conditions 0.3 0.6 `
  --count 10 --seed 123 --output outputs/cvae_example/generated.npz
```

조건값 `0.3 0.6`은 의미 없는 예시이며 지정한 조건 정의와 학습 범위에 맞춰 바꿔야 한다. `--z-file`에 `(latent_dim,)` 또는 `(N,latent_dim)`의 `.npy`를 주면 지정 좌표를 사용한다. 그렇지 않으면 시드로 표준정규 `z`를 뽑는다. 생성 NPZ의 `maps`는 후처리하지 않은 연속 높이맵이다. CFD용 문턱값이나 높이 격자화는 적용하지 않는다.

생성 시 각 조건이 학습 최솟값~최댓값 밖이면 기록하고 경고한다. **각 값이 범위 안에 있어도 그 조건 조합이 학습 데이터에 있었다는 뜻은 아니다.** 범위 밖 값도 차단하지 않으며, 결과가 유효하다는 뜻도 아니다.

`prepare_data.py --features`로 `mean_height`, `max_height`, `occupied_fraction`을 명시적으로 선택할 수도 있다. 이들은 예시일 뿐 권장 조건으로 확정된 것이 아니다. `occupied_fraction`에는 `--threshold`가 필요하다. 선택한 특성은 원본 높이맵을 기준으로 계산하며, 추후 CFD용 격자화 이후의 실제 형상값과 다를 수 있다.
