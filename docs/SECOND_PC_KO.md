# 다른 PC에서 EDO 열기

GitHub에서 파일과 결과표를 바로 읽을 수 있다. 다른 PC에서 코드를 수정하거나 그 PC의 CPU와 RAM을 사용하려면 저장소를 복제하고 프로젝트 폴더를 연다.

## 작업 폴더와 대화 연결

1. 다른 PC의 PowerShell에서 원하는 상위 폴더로 이동한 뒤 `git clone https://github.com/mimugren/EDO.git`을 실행한다. 이미 복제한 폴더가 있으면 해당 폴더에서 `git pull --ff-only`로 갱신한다.
2. 다른 PC의 Codex에서 복제한 **EDO 폴더 자체**를 프로젝트로 연다. 기존 PC에서도 같은 저장소의 최상위 폴더를 프로젝트로 사용한다.
3. 기존 대화를 원격으로 보려면 두 PC에서 같은 계정과 워크스페이스로 로그인한다. 기존 PC의 **Settings → Connections → Control this PC**에서 연결을 허용하고 다른 PC의 **Control other devices**에서 기존 PC를 추가한다. 이때 명령은 기존 PC에서 실행된다. 기존 PC는 켜져 있고 온라인이어야 한다.
4. 실행 위치도 바꾸려면 두 PC를 연결하고, 기존 대화 하단의 실행 위치에서 목적지를 선택한 후 **Hand off**를 누른다. 다른 PC에서 원격 대화를 연 경우 목적지는 **This computer**다. 실행 중인 응답은 먼저 끝낸다. 기기나 계정에 따라 메뉴 제공 여부가 다르다. [OpenAI 기기 연결과 대화 인계 안내](https://learn.chatgpt.com/docs/remote-connections)

GitHub에는 커밋한 파일이 저장된다. Codex 대화 기록은 기기 연결을 통해 연다. 연결 메뉴가 보이지 않으면 복제한 폴더에서 새 대화를 열고 이 문서와 [README](../README.md)를 읽어 작업 맥락을 확인할 수 있다.

## 현재 설계와 이전 실험

목표는 `z → 핀 구조 → 해석 가능한 형상 특징`이다. 기존 실험은 다음 학습 방식을 논의할 때 참고할 수 있다. 핀 수와 학습 목표, 특징을 학습에 어떻게 반영할지는 열려 있다.

| 살펴볼 내용 | 파일 |
| --- | --- |
| 기존 C3 모델과 입력 데이터 | [모델 설정](../VAE/share/results25/train_c3/meta.json) · [디코더를 쓰는 코드](../VAE/prepare_cfd_grid.py) · [높이맵 데이터](../VAE/share/data25/heightmaps.npz) |
| 형상에서 계산하는 값 | [부피, 표면적, 정면 투영 면적, 유로 폭 추정](../VAE/share/code25/feats25.py) |
| 생성 형상과 CFD 결과 | [잠재변수와 높이맵](../outputs/vae_grid_cfd_20261209/grid.npz) · [결과표](../outputs/vae_grid_cfd_20261209/results.csv) · [외부 기준 형상과의 비교](../outputs/vae_external_comparison64_20261209/results.csv) |
| 서버용 방열판 비교와 수치 검증 한계 | [실험 기록](GPU_SERVER_COOLER_BENCHMARK_KO.md) |

## Windows에서 실행 환경 준비

열람에는 설치가 필요 없다. 아래 명령은 필요한 환경만 골라 저장소 루트에서 실행한다. 기존 환경의 Python 버전은 3.14.0이다. 새 PC에서는 CPU용 환경을 사용한다.

```powershell
# 형상 모델과 CPU용 PyTorch
.\scripts\setup_python_ae.ps1
# 특징 계산과 기존 평가 스크립트에 필요한 추가 패키지
.\.venv-ae\Scripts\python.exe -m pip install scipy scikit-image scikit-learn

# CFD를 준비할 때
.\scripts\setup_python.ps1
.\scripts\install_openfoam.ps1
.\scripts\install_openfoam.ps1 -VerifyOnly
```

기존 C3 모델을 읽을 때는 저장소에 포함된 `VAE/share/data25/heightmaps.npz`를 사용한다. [학습 코드](../VAE/share/code25/20_train.py)는 배열 `A`를 읽지만 [기존 데이터 생성 코드](../VAE/share/code25/10_make_data.py)만 다시 실행하면 이 배열이 빠진다. 실험을 추가할 때는 별도 출력 경로를 쓴다.

저장소에는 소스, 설정, 테스트, 문서, 대표 모델과 선택한 결과가 들어 있다. 설치본, 가상환경, 대형 배열, 전체 격자 및 솔버 로그, 외부 논문과 원본 CAD는 기존 PC에 보관한다. 과거 계산 기록의 `C:\26\EDO`는 당시 경로다. 새 결과와 변경 사항은 필요한 파일을 골라 커밋하고 푸시하면 다른 PC에서 받을 수 있다.
