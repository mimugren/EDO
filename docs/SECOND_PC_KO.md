# 여기 PC에서 지시하고 저기 PC에서 EDO 실험 재현하기

아래 절차는 이전 EDO 실험을 재현할 때만 사용한다. 빈 프로젝트로 시작할 때는 EDO 저장소 복제와 모델 설치를 생략한다.

여기 PC에서 Codex로 지시하고 결과를 확인한다. 모델 학습과 OpenFOAM 해석 프로세스는 **저기 PC**에서 실행하며 그 PC의 CPU와 RAM을 사용한다.

## 두 PC 연결하기

두 PC의 데스크톱 앱에서 같은 계정과 워크스페이스로 로그인한다. 저기 PC는 절전 상태로 들어가지 않도록 하고 앱과 인터넷 연결을 유지한다.

1. **저기 PC**의 PowerShell에서 `git clone https://github.com/mimugren/EDO.git`을 실행하고 Codex에서 복제한 `EDO` 폴더를 프로젝트로 연다. 이미 복제했다면 해당 폴더에서 `git pull --ff-only`로 갱신한다.
2. **저기 PC**에서 **Settings → Connections → Control this PC**를 열고 연결을 허용한다.
3. **여기 PC**에서 **Settings → Connections → Control other devices**를 열고 저기 PC를 추가한다. 앱의 기기 인증 절차를 완료한다.
4. **여기 PC**에서 아래 두 방법 중 용도에 맞게 실행 위치를 정한다. 기기 연결만으로 기존 대화의 실행 위치가 바뀌지는 않는다.

| 목적 | 여기 PC에서 할 일 |
| --- | --- |
| 설계 대화는 여기 PC에 두고 계산 작업만 보내기 | 연결된 **저기 PC의 EDO 프로젝트**에서 계산용 대화를 열어 작업을 지시한다. |
| 기존 대화의 맥락과 Git 상태까지 이어서 작업하기 | 두 기기에서 같은 Git 저장소의 최상위 폴더를 프로젝트로 등록한다. 응답이 끝난 뒤 기존 대화 하단에서 **실행 위치 → 저기 PC 이름 → Hand off**를 선택한다. 이 메뉴에서 `This computer`는 여기 PC를 가리킨다. |

기기와 계정에 따라 연결 메뉴가 다를 수 있다. [OpenAI 원격 연결 및 대화 인계 안내](https://learn.chatgpt.com/docs/remote-connections)

## 계산을 시작하기 전에 확인할 것

여기 PC에서 저기 PC를 선택한 대화에 아래 명령을 실행하도록 요청한다. 출력된 컴퓨터 이름이 **저기 PC의 이름**과 일치하는지 확인한다. GitHub 복제만으로는 실행 위치가 바뀌지 않는다.

```powershell
hostname
Get-Location
Get-CimInstance Win32_OperatingSystem |
    Select-Object @{Name='FreeRAM_GiB'; Expression={[math]::Round($_.FreePhysicalMemory * 1KB / 1GB, 1)}}
```

대화 인계로 별도 작업 폴더가 생길 수 있다. 아래 실행 환경은 **저기 PC에서 실제 명령이 실행되는 폴더**에 준비한다. 계산 결과는 해당 PC에 저장되며, 여기 PC에서 원격 대화로 확인할 수 있다.

## 현재 설계와 이전 실험

목표는 `z → 핀 구조 → 해석 가능한 형상 특징`이다. 기존 실험은 다음 학습 방식을 논의할 때 참고할 수 있다. 핀 수와 학습 목표, 특징을 학습에 어떻게 반영할지는 열려 있다.

| 살펴볼 내용 | 파일 |
| --- | --- |
| 기존 C3 모델과 입력 데이터 | [모델 설정](../VAE/share/results25/train_c3/meta.json) · [디코더를 쓰는 코드](../VAE/prepare_cfd_grid.py) · [높이맵 데이터](../VAE/share/data25/heightmaps.npz) |
| 형상에서 계산하는 값 | [부피, 표면적, 정면 투영 면적, 유로 폭 추정](../VAE/share/code25/feats25.py) |
| 생성 형상과 CFD 결과 | [잠재변수와 높이맵](../outputs/vae_grid_cfd_20261209/grid.npz) · [결과표](../outputs/vae_grid_cfd_20261209/results.csv) · [외부 기준 형상과의 비교](../outputs/vae_external_comparison64_20261209/results.csv) |
| 서버용 방열판 비교와 수치 검증 한계 | [실험 기록](GPU_SERVER_COOLER_BENCHMARK_KO.md) |

## 저기 PC의 Windows 실행 환경 준비

열람에는 설치가 필요 없다. 아래 명령은 필요한 환경만 골라 저기 PC의 저장소 루트에서 실행한다. 기존 환경의 Python 버전은 3.14.0이다. 이 프로젝트는 CPU용 환경을 사용한다.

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

저장소에는 소스, 설정, 테스트, 문서, 대표 모델과 선택한 결과가 들어 있다. 설치본, 가상환경, 대형 배열, 전체 격자 및 솔버 로그, 외부 논문과 원본 CAD는 여기 PC에 보관한다. 과거 계산 기록의 `C:\26\EDO`는 당시 경로다. 새 결과와 변경 사항은 필요한 파일을 골라 커밋하고 푸시하면 양쪽에서 같은 파일을 확인할 수 있다.
