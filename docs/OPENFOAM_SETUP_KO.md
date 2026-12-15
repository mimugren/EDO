# OpenFOAM 설치 기록

2026-11-02에 `C:\26\EDO\.tools\OpenFOAM-v2606`에 공식 OpenCFD Windows MinGW 패키지를 설치했다. 현재는 CPU 직렬 실행을 사용한다. 기존 생성모델 학습이나 BO는 이번 설치에 포함하지 않는다.

## 확인한 버전

설치된 `chtMultiRegionSimpleFoam.exe -help`의 실제 출력은 다음과 같다.

```text
Using: OpenFOAM-v2606 (2606)
Build: 34e226dfe3-20211220
Arch:  LSB;label=32;scalar=64
```

위 Build 문자열은 바이너리가 출력한 값을 그대로 기록했다. 문자열의 날짜를 새 설치일이나 전체 소스의 최신 커밋 날짜로 해석하지 않는다.

- 솔버 실행 로그 (여기 PC에 보관) `runs/openfoam_install_20261102/solver_help.log`
- [실행 시각·종료 코드](../runs/openfoam_install_20261102/solver_help.log.json)
- [설치 출처·해시 기록](../runs/openfoam_install_20261102/install_manifest.json)

## 다운로드와 검증

- 공식 안내: [OpenFOAM Windows MinGW](https://www.openfoam.com/openfoam-mingw-cross-compilation)
- 공식 파일 링크: [OpenFOAM-v2606-windows-mingw.exe](https://dl.openfoam.com/source/latest/OpenFOAM-v2606-windows-mingw.exe)
- 실제 다운로드 경로: [SourceForge mirror](https://netix.dl.sourceforge.net/project/openfoam/v2606/OpenFOAM-v2606-windows-mingw.exe)
- 보관 파일: `C:\26\EDO\.tools\downloads\OpenFOAM-v2606-windows-mingw.exe`
- 파일 크기: **203,083,004 bytes**
- SHA256: `020321D58B42E1D2AD0B616CDDE17F92503608EDD902388FB8C73E94E9CB1E25`

이 SHA256은 위 공식 다운로드에서 받은 파일의 고정 검증값이다. 공급자가 별도로 발표한 서명값이라고 주장하지 않는다. 원래 측정 기록은 `.tools/downloads/installer_sha256.json`이다.

## 직렬 실행 설정

패키지의 기본 `libPstream.dll`은 MS-MPI를 요구했다. 전역 MPI를 설치하는 대신 패키지에 함께 들어 있는 **`libPstream.dll-dummy`를 `libPstream.dll`로 복사**해 직렬 실행을 사용했다. 원본 MPI 파일은 **`libPstream.dll-msmpi`로 보존**했다. 솔버 소스는 수정하지 않았다.

- 직렬 DLL SHA256: `5E9E24016DF0CA1DE1A2B8B78979E088CDA46406A2F084A0777C59778614605D`
- MPI 원본 SHA256: `310E14BEBB7A902976F49F794CEC12F79479B1039FEE2213A3F0B608FEF78811`

`scripts/openfoam.py`가 실행할 자식 프로세스에만 OpenFOAM 경로와 환경변수를 전달한다. 이 작업은 전역 PATH, Python 환경, 드라이버, WSL 설정을 바꾸지 않는다. 현재 설정에서 `-parallel`을 사용하지 않는다.

## 설치 재현

프로젝트 폴더에서 PowerShell로 실행한다.

```powershell
Set-Location C:\26\EDO
.\scripts\install_openfoam.ps1
```

설치가 이미 있으면 설치 프로그램을 다시 실행하지 않고 파일과 버전을 확인한다. 설치 파일의 크기와 SHA256이 다르면 중단하며, 불완전하거나 알 수 없는 기존 설치를 덮어쓰지 않는다. 새 설치는 프로젝트 내부 경로에 NSIS `/S /D=...` 옵션과 숨김 창으로 실행한다. 설치 확인 기록은 `runs/openfoam_install_<UTC시각>/`에 새로 저장한다.

이미 설치된 직렬 실행 환경만 확인하려면:

```powershell
.\scripts\install_openfoam.ps1 -VerifyOnly
```

2026-11-02에 위 스크립트의 `-VerifyOnly` 모드를 실제 실행해 통과했다. 설치 파일의 크기·SHA256, 직렬 DLL과 보존한 MPI 원본, 솔버 버전을 확인했고 솔버 도움말 호출은 종료 코드 0이었다. 기존 설치와 DLL은 그대로 유지됐다. [검증 실행 기록](../runs/openfoam_install_20261102T095205542Z/install_manifest.json)에 결과를 저장했다. 새 설치를 수행하는 분기는 다시 실행하지 않았다.

## 사용할 때 알아둘 점

이 Native MinGW 배포판은 동적 코드 컴파일을 지원하지 않는다. 따라서 케이스의 `#codeStream`, `#calc`, `codedFixedValue` 대신 Python에서 수치와 좌표를 먼저 계산해 입력 파일을 작성한다. 기본 계산에는 기존 `chtMultiRegionSimpleFoam`, `blockMesh`, `splitMeshRegions` 등의 실행 파일을 사용한다.

설치 확인만으로 물리 정확도가 검증되는 것은 아니다. 기본 방열판 해석의 격자·수렴·열수지·온도·압력손실은 별도 실행 기록에서 확인한다.
