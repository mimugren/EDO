# OpenFOAM 실행 파이프라인

2026-11-04에 기본 1핀 케이스의 실행 경로를 정리했다. 형상·재료·경계조건은 기존 POC와 같으며, CPU 직렬 실행이다. 이 문서는 실행 자동화와 검증 범위를 설명한다.

## 준비와 실행

현재 PC에는 프로젝트 전용 `.venv`와 OpenFOAM이 준비되어 있다. 프로젝트 밖의 Python·PATH·드라이버는 수정하지 않는다.

```powershell
Set-Location C:\26\EDO
.\scripts\run_basic_case.ps1 -RunName basic_fin_repeat_01
```

매번 새로운 RunName을 사용한다. 이름을 생략하면 UTC 시각으로 생성한다. 기존 실행 또는 결과 폴더가 있으면 실행을 거부한다. 중단된 계산의 자동 재시작은 지원하지 않으며, 로그를 확인하고 새 이름으로 다시 실행한다.

새 환경에서 준비할 때:

```powershell
Set-Location C:\26\EDO
.\scripts\setup_python.ps1
.\scripts\install_openfoam.ps1
```

Python 환경은 이 PC의 Python 3.14.0에서 확인했다. `requirements.txt`는 직접 의존성, `requirements.lock.txt`는 실제 설치된 전체 패키지의 고정 버전이다. 설치 시 다운로드가 필요할 수 있다. Python이나 OpenFOAM을 전역 설치하지 않는다. 설치 스크립트의 신규 OpenFOAM 설치 분기는 이번에 재실행하지 않았다.

격자만 확인하려면:

```powershell
.\scripts\run_basic_case.ps1 -RunName mesh_check_01 -MeshOnly
```

## 실행 단계와 기록

`run_basic_case.ps1`은 `.venv\Scripts\python.exe`로 `run_pipeline.py`를 실행한다.

1. Python 의존성, 필요한 OpenFOAM 실행 파일, 고정 설치 정보와 직렬 DLL을 확인한다.
2. 설정을 저장하고 입력 파일을 생성한다. 사용한 스크립트와 패키지 목록을 보관한다.
3. `blockMesh` → `splitMeshRegions -cellZones -overwrite`를 실행한다.
4. 유체·고체 각각 `checkMesh`를 실행한다. 종료 코드뿐 아니라 `Mesh OK.`와 예상 셀 수도 확인한다. 실패하면 솔버를 실행하지 않는다.
5. `chtMultiRegionSimpleFoam`을 CPU 직렬로 실행한다.
6. `postProcess`로 두 영역의 셀 중심을 저장한다.
7. 온도·압력손실·질량수지·대류 엔탈피 차이·마지막 200회 안정성·압력 선형해석 잔차를 검사하고 JSON, CSV, 그림을 저장한다.

각 실행 폴더 `runs/<이름>/`에는 다음 기록이 있다.

- `pipeline.json`: 단계별 상태·시작/종료 시각·실패 원인·실행 환경·실행 파일 해시. 진행 상태를 확인할 첫 파일이다.
- `config.json`, `metadata.json`: 실제 실행 설정과 물리 조건.
- `generated_input_hashes.json`: 격자 생성 전에 기록한 원본 입력 SHA256.
- `provenance/`: 실행 당시 스크립트와 의존성 파일 사본.
- `logs/`: 단계별 stdout/stderr와 명령·종료 코드·실행 시간 JSON. 시간 초과는 124로 기록한다.
- `completed.json`: 후처리까지 도달한 계산의 검증 상태. 이 파일만으로 모든 잔차가 수렴했다고 판단하지 않는다.

`outputs/<이름>/`에는 `summary.json`, `convergence.csv`, `input_hashes.json`, `basic_fin_results.png`가 생성된다. 결과의 입력 해시는 격자 분리 후의 실제 케이스를 대상으로 한다. 실패 시 생성된 일부 파일도 보존한다.

## 설정

기본값은 `configs/basic_fin.json`에 있다. 다른 설정 파일은 `-Config <경로>`로 지정한다. 알 수 없는 설정 키는 오류로 처리한다.

| 설정 | 기본값 | 의미 |
|---|---:|---|
| schema_version | 1 | 설정 형식 |
| refine | 1 | 1: 1 mm, 26,400셀 / 2: 0.5 mm, 211,200셀 |
| iterations | 2000 | 정상상태 반복 수. 300 이상인 100의 배수 |
| step_timeout_seconds | 3600 | 각 외부 실행 단계의 제한 시간(초) |
| require_pressure_target | true | 모든 압력 선형해석이 절대 또는 상대 목표를 만족해야 통과 |

격자 크기를 변경할 수 있다는 것과 격자독립성이 검증됐다는 것은 다르다. 이 설정은 기본 형상의 격자·반복 제어용이다. 임의 핀 단면·배치 생성, 형상 최적화, 생성모델과 BO는 포함하지 않는다.

## 판정

- `completed`: 현재 기본 검사 통과, 압력 경고 없음.
- `completed_with_warnings`: 엄격 검사를 명시적으로 끈 경우 기본 검사 통과 및 압력 잔차 경고 존재. 종료 코드는 0이지만 경고를 검토해야 한다. 현재 기본값은 엄격 검사 true다.
- `requires_review`: 후처리 검사 미달. 후처리 종료 코드 1, 파이프라인은 `failed`로 기록한다.
- `failed`: 실행 실패·시간 초과·검증 실패. 해당 단계 로그를 확인한다.
- `mesh_ready_not_simulated`: 격자 검사까지만 완료. 물리 결과가 아니다.

기본 검사는 솔버 정상 종료 및 마지막 반복 도달, 모든 기록의 유한값과 시간 정합성, 충분한 200회 기록, 유입·유출 방향, 양의 압력손실, 입구보다 높은 바닥온도, 상대 질량불일치 0.01% 미만, 입력열 대비 대류 엔탈피 차이 2% 미만, 마지막 200회 바닥 평균온도 범위 0.01 K 미만과 압력손실 범위 0.001 Pa 미만, 두 격자 및 온도장·유속·압력 유한값을 확인한다. 기준은 이 기본 케이스의 동작 확인용이며 보편적인 설계 인증 기준이 아니다.

압력 선형해석의 `tolerance`, `relTol`, `maxIter`는 실제 `fvSolution`에서 읽는다. 최종 잔차가 절대 목표 또는 초기 잔차 대비 상대 목표를 만족하는지 판정한다. 이전 반복의 목표 미달 횟수도 기록하며, 현재 기본 엄격 검사는 한 번이라도 목표를 놓치면 실패 처리한다. 이는 [OpenCFD의 선형 솔버 제어 설명](https://www.openfoam.com/documentation/user-guide/6-solving/6.3-solution-and-algorithm-control)을 따른다. 전체 비선형 수렴 또는 모든 방정식의 잔차 목표 통과를 의미하지 않는다.

대류 엔탈피 검사는 입출구 확산 열유속과 운동에너지 항을 포함하지 않는다. 단일 격자·1차 upwind POC의 실행 안정성과 보존량 점검이며, 실험 검증이나 형상 최적화 결과가 아니다.

## 자동 회귀검사

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

잘못된 설정, 저장되지 않는 종료 반복, 격자 검사 실패 및 셀 수 불일치, 압력 절대/상대 목표 판정, 잔차 누락, 시간 초과 기록, 기존 로그 보호, 병렬 실행 거부를 검사한다. 물리 정확성 검증을 대체하지 않는다.

## 2026-11-04 실제 검증 결과

전체 실행 `pipeline_verified_20261104_02`는 10개 실행 단계를 완료했다. 26,400셀·2,000회 CPU 직렬 솔버 실행은 250.17초였고 기본 검사 19/19개를 통과했다. 바닥 평균 57.1057°C, 최고 57.7900°C, 압력손실 0.500156 Pa이며 주요 지표는 기존 2026-11-02 결과와 저장 정밀도에서 동일했다. 생성 입력 21개도 기존 케이스와 SHA256이 같았다.

마지막 압력 잔차는 2.22725e-9로 절대 목표 1e-9 및 상대 감소 목표에 미달하고 내부 반복 상한 100회에 도달했다. 따라서 최종 상태는 `completed_with_warnings`다. 수치 설정을 느슨하게 바꿔 통과시키지 않았다.

- [전체 실행 기록](../runs/pipeline_verified_20261104_02/pipeline.json)
- [실제 결과](../outputs/pipeline_verified_20261104_02/summary.json)
- [검증 및 기존 결과 비교](../outputs/pipeline_verified_20261104_02/pipeline_validation.json)
- [결과 그림](../outputs/pipeline_verified_20261104_02/basic_fin_results.png)

회귀검사 10개, 패키지 의존성 검사, PowerShell 구문검사를 통과했다. `setup_python.ps1`의 기존 환경 확인 경로와 `-MeshOnly` 모드도 실제 실행했다. 기존 실행 이름 재사용은 거부됐다. 기존 결과를 복사한 별도 검사 케이스에서 `--require-pressure-target`을 켜면 유일한 미달 항목인 마지막 압력 잔차 때문에 종료 코드 1과 `requires_review`가 기록됨을 확인했다. 이 복사본은 새 물리 해석이 아니다.

첫 통합 시도는 Windows PowerShell 하위 프로세스에서 `Get-FileHash`를 찾지 못해 사전 검사에서 중단됐다. 실행기가 설치된 `pwsh`를 우선 사용하도록 수정한 뒤 새 이름으로 전체 재실행했다. 실패 기록 `runs/pipeline_verified_20261104`도 보존했다.

## 2026-11-05 압력 수렴 수정

기본 압력 방법을 `PCG + DIC preconditioner`로 변경했다. 허용오차와 내부 반복 상한은 유지했다. 새 전체 실행 `pressure_fixed_20261105`에서 압력 2,000회 모두 목표 충족, 검사 21/21 통과, 경고 없는 `completed`를 확인했다. 마지막 압력 잔차 4.16070e-10, CPU 솔버 시간 62.36초다. [원인 진단·변경·전체 검증 기록](../docs/PRESSURE_CONVERGENCE_FIX_KO.md)을 참고한다. 위 2026-11-04 결과는 수정 전 기록으로 보존한다.
