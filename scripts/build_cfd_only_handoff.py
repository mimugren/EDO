"""Package only the existing CFD pipeline plus a single-heightmap entry point."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/cfd_code_handoff_20261110'
PACKAGE=OUT/'EDO_CFD'

ENTRY=r'''"""Run a single normalized heightmap with the existing OpenFOAM CHT pipeline."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
import run_heightmap_cfd as runner
from make_external_heightmap_case import load_config, generate

ROOT=Path(__file__).resolve().parents[1]

def validate_heightmap(array):
    a=np.asarray(array)
    if a.ndim==3 and a.shape[0]==1:a=a[0]
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or a.shape[0] not in (64,128,256):
        raise ValueError('Expected (R,R) or (1,R,R), R=64,128,256. Select one sample from a batch.')
    if not np.issubdtype(a.dtype,np.number) or np.iscomplexobj(a):
        raise ValueError('Expected real numeric heights')
    if not np.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise ValueError('Heights must be finite and within [0,1]; no per-sample normalization is applied')
    raw=a.astype(np.float32)
    gated=np.where(raw<0.05,0,raw).astype(np.float32)
    if not np.any(gated):raise ValueError('No fin remains after gate=0.05')
    return raw,gated

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heightmap',type=Path,required=True)
    parser.add_argument('--run-name',required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--mesh-only',action='store_true')
    mode.add_argument('--prepare-only',action='store_true',help='Validate array and save CFD input; do not invoke OpenFOAM')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_name):raise ValueError('Use letters, digits, underscore or hyphen in run name')
    for parent in ('inputs','runs','outputs'):
        if (ROOT/parent/args.run_name).exists():raise FileExistsError('Choose a new run name; existing files are preserved')
    source=args.heightmap.resolve()
    raw,gated=validate_heightmap(np.load(source,allow_pickle=False))
    for parent in ('inputs','runs','outputs'):(ROOT/parent).mkdir(exist_ok=True)
    folder=ROOT/'inputs'/args.run_name;folder.mkdir()
    np.save(folder/'raw.npy',raw);np.save(folder/'heightmap.npy',gated)
    c=json.loads((ROOT/'configs/heightmap_openfoam.json').read_text(encoding='utf-8'))
    c.pop('pairs');c.pop('pair_index')
    c.update(iterations=1000,step_timeout_seconds=86400,
        heightmap_npy=(folder/'heightmap.npy').relative_to(ROOT).as_posix(),
        heightmap_sha256=hashlib.sha256((folder/'heightmap.npy').read_bytes()).hexdigest(),
        source={'source_family':'user heightmap','source_row':0,
            'input_file':str(source),'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'gate':0.05,'scope':'User heightmap evaluated under the shared EDO air-CFD conditions',
            'volume_scope':'Fin volume follows the supplied heightmap; no fixed material constraint is applied'})
    config=folder/'config.json';config.write_text(json.dumps(c,indent=2),encoding='utf-8')
    print(json.dumps({'heightmap':str(folder/'heightmap.npy'),'config':str(config),'resolution':raw.shape[0],
        'height_mm':'10*H, then nearest 0.5 mm (half up)','iterations':1000}),flush=True)
    if args.prepare_only:return 0
    runner.load_config=load_config;runner.generate=generate
    sys.argv=[str(ROOT/'scripts/run_cfd.py'),'--config',str(config),'--run-name',args.run_name]
    if args.mesh_only:sys.argv.append('--mesh-only')
    return runner.main()

if __name__=='__main__':raise SystemExit(main())
'''

README=r'''# 높이맵 → OpenFOAM CFD

생성 모델이 아래 배열 하나를 출력하면 된다. **z는 CFD에 필요 없다.**

```text
H.npy (64×64 / 128×128 / 256×256)
       ↓ H < 0.05 → 0
높이 = 10 × H mm → 0.5 mm 단위 반올림
       ↓ 바닥부터 해당 높이까지 고체
OpenFOAM 격자 → 열·유동 해석 → 온도 / 압력차
```

## 입력

- `.npy`, 실수 배열 `(R,R)` 또는 `(1,R,R)`, 값은 **0~1**, NaN/Inf 불가.
- 행=y, 열=x, 공기는 **+x 방향**. 평면 전체가 **20×20 mm**다.
- `H=0`: 핀 없음. `H=0.5`: 5 mm 핀. `H=1`: 10 mm 핀. 바닥판은 코드가 추가한다.
- 높이맵은 바닥부터 찬 기둥의 집합이다. 오버행·수평 터널은 표현하지 않는다.
- 샘플마다 최대값을 1로 다시 맞추지 않는다. `(N,1,R,R)` 출력은 `batch[i]` 한 개씩 저장한다.

```python
import numpy as np
H = np.zeros((64, 64), dtype=np.float32)
H[8:12, 6:58] = 0.5   # +x 방향으로 긴 5 mm 핀
H[24:28, 6:58] = 0.8  # 8 mm 핀
np.save('my_shape.npy', H)
```

`examples/heightmap.npy`에는 바로 실행할 수 있는 4개 직선 핀 예제가 있다.

## 설치와 실행

Windows 64-bit, Python 3.14.0에서 사용한 코드다. 공백 없는 경로(예: `C:\EDO_CFD`)에 풀고 PowerShell에서 실행한다. GPU·WSL·MPI 설치는 필요 없다.

```powershell
cd C:\EDO_CFD
# 최초 한 번: Python 패키지와 공식 OpenFOAM v2606 설치 (인터넷 필요)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_python.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/install_openfoam.ps1

# 입력 확인만 — OpenFOAM 없이도 실행 가능
.\.venv\Scripts\python.exe scripts/run_cfd.py --heightmap examples/heightmap.npy --run-name input_check --prepare-only

# 격자 생성·검사까지만
.\.venv\Scripts\python.exe scripts/run_cfd.py --heightmap examples/heightmap.npy --run-name mesh_check --mesh-only

# 실제 CFD — 1,000회 고정
.\.venv\Scripts\python.exe scripts/run_cfd.py --heightmap examples/heightmap.npy --run-name cfd_001
```

재실행할 때는 `--run-name`을 바꾼다. `python`이 다른 버전이면 `setup_python.ps1 -Python '설치한 python.exe의 전체 경로'`로 지정한다. 설치 스크립트는 프로젝트 내부 `.tools/OpenFOAM-v2606`만 사용하며 설치 파일 해시와 CPU 직렬 DLL을 확인한다. 기존 직렬 설치 확인은 `install_openfoam.ps1 -VerifyOnly`다.

## 결과와 코드 위치

| 파일 | 내용 |
|---|---|
| `inputs/<이름>/heightmap.npy` | gate 적용 후 입력 |
| `runs/<이름>/meshed_height_mm.npy` | 실제 CFD에 반영한 높이 |
| `runs/<이름>/pipeline.json`, `logs/solver.log` | 실행 상태·실패 원인·잔차 |
| `outputs/<이름>/summary.json` | 바닥 최고·평균온도, 압력차, 열·질량수지, 검사 결과 |
| `outputs/<이름>/geometry_validation.json` | 실제 고체 격자와 입력 높이 일치 검사 |
| `outputs/<이름>/convergence.csv` | 반복별 온도·압력차 |
| `scripts/run_cfd.py` | **입력 규격·gate를 볼 코드** |
| `scripts/make_external_heightmap_case.py` | **높이맵을 CFD 입력으로 변환하는 코드** |
| `scripts/make_heightmap_case.py` | 격자·영역 배정·높이 반올림 |
| `scripts/make_basic_case.py` | 재료·경계조건·솔버 설정 |

고정 조건: 공기 25°C / 입구 1 m/s, 바닥 가열 1.2 W, 알루미늄 k=205 W/(m·K), 공통 바닥판 60×20×2 mm, 정상·층류 CHT, CPU 직렬. 1,000회 종료가 수렴을 보장하지는 않는다. 작은 틈·얇은 핀의 격자 품질은 `--mesh-only`로 확인한다. 현재 제공 체크포인트나 생성 모델은 없으며 **CFD 코드와 예제 입력만** 포함했다.

설치 출처: [OpenCFD Windows 안내](https://www.openfoam.com/openfoam-mingw-cross-compilation), [고정 v2606 설치 파일](https://netix.dl.sourceforge.net/project/openfoam/v2606/OpenFOAM-v2606-windows-mingw.exe). 설치 파일 SHA256은 `install_openfoam.ps1`에 고정돼 있다. OpenFOAM 솔버 소스는 수정하지 않았다.
'''

def main():
    PACKAGE.mkdir(parents=True,exist_ok=False)
    scripts=['run_heightmap_cfd.py','run_external_heightmap_cfd.py','make_external_heightmap_case.py',
        'make_heightmap_case.py','make_basic_case.py','run_pipeline.py','openfoam.py',
        'summarize_basic_case.py','plot_heightmap_case.py','install_openfoam.ps1','setup_python.ps1']
    (PACKAGE/'scripts').mkdir();(PACKAGE/'configs').mkdir();(PACKAGE/'examples').mkdir()
    for name in scripts:shutil.copy2(ROOT/'scripts'/name,PACKAGE/'scripts'/name)
    for name in ('heightmap_openfoam.json','basic_fin.json'):shutil.copy2(ROOT/'configs'/name,PACKAGE/'configs'/name)
    for name in ('requirements.txt','requirements.lock.txt'):shutil.copy2(ROOT/name,PACKAGE/name)
    (PACKAGE/'scripts/run_cfd.py').write_text(ENTRY,encoding='utf-8')
    (PACKAGE/'README_KO.md').write_text(README,encoding='utf-8')
    h=np.zeros((64,64),dtype=np.float32)
    for y,v in ((8,.5),(22,.6),(36,.7),(50,.8)):h[y:y+4,6:58]=v
    np.save(PACKAGE/'examples/heightmap.npy',h)
    print(PACKAGE)

if __name__=='__main__':main()
