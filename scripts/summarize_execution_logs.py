"""Snapshot CFD logs and write a short Korean execution report without changing run state."""
import csv
import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime,timezone,timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
KST=timezone(timedelta(hours=9))

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def kst(value):return datetime.fromisoformat(value).astimezone(KST).strftime('%Y-%m-%d %H:%M:%S') if value else '-'

def main():
    now=datetime.now(KST)
    folder=ROOT/'outputs'/('execution_logs_'+now.strftime('%Y%m%d_%H%M%S'))
    folder.mkdir()
    package=folder/'CFD_execution_logs';package.mkdir()
    captured=[]
    def copy(src):
        if not src.is_file():return
        rel=src.relative_to(ROOT);dest=package/'raw'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dest)
        captured.append({'path':dest.relative_to(package).as_posix(),'source':str(src),
            'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    doe=ROOT/'outputs/doe48_1000_20261110'
    manifest=read(doe/'manifest.json');analysis=read(doe/'doe_analysis.json')
    with (doe/'cfd_results.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    for n in ('manifest.json','workflow_status.json','batch_status.json','cfd_results.csv','convergence_audit.json','doe_analysis.json'):copy(doe/n)
    for row in manifest['candidates']:
        case=ROOT/'runs'/row['run_name'];result=ROOT/'outputs'/row['run_name']
        for n in ('pipeline.json','completed.json','metadata.json','config.json'):copy(case/n)
        for f in sorted((case/'logs').glob('*')):copy(f)
        for n in ('summary.json','convergence.csv','geometry_validation.json'):copy(result/n)
    current=ROOT/'outputs/heatgen_baselines_256_20261110'
    for n in ('workflow_status.json','manifest.json'):copy(current/n)
    baselines=[]
    for row in read(current/'manifest.json')['candidates']:
        case=ROOT/'runs'/row['run_name'];state=read(case/'pipeline.json') if (case/'pipeline.json').is_file() else {}
        for n in ('pipeline.json','metadata.json','config.json'):copy(case/n)
        for f in sorted((case/'logs').glob('*')):copy(f)
        log=case/'logs/solver.log';last_started=None;last_complete=None;mtime=None
        if log.is_file():
            text=log.read_text(encoding='utf-8',errors='replace')
            chunks=re.split(r'^Time = ([0-9.]+)\s*$',text,flags=re.M)
            for i in range(1,len(chunks),2):
                last_started=int(float(chunks[i]))
                if 'ExecutionTime =' in chunks[i+1]:last_complete=last_started
            mtime=datetime.fromtimestamp(log.stat().st_mtime,KST).isoformat()
        # Independently checked by read-only Win32_Process query at 2026-11-10 22:16 KST.
        status='interrupted_process_absent' if state.get('status')=='running' else ('not_started' if not state else state.get('status'))
        baselines.append({'label':row['label'],'run_name':row['run_name'],'audit_status':status,
            'recorded_pipeline_status':state.get('status','not_started'),'last_started_iteration':last_started,
            'last_fully_logged_iteration':last_complete,'solver_log_updated_kst':mtime,
            'started_kst':kst(state.get('started_utc')),'stages':state.get('stages',[]),
            'interruption_cause':'Not recorded; no final solver exit record' if log.is_file() else None})
    for name in ('basic_fin_20261102','pressure_fixed_20261105','decoded_2110_cfd_20261109','openfoam_install_20261110T071859562Z'):
        case=ROOT/'runs'/name;result=ROOT/'outputs'/name
        for n in ('pipeline.json','completed.json','install_manifest.json','solver_help.log','solver_help.log.json'):copy(case/n)
        for f in sorted((case/'logs').glob('*')):copy(f)
        for n in ('summary.json','convergence.csv','geometry_validation.json'):copy(result/n)
    copy(ROOT/'outputs/cfd_code_handoff_20261110/validation.json')
    snapshot={'captured_kst':now.isoformat(),'doe_total':48,'doe_eligible':42,'doe_excluded':analysis['excluded'],
        'baselines':baselines,'process_check':{'checked_kst':'2026-11-10 22:16','method':'Win32_Process: solver executable name OR batch PID 45176','matching_processes':0},
        'note':'Snapshot only. Original workflow state files were not changed. Intermediate baseline iterations are not final CFD performance.',
        'files':captured}
    (package/'snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
    seconds=[float(r['solver_elapsed_seconds']) for r in rows]
    workflow=read(doe/'workflow_status.json')
    lines=[f'CFD 실행 로그 요약 | {now:%Y-%m-%d %H:%M:%S} KST','',
        '1. 완료된 DOE 48건',
        '- 기존 10개 + 추가 38개. 모두 1,000회 종료, 42개 적격 / 6개 안정화 기준 미달.',
        f'- 추가 38개 워크플로: {kst(workflow["started_utc"])} ~ {kst(workflow["finished_utc"])} KST.',
        f'- 48건의 개별 솔버 시간: 최소 {min(seconds)/60:.1f}분 / 최대 {max(seconds)/60:.1f}분.',
        '- 기준 미달: 분기형 4860, 5962 / 방사형 6913, 6646, 6746, 6715.',
        '- 적격 판정은 압력 절대 OR 상대 잔차와 열·질량수지, 온도·압력 안정성, 형상 일치 기준이다.',
        f'- 적격 중 최종 절대 압력 잔차 1e-9 미충족 {len(analysis["pressure_absolute_misses"])}개. 모든 절대 잔차 통과라는 뜻은 아니다.',
        '', '2. 256×256 비교 계산 — 중간 중단 확인',
        '- 22:16 KST 실제 솔버 및 배치 PID 조회 결과 0개. 상태 파일의 running 표시는 갱신되지 않은 값이다.',
        '- 중단 원인은 로그에 남아 있지 않다. 재실행·복구는 이번 로그 정리에서 수행하지 않았다.']
    for r in baselines:
        if r['last_started_iteration'] is not None:
            lines.append(f"- {r['label']}: 반복 {r['last_started_iteration']} 진입, {r['last_fully_logged_iteration']}회까지 완료 로그. 마지막 기록 {kst(r['solver_log_updated_kst'])} KST. 최종 결과 없음.")
        else:lines.append(f"- {r['label']}: 미시작.")
    lines+=['','3. 배포한 CFD 코드 검증',
        '- 64/128/256 배열 입력, gate=0.05, 높이 반올림, 케이스 생성·셀 수 검사 통과.',
        '- 잘못된 입력 거부 및 Python 소스 컴파일 통과.',
        '- 배포 ZIP 자체에서는 새 솔버 계산을 실행하지 않았다. 위 DOE는 기존 파이프라인의 실제 실행 기록이다.',
        '', '4. 원본 로그 읽는 순서',
        '- raw/runs/<이름>/pipeline.json: 단계별 성공·실패·소요시간',
        '- raw/runs/<이름>/logs/checkMesh_*.log: 유체·고체 격자 검사',
        '- raw/runs/<이름>/logs/solver.log: 반복별 잔차와 실행 시간',
        '- raw/outputs/<이름>/summary.json: 물리 결과·검사 판정',
        '- raw/outputs/<이름>/convergence.csv: 반복별 온도·압력차',
        '- snapshot.json: 수집 시각·중단 상태·파일 SHA256. 원본 상태 파일은 수정하지 않음.',
        '', '5. DOE 48건별 결과', 'pair | 형상군 | 판정 | 솔버 분 | 최고온도 C | 압력차 Pa']
    for r in rows:
        status='적격' if r['eligible'].lower()=='true' else '안정화 미달'
        lines.append(f"{r['pair_index']} | {r['family']} | {status} | {float(r['solver_elapsed_seconds'])/60:.1f} | {float(r['base_max_C']):.3f} | {float(r['pressure_drop_Pa']):.4f}")
    report=package/'실행로그_요약.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    archive=folder/'CFD_execution_logs.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'report':str(report),'zip':str(archive),'zip_bytes':archive.stat().st_size,'raw_files':len(captured),'baselines':[{k:v for k,v in r.items() if k!='stages'} for r in baselines]},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
