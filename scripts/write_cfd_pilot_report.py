"""Render the completed pilot's actual results into a Korean audit report."""
import argparse
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',default='cfd10_1000_20261109');args=p.parse_args()
    out=ROOT/'outputs'/args.batch
    a=json.loads((out/'pilot_analysis.json').read_text(encoding='utf-8'))
    if a['batch_status']=='running':raise RuntimeError('Cannot publish a completed report from a running batch')
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    state=json.loads((out/'batch_status.json').read_text(encoding='utf-8'))
    rows=list(csv.DictReader((out/'cfd_results.csv').open(encoding='utf-8-sig')))
    from datetime import datetime
    elapsed=(datetime.fromisoformat(state['finished_utc'])-datetime.fromisoformat(state['started_utc'])).total_seconds()
    text=[f'# 형상 10개 · 1,000회 고정 CFD · 잠재 GP 초기 점검\n',
        f"실제 CFD 결과가 있는 형상은 {a['n_with_summary']}/10개이며, 수치·형상 검사 기준을 통과한 GP 입력은 {a['n_eligible']}개다. CPU에서 각 케이스를 직렬로, 최대 두 케이스씩 실행했다. 배치 전체 경과 시간은 {elapsed/60:.1f}분이다. 결과 기준일은 2026-11-09다.\n",
        '## 1. 형상과 계산 조건\n',
        '고정된 AE/보정 디코더의 실제 출력에 gate 0.05를 적용한 12,000개 z–형상 쌍에서 선택했다. 원본 학습 형상을 대신 넣지 않았다. 시험 분할의 각 형상군에서 잠재 중심에 가까운 형상을 먼저 고르고, 두 개를 고른 형상군에는 첫 형상과 잠재 거리가 큰 형상을 추가했다. 선택은 이번 CFD 결과를 보기 전에 고정했으며, 앞선 pair #2110은 포함하지 않았다.\n',
        '평행·곡선·분기 리브·격자는 각 2개, 방사형·핀 배열은 각 1개다. 10개 격자 형상의 해시는 모두 다르다. 쌍별 점유 마스크 IoU의 최소/중앙/최대는 '+ '/'.join(f'{v:.3f}' for v in a['diversity']['mask_iou_pairwise_min_median_max'])+'이다. 이는 선택된 열 개의 차이를 나타내며 전체 가능한 형상 공간을 포괄한다는 뜻은 아니다.\n',
        '각 형상의 평면은 20×20 mm, 64×64 픽셀이고 정규화 높이 1은 추가 높이 10 mm다. 실제 격자는 평면 0.3125 mm, 높이 0.5 mm이며 전체 292,864셀이다. 픽셀 아래 고체를 바닥판까지 채운다. 바닥판은 60×20×2 mm다.\n',
        '입구 25°C·1 m/s, 바닥 가열 1.2 W, 출구 101325 Pa, 알루미늄 k=205 W/(m·K), 정상 층류·중력 0·복사 없음·1차 upwind를 유지했다. 강제 공기 유동 조건이며 무풍 방열 시험이 아니다. 형상별 재료량은 다르다.\n',
        '외부 정상상태 반복은 **모두 1,000회 고정**이다. 압력 내부 반복 상한 1,000은 별도 설정이며, 압력 목표는 절대 1e-9 또는 상대 0.01이다. 미수렴 사례를 숨기기 위해 반복을 연장하지 않는다.\n',
        f'![형상 및 실제 결과]({(out/"shapes_with_results.png").as_posix()})\n',
        '## 2. 실제 CFD 결과와 수렴\n',
        '| pair | 형상군 | 핀 부피 mm³ | 최고온도 °C | 압력손실 Pa | 솔버 초 | GP 입력 | 경계 접촉 모서리 |',
        '|---|---|---:|---:|---:|---:|---|---:|']
    if a['models']:
        tm=a['models']['latent128__base_max_C']['metrics'];pm=a['models']['latent128__pressure_drop_Pa']['metrics']
        physical=a['models']['physical4__pressure_drop_Pa']['metrics']
        text.insert(2,f"**판단:** 형상과 CFD 응답의 다양성은 확인됐다. 현재 128차원 잠재 GP의 온도 LOO RMSE는 {tm['loo_rmse']:.2f}°C(평균 예측 {tm['fold_mean_rmse']:.2f}°C), 순위상관은 {tm['spearman']:.3f}으로 온도 순위를 신뢰할 근거는 약하다. 부피만 쓰는 선형 기준의 온도 RMSE {a['volume_only_linear_baseline']['base_max_C']['loo_rmse']:.2f}°C보다도 나쁘다. 반면 물리 형상 특성 4개를 쓰는 GP의 압력 RMSE는 {physical['loo_rmse']:.3f} Pa로 학습 가능한 응답 신호는 있다. 이번 결과는 현재 z/커널/10개 표본에서의 결과이며, AE 자체의 불가능성을 보인 것은 아니다.\n")
    for r in rows:
        def f(k,n=3):return f'{float(r[k]):.{n}f}' if r.get(k) else '—'
        text.append(f"| {r['pair_index']} | {r['family']} | {f('fin_volume_mm3',1)} | {f('base_max_C')} | {f('pressure_drop_Pa')} | {f('solver_elapsed_seconds',1)} | {'통과' if r['eligible']=='True' else '제외'} | {r.get('boundary_nonmanifold_edges','—')} |")
    text+=['\n기존 수치 검사 21개, 정확히 1,000회 도달, 실제 고체 셀에서 다시 만든 높이와 입력 높이의 일치, 마지막 200회 최고온도 범위 <0.01 K를 요구했다. 기존 검사에는 평균온도 범위 <0.01 K, 압력손실 범위 <0.001 Pa, 상대 질량불일치 <1e-4, 대류 엔탈피 열수지 차이 <2%, 모든 압력 선형해석의 목표 충족 등이 포함된다. 압력 내부 잔차만으로 전체 비선형 수렴을 판단하지 않는다.\n']
    failed=[r for r in rows if r['eligible']!='True']
    if failed:
        text+=['제외 원인:\n']+[f"- #{r['pair_index']}: {r['failure_reason']}" for r in failed]
    else:text+=['10개 모두 이번 수치 검사 기준을 통과했다.\n']
    absolute_misses=[r for r in rows if r.get('pressure_final_absolute_target_met')=='False']
    if absolute_misses:
        text+=['**절대 압력 잔차는 따로 확인해야 한다.** 위 통과 판정은 설정된 절대 기준 또는 상대 기준을 따른다. 다음 형상은 최종 절대 1e-9 기준에는 미달했다:\n']
        text += [f"- #{r['pair_index']}: 최종 절대 잔차 {float(r['pressure_last_residual']):.4g}, 마지막 200회 평균온도 범위 {float(r['temperature_mean_last200_span_K']):.6g} K, 압력손실 범위 {float(r['pressure_last200_span_Pa']):.6g} Pa. 상대 목표는 충족했지만 절대 잔차 통과로 표현하지 않는다." for r in absolute_misses]
        text+=['\n반복을 연장하지 않고 이 상태를 그대로 보존했다. 해당 형상을 제외한 잠재 GP의 별도 민감도 지표는 결과 JSON의 `strict_pressure_sensitivity`에 있다.\n']
        audit=json.loads((out/'convergence_audit.json').read_text(encoding='utf-8'))
        for d in audit:
            if d['pair_index'] in [int(r['pair_index']) for r in absolute_misses]:
                pr=d['pressure']
                text += [f"#{d['pair_index']}의 마지막 압력 초기 잔차는 {pr['last_initial_residual']:.4g}이며, 내부 {pr['last_inner_iterations']}회에서 최종/초기 잔차 비 {pr['last_final_residual']/pr['last_initial_residual']:.5f}로 상대 기준 0.01에 도달해 끝났다. 내부 상한 {pr['configured_max_iterations']}회에 걸린 실패는 아니다. 절대 목표가 남아 있다는 점과 온도/압력의 작은 잔여 변화를 함께 기록한다.\n"]
        strict=a['strict_pressure_sensitivity']
        if strict['models']:
            sm=strict['models']['base_max_C']
            text += [f"절대 압력 기준을 통과한 {strict['n']}개만 사용해도 온도 잠재 GP의 LOO RMSE는 {sm['loo_rmse']:.2f}°C(같은 부분집합 평균 예측 {sm['fold_mean_rmse']:.2f}°C), 순위상관 {sm['spearman']:.3f}이다. 온도 순위 예측이 약하다는 판단은 이 두 형상을 제외해도 남는다.\n"]
    text+=['경계 접촉 모서리는 `checkMesh`가 보고한 surface topology 부가 경고다. 같은 접촉이 유체·고체 양쪽에 나타나므로 위 표는 고체 측 개수를 한 번만 적었다. `Mesh OK` 및 수치 수렴과 별도로 남겨두었으며, 깨끗한 manifold 표면을 인증한 것은 아니다. 열수지 검사는 입출구 확산 열유속과 운동에너지를 포함하지 않는다.\n',
        f'![수렴 기록]({(out/"convergence_overview.png").as_posix()})\n',
        '## 3. GP 평가 방법\n',
        '주 모델은 128차원 z를 그대로 쓰는 등방성 Matérn-5/2 exact GP다. 입력은 CFD 라벨을 사용하지 않고 전체 고정 형상 풀의 평균·표준편차로 표준화한 뒤 √128로 나눴다. 표본 10개에서 차원마다 길이척도를 추정하지 않고 길이척도 하나를 쓴다. NumPy Cholesky로 구현했으며 scikit-learn을 실행한 결과가 아니다.\n',
        '길이척도 0.1~10의 로그 간격 17개, 신호 분산 {0.25,1,4}, nugget 분산 {1e-6,1e-4,1e-3,0.01,0.05,0.1,0.25} 중 주변우도가 최대인 설정을 선택했다. 각 leave-one-out 훈련에서 목표값 표준화와 이 선택을 다시 수행했다. 제외한 형상의 목표값은 학습에 들어가지 않는다. nugget은 이 작은 데이터에서 선택한 정규화/모델 오차 항이며 실험으로 측정한 불확실성이 아니다.\n',
        '각 형상을 한 번씩 제외하고 예측한다. 비교 기준은 같은 훈련 폴드의 목표값 평균과 입력 거리가 가장 가까운 형상의 결과다. `skill = 1 − GP의 LOO MSE / 훈련폴드 평균 예측의 MSE`이며 양수이면 평균보다 낫다. 학습 데이터 재현 정확도를 일반화 성능으로 보고하지 않는다.\n']
    comparison=out/'similar_volume_flow_comparison.json'
    if comparison.exists():
        d=json.loads(comparison.read_text(encoding='utf-8'))['results'];u,v=d
        text += [f"형상 차이에 따른 실제 응답 예: 곡선 리브 #{u['pair_index']}와 격자 #{v['pair_index']}는 핀 부피가 각각 {u['fin_volume_mm3']:.1f}, {v['fin_volume_mm3']:.1f} mm³이지만 최고온도는 {u['base_max_C']:.2f}, {v['base_max_C']:.2f}°C였다. z=4.25 mm 설계 영역의 유체 셀 중 유속 0.1 m/s 미만 비율은 각각 {u['fraction_fluid_cells_speed_below_0_1_m_s']:.1%}, {v['fraction_fluid_cells_speed_below_0_1_m_s']:.1%}다. 저장된 계산장에서 형상에 따른 유동 차이도 확인된다.\n",
            f'![비슷한 부피의 실제 유동 비교]({(out/"similar_volume_flow_comparison.png").as_posix()})\n']
    if a['models']:
        text += [f"진단용으로 잠재 PCA 4차원 GP와 물리 형상 특성 4개 GP도 평가했다. PCA 4차원은 라벨 없는 전체 풀 변동의 {a['preprocessing']['pca4_explained_variance']*100:.2f}%를 보존한다. 물리 특성은 핀 부피·유체접촉 면적·최대 높이·유동 방향 투영면적이다. 모든 입력 변환은 라벨 없는 고정 풀에서 정하며, 이 풀 내부의 미계산 형상 예측을 평가한다.\n",
            '| 목표 | 입력 | LOO RMSE | 평균 RMSE | 최근접 RMSE | 평균 대비 skill | 순위상관 | 95% 구간 포함률 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for key,v in a['models'].items():
            name,target=key.split('__');m=v['metrics'];rho=m['spearman']
            text.append(f"| {target} | {name} | {m['loo_rmse']:.4f} | {m['fold_mean_rmse']:.4f} | {m['nearest_neighbor_rmse']:.4f} | {m['skill_vs_fold_mean']:.3f} | {rho:.3f} | {m['nominal_95pct_coverage']:.0%} |" if rho is not None else f'| {target} | {name} | 순위상관 정의 불가 |')
        text += ['\n구간은 적합된 GP와 하이퍼파라미터에 조건부인 값이다. 표본 10개의 포함률은 보정된 불확실성에 대한 충분한 검증이 아니다. PCA/물리 특성 비교는 진단이며 독립 시험 세트에서 선택된 최종 모델이 아니다.\n',
            f'![한 개씩 제외한 GP 예측]({(out/"gp_leave_one_out.png").as_posix()})\n',
            '## 4. BO 후보를 고를 수 있는가\n',
            '실제 평가된 형상과 이전 pair #2110, 그와 격자 형상이 같은 후보를 제외한 고정 풀에서 온도 최소화 Expected Improvement(EI)를 계산했다. 압력 제한값은 지정되지 않았으므로 압력은 함께 예측해 기록하고 온도 EI 순위를 바꾸는 제약으로 사용하지 않았다. 연속 z 탐색이나 추가 CFD를 실행한 BO 검증은 아니다.\n',
            '| 입력 | 최대 EI °C | 전체 적합 top20과 LOO 재적합 top20 평균 겹침 | 후보 1순위 |',
            '|---|---:|---:|---:|']
        # Keep the volume-only diagnostic in its own paragraph after the BO table
        # so it does not interrupt a Markdown table.
        for name,v in a['bo'].items():text.append(f"| {name} | {v['max_EI_C']:.4f} | {v['top20_mean_overlap_with_loo_refits']:.1%} | {v['full_top20_pair_indices'][0]} |")
        raw=a['bo']['latent128']
        text += [f"\n현재 잠재 GP의 후보 풀 최소 예측 평균은 {raw['prediction_mean_range_C'][0]:.2f}°C로 관측 최저 {raw['observed_best_C']:.2f}°C보다 높다. 양의 EI는 예측 불확실성을 포함해 계산된 값이다. 후보 추천 계산은 가능하지만, 낮은 온도 순위 정확도를 고려하면 현재 모델에 의존해 유망 영역을 좁힐 근거는 약하다. 실제 새 후보의 CFD 개선은 확인하지 않았다.\n"]
        overlap=a['bo_cross_representation_top20_overlap']
        text += [f"128차원 GP의 상위 20개와 PCA4 GP의 상위 20개가 겹치는 비율은 {overlap['latent128__latent_pca4']:.0%}, 물리 특성 GP와의 겹침도 {overlap['latent128__physical4']:.0%}다. 추천 후보가 입력 표현에 크게 의존한다는 점도 함께 남긴다.\n"]
        vb=a['volume_only_linear_baseline']
        text += [f"\n추가로 핀 부피 하나만 쓰는 선형 회귀를 폴드마다 다시 적합했다. LOO RMSE는 최고온도 {vb['base_max_C']['loo_rmse']:.4f}°C, 압력손실 {vb['pressure_drop_Pa']['loo_rmse']:.4f} Pa다. 재료량만으로 설명되는 변화와 잠재 표현의 예측을 비교하는 단순 대조군이다.\n"]
        text += ['\n후보 순위는 모델이 제안한 다음 계산 대상이다. 예측 온도를 실제 개선으로 해석하지 않는다. LOO 오차와 후보 순위 민감도를 함께 보고 다음 CFD를 고를 근거가 있는지 판단한다.\n',
            f'![잠재 GP가 제안한 형상]({(out/"bo_latent_proposals.png").as_posix()})\n']
    text += ['## 5. 파일과 재현\n',
        f'- [원본 수치 표]({(out/"cfd_results.csv").as_posix()})',
        f'- [수렴 검사 상세]({(out/"convergence_audit.json").as_posix()})',
        f'- [GP 지표와 BO 순위 민감도]({(out/"pilot_analysis.json").as_posix()})',
        f'- [LOO 개별 예측]({(out/"gp_loo_predictions.csv").as_posix()})',
        f'- [BO 상위 후보 예측]({(out/"bo_top10_proposals.csv").as_posix()})',
        f'- [고정 선정 명세]({(out/"manifest.json").as_posix()})\n',
        '각 `runs/cfd10_1000_20261109_*`에는 입력·솔버 원본 로그·최종 장·입력 해시·실행 시 소스 사본이 있다. 각 `outputs/cfd10_1000_20261109_*`에는 형상 대조와 개별 수치/그림이 있다. GP 파일은 적합 입력·목표·Cholesky·계수·하이퍼파라미터를 저장한다. `gp_input_transform.npz`에 입력 변환을 저장한다.\n',
        '```powershell',
        '.venv/Scripts/python.exe scripts/prepare_cfd_pilot.py --batch cfd10_repeat',
        '.venv/Scripts/python.exe scripts/run_cfd_pilot.py --manifest outputs/cfd10_repeat/manifest.json',
        '.venv/Scripts/python.exe scripts/analyze_cfd_pilot.py --manifest outputs/cfd10_repeat/manifest.json',
        '.venv/Scripts/python.exe scripts/write_cfd_pilot_report.py --batch cfd10_repeat',
        '.venv/Scripts/python.exe -m unittest discover -s tests -v',
        '```\n',
        '새 배치 이름으로 다시 실행하며 기존 결과는 덮어쓰지 않는다. GP와 후처리만 재생성하려면 기존 명세를 대상으로 `analyze_cfd_pilot.py`부터 실행한다.\n',
        '방법 참고: [GP 주변우도와 예측](https://github.com/scikit-learn/scikit-learn/blob/main/doc/modules/gaussian_process.rst), [Matérn 커널 정의](https://sklearn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html), [EI 구현 참고](https://github.com/meta-pytorch/botorch/blob/main/botorch/acquisition/analytic.py). 실제 구현은 프로젝트의 `scripts/pilot_gp.py`다.']
    dest=ROOT/'docs'/f'{args.batch.upper()}_KO.md';dest.write_text('\n'.join(text),encoding='utf-8');print(dest)


if __name__=='__main__':main()
