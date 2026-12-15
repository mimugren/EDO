"""Frozen old-10 predictions and leakage-free matched-target comparison after DOE48."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(ROOT / '.tools/matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_cfd_pilot import collect, representations, plots, write_csv, TARGETS
from pilot_gp import fit, predict, loo, metadata, correlation, ranks
from run_pipeline import save, utc

OUT = ROOT / 'outputs/doe48_1000_20261110'
OLD = ROOT / 'outputs/cfd10_1000_20261109'


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {'n': len(y), 'rmse': float(np.sqrt(np.mean((y-p)**2))), 'mae': float(np.mean(abs(y-p))),
            'spearman': correlation(ranks(y), ranks(p)),
            'r2': float(1-np.mean((y-p)**2)/np.var(y)) if np.var(y) > 0 else None}


def freeze(manifest, reps, physical):
    path = OUT / 'frozen_old10_predictions.json'
    if path.exists():
        raise FileExistsError('Frozen predictions must not be overwritten')
    ids = np.array([r['pair_index'] for r in manifest['candidates'] if r['reused']])
    new = np.array([r['pair_index'] for r in manifest['candidates'] if not r['reused']])
    targets = {t: np.array([json.loads((ROOT/'outputs'/r['run_name']/'summary.json').read_text())[t]
                          for r in manifest['candidates'] if r['reused']]) for t in TARGETS}
    result = {'created_utc': utc(), 'training_pair_indices': ids.tolist(), 'prediction_pair_indices': new.tolist(),
              'scope': 'Computed before any new CFD; old ten labels only. Inputs transformed on frozen unlabeled candidate pool.', 'models': {}, 'volume_linear': {}}
    for name, xp in reps.items():
        for target, y in targets.items():
            model = fit(xp[ids], y)
            mean, std = predict(model, xp[new], observation_noise=True)
            result['models'][name+'__'+target] = {'prediction': mean.tolist(), 'std': std.tolist(), 'fit': metadata(model)}
    for target, y in targets.items():
        coef = np.polyfit(physical[ids, 0], y, 1)
        result['volume_linear'][target] = np.polyval(coef, physical[new, 0]).tolist()
    save(path, result)
    print('Old-10 predictions frozen for all 38 new cases', flush=True)


def analyze(manifest, reps, physical, prep):
    state = json.loads((OUT / 'batch_status.json').read_text())
    if state['status'] == 'running':
        raise RuntimeError('CFD batch still running')
    rows, histories = collect(manifest, OUT)
    eligible = [r for r in rows if r['eligible']]
    report = {'created_utc': utc(), 'n_total': 48, 'n_reused': 10, 'n_new': 38, 'n_with_summary': len(histories), 'n_eligible': len(eligible),
              'excluded': [{'pair_index': r['pair_index'], 'reason': r['failure_reason']} for r in rows if not r['eligible']],
              'iterations': 1000, 'cpu_only': True, 'preprocessing': prep, 'models': {}, 'matched_new_cases': {},
              'comparison_scope': 'Frozen old10 predictions vs expanded-data leave-one-out on identical eligible new cases. Each expanded fit excludes the evaluated case. This is a transductive fixed-pool comparison, not an independent external test or BO improvement.',
              'pressure_absolute_misses': [r['pair_index'] for r in eligible if not r['pressure_final_absolute_target_met']],
              'boundary_advisory_pair_indices': [r['pair_index'] for r in rows if r.get('boundary_nonmanifold_edges', 0)]}
    if len(eligible) < 5:
        save(OUT / 'doe_analysis.json', report)
        raise RuntimeError('Insufficient eligible CFD cases; failures retained')
    ids = np.array([r['pair_index'] for r in eligible])
    frozen = json.loads((OUT / 'frozen_old10_predictions.json').read_text())
    baseline = json.loads((OLD / 'pilot_analysis.json').read_text())
    new_lookup = {idx: i for i, idx in enumerate(frozen['prediction_pair_indices'])}
    new_mask = np.array([idx in new_lookup for idx in ids])
    matched = ids[new_mask]
    report['matched_new_pair_indices'] = matched.tolist()
    cv, cvrows = {}, []
    for name, xp in reps.items():
        for target in TARGETS:
            key = name+'__'+target
            y = np.array([r[target] for r in eligible])
            validation = loo(xp[ids], y)
            model = fit(xp[ids], y)
            report['models'][key] = {'metrics': validation['metrics'], 'old10_loo_metrics': baseline['models'][key]['metrics'], 'full_fit': metadata(model)}
            cv[name, target] = {**validation, 'actual': y, 'pair_indices': ids}
            np.savez(OUT / f'gp_{name}_{target}.npz', **{k:v for k,v in model.items() if isinstance(v, np.ndarray)}, **metadata(model), pair_indices=ids)
            old_prediction = np.array([frozen['models'][key]['prediction'][new_lookup[i]] for i in matched])
            new_prediction = validation['prediction'][new_mask]
            actual = y[new_mask]
            report['matched_new_cases'][key] = {'old10_frozen': scores(actual, old_prediction), 'expanded_loo': scores(actual, new_prediction)}
            report['matched_new_cases'][key]['rmse_change_fraction'] = float(1-np.sqrt(np.mean((actual-new_prediction)**2))/np.sqrt(np.mean((actual-old_prediction)**2)))
            for j, idx in enumerate(ids):
                cvrows.append({'representation': name, 'target': target, 'pair_index': int(idx), 'actual': float(y[j]),
                               'expanded_loo_prediction': float(validation['prediction'][j]), 'expanded_loo_std': float(validation['std'][j]),
                               'old10_frozen_prediction': frozen['models'][key]['prediction'][new_lookup[idx]] if idx in new_lookup else '',
                               'reused': idx not in new_lookup, 'fold_mean_prediction': float(validation['fold_mean'][j]),
                               'nearest_neighbor_prediction': float(validation['nearest'][j])})
            print(f"{key}: LOO RMSE={validation['metrics']['loo_rmse']:.4f}; matched RMSE change={report['matched_new_cases'][key]['rmse_change_fraction']:.1%}", flush=True)
    report['volume_only_linear_baseline'] = {}
    for target in TARGETS:
        y = np.array([r[target] for r in eligible]); v = physical[ids, 0]; pred = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            pred.append(float(np.polyval(np.polyfit(v[keep], y[keep], 1), v[i])))
        pred = np.array(pred)
        old_pred = np.array([frozen['volume_linear'][target][new_lookup[i]] for i in matched])
        report['volume_only_linear_baseline'][target] = {'expanded_loo': scores(y, pred), 'matched_old10': scores(y[new_mask], old_pred), 'matched_expanded_loo': scores(y[new_mask], pred[new_mask])}
    strict = np.array([r['pressure_final_absolute_target_met'] for r in eligible])
    report['strict_pressure_sensitivity'] = {'n': int(strict.sum()), 'models': {}}
    if 5 <= strict.sum() < len(ids):
        for target in TARGETS:
            y = np.array([r[target] for r in eligible])[strict]
            report['strict_pressure_sensitivity']['models'][target] = loo(reps['latent128'][ids[strict]], y)['metrics']
    write_csv(OUT / 'gp_loo_predictions.csv', cvrows)
    plots(OUT, manifest, rows, histories, cv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, target in zip(axes, TARGETS):
        d = cv['latent128', target]
        actual = d['actual'][new_mask]
        oldp = np.array([frozen['models']['latent128__'+target]['prediction'][new_lookup[i]] for i in matched])
        ax.scatter(actual, oldp, label='Train: original 10', alpha=.7)
        ax.scatter(actual, d['prediction'][new_mask], label='Train: expanded, target held out', alpha=.7)
        lim = [min(actual.min(), oldp.min(), d['prediction'][new_mask].min()), max(actual.max(), oldp.max(), d['prediction'][new_mask].max())]
        ax.plot(lim, lim, 'k--'); ax.set(xlabel='Actual CFD', ylabel='Prediction', title=target); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle('Same new CFD targets: frozen old-10 GP vs expanded leave-one-out GP')
    fig.savefig(OUT / 'gp_matched_comparison.png', dpi=150); plt.close(fig)
    prov = OUT / 'analysis_provenance'; prov.mkdir(exist_ok=True)
    report['source_sha256'] = {}
    for name in ('analyze_doe48.py', 'analyze_cfd_pilot.py', 'pilot_gp.py', 'prepare_doe48.py'):
        shutil.copyfile(ROOT / 'scripts' / name, prov / name)
        report['source_sha256'][name] = hashlib.sha256((prov / name).read_bytes()).hexdigest()
    report['frozen_prediction_sha256'] = hashlib.sha256((OUT/'frozen_old10_predictions.json').read_bytes()).hexdigest()
    save(OUT / 'doe_analysis.json', report)
    lines = ['# 48개 DOE / 1,000회 고정 CFD / GP 비교', '', f"CFD 요약 {len(histories)}/48개, GP 입력 적격 {len(eligible)}/48개. 기존 10개 유지, 추가 38개 실행. CPU만 사용.", '',
             '주 비교는 동일한 신규 형상에 대한 기존 10개 모델의 사전 고정 예측과 확장 데이터 LOO 예측이다. 확장 모델은 평가 대상의 라벨을 제외하고 나머지 적격 형상으로 학습했다. 전체 LOO와 기존 10개 LOO는 평가 형상 분포가 달라 별도로 기록한다.', '',
             '| 표현 / 목표 | 동일 신규 형상: 기존10 RMSE | 확장 LOO RMSE | 기존/확장 순위상관 |', '|---|---:|---:|---:|']
    for key, item in report['matched_new_cases'].items():
        a, b = item['old10_frozen'], item['expanded_loo']
        lines.append(f"| {key} | {a['rmse']:.4f} | {b['rmse']:.4f} | {a['spearman']} / {b['spearman']} |")
    lines += ['', '## 수렴 및 제한', '', f"GP 제외: {report['excluded']}", f"적격 형상 중 최종 절대 압력 잔차 1e-9 미충족: {report['pressure_absolute_misses']}",
              '적격 기준은 기존 절대 OR 상대 압력 기준과 열/질량수지, 온도/압력 안정성, 실제 격자 형상 일치를 유지했다. 절대 압력 잔차 별도 민감도 분석도 저장했다.',
              '반복을 연장하거나 미수렴 형상을 몰래 교체하지 않았다. 경계 비다양체 모서리 경고는 별도 기록한다. 격자 독립성이나 실험 검증, BO 개선을 입증하는 결과는 아니다.', '',
              f"전체 상세: `{OUT / 'doe_analysis.json'}`", '', '![동일 신규 형상 예측 비교](C:/26/EDO/outputs/doe48_1000_20261110/gp_matched_comparison.png)']
    (ROOT / 'docs/DOE48_1000_20261110_KO.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({'n_eligible': len(eligible), 'excluded': report['excluded'], 'matched': report['matched_new_cases']}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--freeze', action='store_true'); args = parser.parse_args()
    manifest = json.loads((OUT/'manifest.json').read_text())
    reps, physical, prep = representations(manifest, OUT)
    if args.freeze:
        freeze(manifest, reps, physical)
    else:
        analyze(manifest, reps, physical, prep)


if __name__ == '__main__':
    main()
