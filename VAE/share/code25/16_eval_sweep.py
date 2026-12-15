# 1단계 판정: 검증 복원 형상의 세 특성과 원본의 순위상관. 세 특성 모두 0.8 이상인 첫 설정을 선택
import sys, json, numpy as np, feats25
D = sys.argv[1] if len(sys.argv) > 1 else '../results25/recon_sweep'
d = np.load('../data25/heightmaps.npz'); A = d['A'][d['split'] == 1]
def attrs(Hq):
    out = np.full((len(Hq), 3), np.nan)
    for i, hq in enumerate(Hq):
        h = hq / 20.0
        if (h > 0).sum() >= 4:
            f = feats25.features(h); out[i] = [f[1] / f[0], f[2] / 200.0, f[3]]
    return out
rank = lambda x: np.argsort(np.argsort(x)).astype(float)
def spear(x, y):
    m = ~np.isnan(x); return float(np.corrcoef(rank(x[m]), rank(y[m]))[0, 1])
rows, chosen = [], None
for name in ['C1', 'C2', 'C3']:
    r = np.load(f'{D}/{name}.npz')['recon_va']; Ar = attrs(r)
    rho = [spear(Ar[:, k], A[:, k]) for k in range(3)]
    ok = min(rho) >= 0.8
    rows.append(dict(config=name, rho=rho, pass_=ok, height_mae_mm=float(np.abs(r.astype(float) - d['H'][d['split'] == 1]).mean() * 0.5)))
    print(name, 'rho [SV, frontal, width]', np.round(rho, 3), 'pass', ok, 'height MAE mm %.3f' % rows[-1]['height_mae_mm'])
    if ok and chosen is None:
        chosen = name
json.dump(dict(rows=rows, chosen=chosen), open(f'{D}/selection.json', 'w'), indent=1)
print('chosen', chosen)
