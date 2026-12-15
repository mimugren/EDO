# 학습 결과 평가: 디코딩한 형상에서 특성을 직접 계산해 다섯 지표를 냄
import sys, json, numpy as np, feats25
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
kind, seed = sys.argv[1], int(sys.argv[2])
R = sys.argv[3] if len(sys.argv) > 3 else '../results25/train'
d = np.load('../data25/heightmaps.npz'); S = d['split']; A = d['A']; V = d['viol']
tr, te = S == 0, S == 2
sd = A[tr].std(0)
meta = json.load(open(f'{R}/meta.json')); T = np.array(meta['targets'])        # (7, 3)
r = np.load(f'{R}/{kind}_s{seed}.npz')

def attrs(Hq):
    out = np.full((len(Hq), 3), np.nan, np.float32); viol = np.zeros(len(Hq), np.int8)
    for i, hq in enumerate(Hq):
        h = hq.astype(np.float32) / 20.0
        viol[i] = feats25.violation(h)
        if (h > 0).sum() < 4:
            continue
        f = feats25.features(h)
        out[i] = [f[1] / f[0], f[2] / 200.0, f[3]]
    return out, viol

def rank(x): return np.argsort(np.argsort(x)).astype(float)
def spear(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return float(np.corrcoef(rank(x[m]), rank(y[m]))[0, 1]) if m.sum() > 2 else float('nan')

res = {}
# 0, 1. 복원: 높이 오차와 특성 보존
At = A[te]; Xte = d['H'][te]
Ar, Vr = attrs(r['recon_te'])
res['recon_height_mae_mm'] = float(np.abs(r['recon_te'].astype(float) - Xte).mean() * 0.5)
res['recon_attr_spearman'] = [spear(Ar[:, k], At[:, k]) for k in range(3)]

# 2~4. 조종 실험
names = ['assigned'] if kind == 'proposed' else ['best_dim', 'posthoc']
sidx = r['steer_idx']; A0 = A[sidx]
for nm in names:
    dec = r[f'steer_{nm}']                                   # (50, 3, 7, 64, 64)
    n, K, J = dec.shape[:3]
    Ad, _ = attrs(dec.reshape(-1, 64, 64)); Ad = Ad.reshape(n, K, J, 3)
    mono, own, other, err, err0 = [], [], [], [], []
    for k in range(3):
        mono.append(float(np.nanmean([spear(np.arange(J, dtype=float), Ad[i, k, :, k]) for i in range(n)])))
        rng_ = (np.nanmax(Ad[:, k], 1) - np.nanmin(Ad[:, k], 1)) / sd          # (50, 3) 각 특성의 변화폭 / 표준편차
        own.append(float(np.nanmean(rng_[:, k])))
        other.append(float(np.nanmean(np.delete(rng_, k, axis=1))))
        err.append(float(np.nanmedian(np.abs(Ad[:, k, :, k] - T[None, :, k]) / sd[k])))
        err0.append(float(np.median(np.abs(A0[:, None, k] - T[None, :, k]) / sd[k])))   # 움직이지 않았을 때
    res[nm] = dict(monotonic=mono, own_change_sd=own, other_change_sd=other, steer_err_sd=err, steer_err_nomove_sd=err0)
    # 5. 무작위 z: 좌표가 말하는 특성 vs 디코딩 형상의 실제 특성
    if nm == names[0]:
        Ap, Vp = attrs(r['prior_dec'])
        res['prior_empty_frac'] = float(np.isnan(Ap[:, 0]).mean())
    cons_rho, cons_err = [], []
    for k in range(3):
        cal = r[f'cal_{nm}_{k}']; slope, icpt = cal[-2], cal[-1]
        pred = slope * r[f'prior_coord_{nm}_{k}'] + icpt
        cons_rho.append(spear(pred, Ap[:, k]))
        cons_err.append(float(np.nanmedian(np.abs(pred - Ap[:, k]) / sd[k])))
    res[nm]['prior_consistency_spearman'] = cons_rho; res[nm]['prior_consistency_err_sd'] = cons_err

# 6. 제약: 시험 원본과 무작위 z 디코딩에서 위반 여부 예측
if kind == 'proposed':
    p_te, p_pr = r['cls_te'], r['cls_prior']
else:
    lr = LogisticRegression(max_iter=2000).fit(r['mu_tr'], V[tr])                 # 사후 분류기
    p_te, p_pr = lr.predict_proba(r['mu_te'])[:, 1], lr.predict_proba(r['prior_z'])[:, 1]
res['constraint_auroc_test'] = float(roc_auc_score(V[te], p_te))
res['constraint_auroc_prior'] = float(roc_auc_score(Vp, p_pr)) if 0 < Vp.mean() < 1 else float('nan')
res['prior_violation_rate'] = float(Vp.mean())
json.dump(res, open(f'{R}/eval_{kind}_s{seed}.json', 'w'), indent=1)
print(kind, seed, json.dumps(res)[:300])
