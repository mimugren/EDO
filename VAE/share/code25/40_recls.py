# 추가 실험: 디코딩 형상의 위반 여부를 라벨로 잠재 분류기 재학습 (VAE 고정)
import sys, json, time, numpy as np, torch, torch.nn as nn, importlib.util
kind, seed = sys.argv[1], int(sys.argv[2]); R = '../results25/train_c3'
sys.argv = [sys.argv[0], '--latent', '64']
spec = importlib.util.spec_from_file_location('tr', '20_train.py'); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
import feats25
torch.set_num_threads(4); t0 = time.time()
m = T.VAE(64); m.load_state_dict(torch.load(f'{R}/{kind}_s{seed}.pt', map_location='cpu')); m.eval()
rng = np.random.default_rng(1000 + seed); torch.manual_seed(1000 + seed)

@torch.no_grad()
def post_samples(mask, n):
    xs = torch.tensor(T.X[mask])[:, None]; mu, lv = [], []
    for i in range(0, len(xs), 512):
        a, b = m.encode(xs[i:i + 512]); mu.append(a); lv.append(b)
    mu, lv = torch.cat(mu), torch.cat(lv)
    idx = torch.tensor(rng.integers(0, len(mu), n))
    return (mu[idx] + torch.randn(n, 64) * (0.5 * lv[idx]).exp()).numpy()

def labels(z):
    H = T.dec_np(m, z)
    return np.array([feats25.violation(h / 20.0) for h in H], np.float32)

z_tr = np.concatenate([rng.standard_normal((10000, 64)).astype(np.float32), post_samples(T.tr, 10000)])
y_tr = labels(z_tr)
z_pr = rng.standard_normal((2000, 64)).astype(np.float32); y_pr = labels(z_pr)
mu_te = np.load(f'{R}/{kind}_s{seed}.npz')['mu_te']; y_te = labels(mu_te)

clf = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.Adam(clf.parameters(), lr=1e-3); lossf = nn.BCEWithLogitsLoss()
Zt, Yt = torch.tensor(z_tr), torch.tensor(y_tr)
for ep in range(30):
    perm = torch.randperm(len(Zt))
    for i in range(0, len(Zt), 256):
        b = perm[i:i + 256]; opt.zero_grad(); l = lossf(clf(Zt[b]).squeeze(1), Yt[b]); l.backward(); opt.step()

from sklearn.metrics import roc_auc_score
def auc(y, p): return float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float('nan')
with torch.no_grad():
    p_new_pr = torch.sigmoid(clf(torch.tensor(z_pr))).numpy()[:, 0]; p_new_te = torch.sigmoid(clf(torch.tensor(mu_te))).numpy()[:, 0]
    p_new_trn = torch.sigmoid(clf(Zt)).numpy()[:, 0]
res = dict(kind=kind, seed=seed, viol_rate_train=float(y_tr.mean()), viol_rate_prior=float(y_pr.mean()), viol_rate_dec_test=float(y_te.mean()),
           auc_new_train=auc(y_tr, p_new_trn), auc_new_prior=auc(y_pr, p_new_pr), auc_new_dec_test=auc(y_te, p_new_te))
# 참고: 기존 분류기 (제안 VAE는 학습 중 붙인 분류기, 일반 VAE는 원본 형상 라벨로 학습한 사후 로지스틱 회귀)
if kind == 'proposed':
    with torch.no_grad():
        old = lambda z: torch.sigmoid(m.cls(torch.tensor(z))).numpy()[:, 0]
        res['auc_old_prior'] = auc(y_pr, old(z_pr)); res['auc_old_dec_test'] = auc(y_te, old(mu_te))
else:
    from sklearn.linear_model import LogisticRegression
    r = np.load(f'{R}/{kind}_s{seed}.npz'); lr = LogisticRegression(max_iter=2000).fit(r['mu_tr'], T.V[T.tr])
    res['auc_old_prior'] = auc(y_pr, lr.predict_proba(z_pr)[:, 1]); res['auc_old_dec_test'] = auc(y_te, lr.predict_proba(mu_te)[:, 1])
res['sec'] = round(time.time() - t0, 1)
json.dump(res, open(f'{R}/recls_{kind}_s{seed}.json', 'w'), indent=1); print(json.dumps(res))
