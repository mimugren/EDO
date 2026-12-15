# 일반 VAE / 제안 VAE(축 지정 + 제약 분류기) 학습과 평가용 디코딩 저장
# 실행: python 20_train.py [--quick]   (--quick: 동작 확인용 짧은 실행)
import os, sys, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

QUICK = '--quick' in sys.argv
def _arg(name, default, cast):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
TAG = _arg('--tag', 'train', str)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = '../results25/quick' if QUICK else f'../results25/{TAG}'
os.makedirs(OUT, exist_ok=True)

# 사전에 고정한 설정 (CFD 결과나 평가 지표를 보고 바꾸지 않음)
CFG = dict(latent=_arg('--latent', 16, int), epochs=2 if QUICK else _arg('--epochs', 150, int), batch=128, lr=1e-3, beta=_arg('--beta', 1.0, float), warmup=20,
           gamma_grid=[10.0, 100.0, 1000.0], delta=10.0, seeds=[0] if QUICK else [0, 1, 2],
           n_steer=8 if QUICK else 50, n_prior=50 if QUICK else 1000,
           target_pct=[5, 20, 35, 50, 65, 80, 95])

d = np.load('../data25/heightmaps.npz')
X = d['H'].astype(np.float32) / 20.0
A = d['A'].astype(np.float32); V = d['viol'].astype(np.float32); S = d['split']
tr, va, te = (S == 0), (S == 1), (S == 2)
if QUICK:
    tr = tr & (np.arange(len(S)) < 512)

class VAE(nn.Module):
    def __init__(self, z):
        super().__init__()
        c = [1, 32, 64, 128, 256]
        self.enc = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.BatchNorm2d(c[i + 1]), nn.LeakyReLU(0.2))])
        self.mu = nn.Linear(256 * 16, z); self.lv = nn.Linear(256 * 16, z)
        self.fc = nn.Linear(z, 256 * 16)
        r = c[::-1]
        layers = []
        for i in range(4):
            layers += [nn.ConvTranspose2d(r[i], r[i + 1] if i < 3 else 32, 4, 2, 1)]
            if i < 3:
                layers += [nn.BatchNorm2d(r[i + 1]), nn.LeakyReLU(0.2)]
        layers += [nn.LeakyReLU(0.2), nn.Conv2d(32, 1, 3, 1, 1)]
        self.dec = nn.Sequential(*layers)
        self.cls = nn.Sequential(nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, 1))   # 제약 분류기
    def encode(self, x):
        h = self.enc(x).flatten(1); return self.mu(h), self.lv(h)
    def decode(self, z):
        return torch.sigmoid(self.dec(self.fc(z).view(-1, 256, 4, 4)))

def attr_loss(z, a, delta):
    # 같은 배치 안에서 z 좌표 차이의 부호가 특성 차이의 부호와 같아지도록 하는 손실 (attribute regularization)
    dz = z[:, None] - z[None, :]; da = a[:, None] - a[None, :]
    return (torch.tanh(delta * dz) - torch.sign(da)).abs().mean()

def train(kind, seed, gamma=0.0):
    torch.manual_seed(seed); np.random.seed(seed)
    m = VAE(CFG['latent']).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=CFG['lr'])
    xt = torch.tensor(X[tr])[:, None]; at = torch.tensor(A[tr]); vt = torch.tensor(V[tr])
    mu_a, sd_a = at.mean(0), at.std(0)
    log = []
    for ep in range(CFG['epochs']):
        m.train(); perm = torch.randperm(len(xt)); tot = {}
        beta = CFG['beta'] * min(1.0, (ep + 1) / CFG['warmup'])
        for i in range(0, len(xt), CFG['batch']):
            idx = perm[i:i + CFG['batch']]
            x = xt[idx].to(DEV); a = ((at[idx] - mu_a) / sd_a).to(DEV); v = vt[idx].to(DEV)
            mu, lv = m.encode(x); z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            xr = m.decode(z)
            rec = Fn.binary_cross_entropy(xr, x, reduction='sum') / len(x)
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            loss = rec + beta * kl
            parts = dict(rec=rec.item(), kl=kl.item())
            if kind == 'proposed':
                ar = sum(attr_loss(z[:, k], a[:, k], CFG['delta']) for k in range(3))
                cl = Fn.binary_cross_entropy_with_logits(m.cls(z).squeeze(1), v)
                loss = loss + gamma * ar + gamma * cl
                parts.update(attr=ar.item(), cls=cl.item())
            opt.zero_grad(); loss.backward(); opt.step()
            for k, val in parts.items():
                tot[k] = tot.get(k, 0) + val * len(x)
        log.append({k: v_ / len(xt) for k, v_ in tot.items()})
        if ep % 10 == 0 or ep == CFG['epochs'] - 1:
            print(kind, seed, 'ep', ep, {k: round(v_, 3) for k, v_ in log[-1].items()}, flush=True)
    return m, log

@torch.no_grad()
def enc_all(m, mask):
    m.eval(); out = []
    xs = torch.tensor(X[mask])[:, None]
    for i in range(0, len(xs), 512):
        out.append(m.encode(xs[i:i + 512].to(DEV))[0].cpu())
    return torch.cat(out).numpy()

@torch.no_grad()
def dec_np(m, z):
    m.eval(); out = []
    zt = torch.tensor(z, dtype=torch.float32)
    for i in range(0, len(zt), 512):
        out.append(m.decode(zt[i:i + 512].to(DEV)).cpu()[:, 0])
    h = torch.cat(out).numpy()
    h = np.round(h * 20); h[h < 1] = 0                  # 생성기와 같은 0.5 mm 단위로 맞춤
    return h.astype(np.uint8)

def rank(x):
    return np.argsort(np.argsort(x)).astype(np.float64)

def spearman(x, y):
    return np.corrcoef(rank(x), rank(y))[0, 1]

def axes_for(kind, mu_tr, a_tr):
    # 각 특성에 대응하는 잠재 방향 (단위벡터)과, 그 좌표 -> 특성값 선형 보정식
    ax = {}
    if kind == 'proposed':
        dirs = {'assigned': [np.eye(mu_tr.shape[1])[k] for k in range(3)]}
    else:
        used, best = set(), []
        for k in range(3):
            cs = [abs(spearman(mu_tr[:, j], a_tr[:, k])) if j not in used else -1 for j in range(mu_tr.shape[1])]
            j = int(np.argmax(cs)); used.add(j); best.append(np.eye(mu_tr.shape[1])[j])
        post = []
        Z = (mu_tr - mu_tr.mean(0))
        for k in range(3):
            w, *_ = np.linalg.lstsq(Z, a_tr[:, k] - a_tr[:, k].mean(), rcond=None)
            post.append(w / np.linalg.norm(w))
        dirs = {'best_dim': best, 'posthoc': post}
    for name, ds in dirs.items():
        cal = []
        for k, u in enumerate(ds):
            t = mu_tr @ u; slope, icpt = np.polyfit(t, a_tr[:, k], 1)
            cal.append((u, slope, icpt))
        ax[name] = cal
    return ax

@torch.no_grad()
def val_stats(m):
    m.eval(); xs = torch.tensor(X[va])[:, None].to(DEV)
    mu, _ = m.encode(xs); xr = m.decode(mu)
    rec = Fn.binary_cross_entropy(xr, xs, reduction='sum').item() / len(xs)
    mu = mu.cpu().numpy()
    rho = [spearman(mu[:, k], A[va][:, k]) for k in range(3)]
    return rec, rho

def select_gamma():
    # 사전 규칙: 검증 복원 오차가 일반 VAE의 1.1배 이하인 후보 중, 지정 좌표와 특성의 최소 순위상관이 가장 큰 값
    m, _ = train('plain', 0); rec0, _ = val_stats(m)
    rows = []
    for g in CFG['gamma_grid']:
        m, _ = train('proposed', 0, g); rec, rho = val_stats(m)
        rows.append(dict(gamma=g, val_rec=rec, val_rho=rho, ok=rec <= 1.1 * rec0))
        print('select gamma', g, 'val_rec %.1f (plain %.1f)' % (rec, rec0), 'rho', np.round(rho, 3), flush=True)
    ok = [r for r in rows if r['ok']] or rows
    best = max(ok, key=lambda r: min(r['val_rho']))
    json.dump(dict(plain_val_rec=rec0, rows=rows, chosen=best['gamma']), open(f'{OUT}/gamma_selection.json', 'w'), indent=1)
    return best['gamma']

def run():
    rng = np.random.default_rng(123)
    steer_idx = rng.choice(np.where(te)[0], CFG['n_steer'], replace=False)
    a_tr = A[tr]
    targets = np.percentile(a_tr, CFG['target_pct'], axis=0)          # (7, 3)
    zprior = rng.standard_normal((CFG['n_prior'], CFG['latent'])).astype(np.float32)
    meta = dict(cfg=CFG, steer_idx=steer_idx.tolist(), targets=targets.tolist(), device=DEV)
    json.dump(meta, open(f'{OUT}/meta.json', 'w'), indent=1)
    gamma = select_gamma()
    print('chosen gamma', gamma, flush=True)
    for kind in ['plain', 'proposed']:
        for seed in CFG['seeds']:
            t0 = time.time()
            m, log = train(kind, seed, gamma if kind == 'proposed' else 0.0)
            mu_tr, mu_va, mu_te = enc_all(m, tr), enc_all(m, va), enc_all(m, te)
            res = dict(mu_tr=mu_tr, mu_va=mu_va, mu_te=mu_te, recon_te=dec_np(m, mu_te),
                       prior_z=zprior, prior_dec=dec_np(m, zprior))
            if kind == 'proposed':
                with torch.no_grad():
                    res['cls_te'] = torch.sigmoid(m.cls(torch.tensor(mu_te).to(DEV))).cpu().numpy()[:, 0]
                    res['cls_prior'] = torch.sigmoid(m.cls(torch.tensor(zprior).to(DEV))).cpu().numpy()[:, 0]
            mu_s = enc_all(m, np.isin(np.arange(len(S)), steer_idx))
            sidx_sorted = np.sort(steer_idx)                                   # enc_all 은 인덱스 순서로 반환
            for name, cal in axes_for(kind, mu_tr, a_tr).items():
                dec = np.zeros((len(sidx_sorted), 3, len(CFG['target_pct']), 64, 64), np.uint8)
                coords = np.zeros((len(sidx_sorted), 3, len(CFG['target_pct'])), np.float32)
                for k, (u, slope, icpt) in enumerate(cal):
                    for j, tgt in enumerate(targets[:, k]):
                        t_goal = (tgt - icpt) / slope                          # 목표 특성값에 해당하는 좌표
                        z = mu_s + (t_goal - mu_s @ u)[:, None] * u[None, :]  # 그 방향으로만 이동
                        dec[:, k, j] = dec_np(m, z); coords[:, k, j] = t_goal
                    res[f'cal_{name}_{k}'] = np.concatenate([u, [slope, icpt]]).astype(np.float32)
                    res[f'prior_coord_{name}_{k}'] = (zprior @ u).astype(np.float32)
                res[f'steer_{name}'] = dec; res[f'steer_coord_{name}'] = coords
            res['steer_idx'] = sidx_sorted
            np.savez_compressed(f'{OUT}/{kind}_s{seed}.npz', **res)
            torch.save(m.state_dict(), f'{OUT}/{kind}_s{seed}.pt')
            json.dump(log, open(f'{OUT}/{kind}_s{seed}_log.json', 'w'))
            print(kind, seed, 'saved, sec %.1f' % (time.time() - t0), flush=True)

if __name__ == '__main__':
    print('device', DEV, 'train n', int(tr.sum()))
    run()
