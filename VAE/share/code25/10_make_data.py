# 높이맵 6,000장 생성 + 특성 + 제약 라벨, 분할 4,800/600/600
import time, numpy as np, gen, feats25
t0 = time.time()
rng = np.random.default_rng(2026)
N = 6000
H = np.zeros((N, 64, 64), np.uint8); F = np.zeros((N, 4), np.float32)
V = np.zeros(N, np.int8); FAM = np.full((N, 2), -1, np.int8); NT = np.zeros(N, np.int16)
for i in range(N):
    h, fams, nt = gen.make(rng)
    H[i] = np.round(h * 20).astype(np.uint8)          # 0~20 정수 = 0.5 mm 단위 높이
    F[i] = feats25.features(h); V[i] = feats25.violation(h)
    FAM[i, :len(fams)] = fams; NT[i] = nt
split = np.zeros(N, np.int8); split[4800:5400] = 1; split[5400:] = 2   # 0 학습, 1 검증, 2 시험
np.savez_compressed('../data25/heightmaps.npz', H=H, F=F, viol=V, fam=FAM, n_thin_gen=NT, split=split,
                    feat_names=np.array(feats25.NAMES))
print('done sec %.1f' % (time.time() - t0))
