# 1단계: 일반 VAE 복원 설정 선택용. 검증 데이터 복원 결과만 저장 (특성 계산은 별도)
import sys, json, os, numpy as np, torch
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a == '--quick']
import importlib.util
spec = importlib.util.spec_from_file_location('tr', '20_train.py'); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
OUT = '../results25/quick_sweep' if T.QUICK else '../results25/recon_sweep'
os.makedirs(OUT, exist_ok=True)
CONFIGS = [('C1', 32, 300, 1.0), ('C2', 32, 300, 0.25), ('C3', 64, 300, 0.25)]
for name, z, ep, beta in CONFIGS:
    T.CFG.update(latent=z, epochs=2 if T.QUICK else ep, beta=beta)
    m, log = T.train('plain', 0)
    mu_va = T.enc_all(m, T.va)
    np.savez_compressed(f'{OUT}/{name}.npz', recon_va=T.dec_np(m, mu_va))
    json.dump(dict(latent=z, epochs=ep, beta=beta, last=log[-1]), open(f'{OUT}/{name}.json', 'w'))
    print(name, 'saved', {k: round(v, 2) for k, v in log[-1].items()}, flush=True)
