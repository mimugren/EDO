"""Held-out predictive uncertainty audit from frozen GP outputs (CPU only)."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.tools/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pilot_gp import correlation,ranks

BATCH=ROOT/'outputs/doe48_1000_20261110'
OUT=BATCH/'uncertainty_audit'
LEVELS=(.5,.68,.8,.9,.95,.99)
NORMAL=NormalDist()

def metrics(y,mu,sigma):
    y,mu,sigma=map(lambda a:np.asarray(a,dtype=float),(y,mu,sigma))
    assert y.shape==mu.shape==sigma.shape and len(y)>0
    assert all(np.isfinite(a).all() for a in (y,mu,sigma)) and (sigma>0).all()
    err=y-mu;z=err/sigma
    nll=.5*np.log(2*np.pi)+np.log(sigma)+.5*z*z
    intervals={}
    for p in LEVELS:
        q=NORMAL.inv_cdf((1+p)/2);covered=np.abs(z)<=q
        intervals[str(p)]={'covered':int(covered.sum()),'n':len(y),'picp':float(covered.mean()),'mean_width':float((2*q*sigma).mean())}
    bins=[]
    for ids in np.array_split(np.argsort(sigma,kind='stable'),min(4,len(y))):
        bins.append({'n':len(ids),'rms_predicted_sigma':float(np.sqrt(np.mean(sigma[ids]**2))),'observed_rmse':float(np.sqrt(np.mean(err[ids]**2)))})
    return {'n':len(y),'mean_predictive_nll_nats':float(nll.mean()),'rmse':float(np.sqrt(np.mean(err**2))),
            'mean_std':float(sigma.mean()),'std_min':float(sigma.min()),'std_max':float(sigma.max()),
            'standardized_error_mean':float(z.mean()),'mean_squared_standardized_error':float(np.mean(z*z)),
            'sigma_abs_error_spearman':correlation(ranks(sigma),ranks(abs(err))),
            'intervals':intervals,'uncertainty_bins':bins}

def main():
    # Analytic checks: exact standard normal density and change-of-units identity.
    check=metrics([0,1],[0,0],[1,1])
    assert abs(check['mean_predictive_nll_nats']-(.5*math.log(2*math.pi)+.25))<1e-12
    scaled=metrics([0,10],[0,0],[10,10])
    assert abs(scaled['mean_predictive_nll_nats']-check['mean_predictive_nll_nats']-math.log(10))<1e-12
    assert scaled['intervals']['0.95']['picp']==check['intervals']['0.95']['picp']
    OUT.mkdir(exist_ok=True)
    rows=list(csv.DictReader((BATCH/'gp_loo_predictions.csv').open(newline='',encoding='utf-8-sig')))
    frozen=json.loads((BATCH/'frozen_old10_predictions.json').read_text())
    original=json.loads((BATCH/'doe_analysis.json').read_text())
    manifest=json.loads((BATCH/'manifest.json').read_text())
    families={r['pair_index']:r['family'] for r in manifest['candidates']}
    lookup={idx:i for i,idx in enumerate(frozen['prediction_pair_indices'])}
    report={'method':{'distribution':'Gaussian predictive distribution including fitted observation-noise variance',
                     'nll':'mean(0.5*log(2*pi)+log(sigma)+0.5*((y-mu)/sigma)^2), natural log, includes constant',
                     'picp':'mean(abs(y-mu)<=NormalQuantile((1+p)/2)*sigma)',
                     'target_units':{'base_max_C':'degrees Celsius','pressure_drop_Pa':'Pa'},
                     'scope':'Same 32 eligible new cases for old10 vs expanded LOO; all42 expanded LOO separately. No refit or post-hoc calibration. Six unstable CFD outputs excluded as in original analysis.',
                     'limits':'Overlapping LOO training sets; selected fixed pool, not external test. NLL values across temperature and pressure have different units and must not be ranked against one another.',
                     'reference':'https://proceedings.mlr.press/v161/ferianc21a/ferianc21a-supp.pdf'},'models':{},'provenance':{}}
    cached={}
    for rep,target in sorted({(r['representation'],r['target']) for r in rows}):
        key=rep+'__'+target;rr=[r for r in rows if r['representation']==rep and r['target']==target]
        ids=np.array([int(r['pair_index']) for r in rr]);y=np.array([float(r['actual']) for r in rr])
        mu=np.array([float(r['expanded_loo_prediction']) for r in rr]);sigma=np.array([float(r['expanded_loo_std']) for r in rr])
        new=np.array([i in lookup for i in ids]);assert new.sum()==32 and len(ids)==42
        oldmu=np.array([frozen['models'][key]['prediction'][lookup[i]] for i in ids[new]])
        oldstd=np.array([frozen['models'][key]['std'][lookup[i]] for i in ids[new]])
        assert np.allclose(oldmu,[float(r['old10_frozen_prediction']) for r in rr if int(r['pair_index']) in lookup])
        allmetrics=metrics(y,mu,sigma)
        assert abs(allmetrics['rmse']-original['models'][key]['metrics']['loo_rmse'])<1e-10
        # Featureless reference uses only each fold's training targets.
        bm=np.array([np.delete(y,i).mean() for i in range(len(y))]);bs=np.array([np.delete(y,i).std() for i in range(len(y))])
        oldtrain=np.isin(ids,frozen['training_pair_indices']);assert oldtrain.sum()==10
        oldbase=metrics(y[new],np.full(new.sum(),y[oldtrain].mean()),np.full(new.sum(),y[oldtrain].std()))
        result={'expanded_all42':allmetrics,'matched_new32':{'old10_frozen':metrics(y[new],oldmu,oldstd),'expanded_loo':metrics(y[new],mu[new],sigma[new]),
                'old10_training_mean_gaussian':oldbase,'expanded_fold_training_mean_gaussian':metrics(y[new],bm[new],bs[new])},
                'expanded_by_family':{f:metrics(y[mask],mu[mask],sigma[mask]) for f in sorted(set(families[i] for i in ids)) if (mask:=np.array([families[i]==f for i in ids])).any()},
                'outside_95pct':[{'pair':int(ids[i]),'actual':float(y[i]),'mean':float(mu[i]),'std':float(sigma[i]),'z':float((y[i]-mu[i])/sigma[i])} for i in np.where(abs(y-mu)>NORMAL.inv_cdf(.975)*sigma)[0]]}
        report['models'][key]=result
        if rep=='latent128':cached[target]=result
    for name in ('gp_loo_predictions.csv','frozen_old10_predictions.json','doe_analysis.json'):
        report['provenance'][name]=hashlib.sha256((BATCH/name).read_bytes()).hexdigest()
    report['provenance']['audit_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axs=plt.subplots(2,2,figsize=(11,9),layout='constrained')
    for col,(target,label) in enumerate((('base_max_C','최고온도 [°C]'),('pressure_drop_Pa','압력차 [Pa]'))):
        d=cached[target]['matched_new32'];ax=axs[0,col]
        ax.plot([0,1],[0,1],'--',color='gray',label='목표 포함률')
        for key,title,color in (('old10_frozen','기존 10개','#b47c38'),('expanded_loo','확장 LOO','#247a9c')):
            intervals=d[key]['intervals'];ax.plot(LEVELS,[intervals[str(p)]['picp'] for p in LEVELS],'o-',label=title,color=color)
        ax.set(xlim=(.4,1.02),ylim=(.4,1.02),xlabel='명목 예측구간 확률',ylabel='실제 포함률 (PICP)',title=label);ax.legend();ax.grid(alpha=.2)
        ax=axs[1,col]
        for key,title,color in (('old10_frozen','기존 10개','#b47c38'),('expanded_loo','확장 LOO','#247a9c')):
            bins=d[key]['uncertainty_bins'];ax.plot([b['rms_predicted_sigma'] for b in bins],[b['observed_rmse'] for b in bins],'o-',label=title,color=color)
        hi=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([0,hi],[0,hi],'--',color='gray');ax.set(xlim=(0,hi),ylim=(0,hi),xlabel='예측 표준편차 RMS',ylabel='실제 오차 RMSE',title='불확실성 크기순 4구간 · 각 8개');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('128차원 잠재 GP 불확실성 — 동일 신규 형상 32개\n확장 모델은 각 평가 형상을 제외한 41개로 학습',fontsize=14)
    fig.savefig(OUT/'uncertainty_calibration.png',dpi=160);plt.close(fig)
    print(json.dumps({k:{'all42':v['expanded_all42'],'matched32':v['matched_new32'],'outside_95pct':v['outside_95pct']} for k,v in cached.items()},indent=2))

if __name__=='__main__':main()
