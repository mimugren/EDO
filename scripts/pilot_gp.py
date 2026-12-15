"""Small exact Matérn-5/2 GP with deterministic marginal-likelihood grid search.

NumPy Cholesky inference; no neural or physical simulation substitutes.
One isotropic length scale avoids fitting 128 ARD scales to ten observations.
"""
import math
import numpy as np

LENGTH_GRID=np.geomspace(.1,10,17)
SIGNAL_VARIANCE_GRID=np.array([.25,1.,4.])
NOISE_VARIANCE_GRID=np.array([1e-6,1e-4,1e-3,.01,.05,.1,.25])


def distances(a,b):
    return np.sqrt(np.maximum(np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*a@b.T,0))


def matern52(distance,length):
    q=np.sqrt(5)*distance/length
    return (1+q+q*q/3)*np.exp(-q)


def fit(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or y.shape!=(len(x),) or len(y)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid GP training data')
    centre=float(y.mean());scale=float(y.std());scale=scale if scale>1e-10 else 1.
    target=(y-centre)/scale;d=distances(x,x);best=None;eye=np.eye(len(y))
    for ell in LENGTH_GRID:
        unit=matern52(d,ell)
        for signal in SIGNAL_VARIANCE_GRID:
            for noise in NOISE_VARIANCE_GRID:
                k=signal*unit+(noise+1e-10)*eye
                try:l=np.linalg.cholesky(k)
                except np.linalg.LinAlgError:continue
                alpha=np.linalg.solve(l.T,np.linalg.solve(l,target))
                nll=float(.5*target@alpha+np.log(np.diag(l)).sum()+len(y)/2*np.log(2*np.pi))
                if best is None or nll<best['nll']:
                    best={'length_scale':float(ell),'signal_variance':float(signal),'noise_variance':float(noise),
                        'nll':nll,'L':l,'alpha':alpha,'x':x,'target_mean':centre,'target_scale':scale,'y':y}
    if best is None:raise ValueError('All GP covariance factorizations failed')
    best['length_at_bound']=best['length_scale'] in (float(LENGTH_GRID[0]),float(LENGTH_GRID[-1]))
    best['noise_at_bound']=best['noise_variance'] in (float(NOISE_VARIANCE_GRID[0]),float(NOISE_VARIANCE_GRID[-1]))
    return best


def predict(model,x,observation_noise=False):
    cross=model['signal_variance']*matern52(distances(np.asarray(x),model['x']),model['length_scale'])
    mean=model['target_mean']+model['target_scale']*(cross@model['alpha'])
    v=np.linalg.solve(model['L'],cross.T)
    variance=np.maximum(model['signal_variance']-np.sum(v*v,axis=0),0)
    if observation_noise:variance+=model['noise_variance']
    return mean,np.sqrt(variance)*model['target_scale']


def ranks(a):
    a=np.asarray(a);order=np.argsort(a,kind='stable');result=np.empty(len(a),float)
    i=0
    while i<len(a):
        j=i+1
        while j<len(a) and a[order[j]]==a[order[i]]:j+=1
        result[order[i:j]]=(i+j-1)/2;i=j
    return result


def correlation(a,b):
    if np.std(a)<1e-12 or np.std(b)<1e-12:return None
    return float(np.corrcoef(a,b)[0,1])


def loo(x,y):
    y=np.asarray(y,float);prediction=[];std=[];mean=[];nearest=[];fits=[]
    for i in range(len(y)):
        keep=np.arange(len(y))!=i;model=fit(x[keep],y[keep])
        m,s=predict(model,x[i:i+1],observation_noise=True)
        prediction.append(float(m[0]));std.append(float(s[0]));mean.append(float(y[keep].mean()))
        nearest.append(float(y[keep][np.argmin(distances(x[i:i+1],x[keep])[0])]))
        fits.append(model)
    prediction=np.array(prediction);std=np.array(std);mean=np.array(mean);nearest=np.array(nearest)
    mse=float(np.mean((prediction-y)**2));base=float(np.mean((mean-y)**2))
    metrics={'n':len(y),'loo_mae':float(np.mean(abs(prediction-y))),'loo_rmse':float(np.sqrt(mse)),
        'fold_mean_rmse':float(np.sqrt(base)),'nearest_neighbor_rmse':float(np.sqrt(np.mean((nearest-y)**2))),
        'skill_vs_fold_mean':1-mse/base if base>1e-20 else None,
        'loo_R2':1-mse/float(np.var(y)) if np.var(y)>1e-20 else None,
        'spearman':correlation(ranks(prediction),ranks(y)),
        'nominal_95pct_coverage':float(np.mean(abs(prediction-y)<=1.96*std)),
        'mean_95pct_interval_width':float(np.mean(3.92*std)),
        'target_min':float(y.min()),'target_max':float(y.max()),'target_std':float(y.std()),
        'length_bound_folds':sum(m['length_at_bound'] for m in fits),'noise_bound_folds':sum(m['noise_at_bound'] for m in fits)}
    return {'metrics':metrics,'prediction':prediction,'std':std,'fold_mean':mean,'nearest':nearest,'fits':fits}


def expected_improvement(mean,std,best):
    mean=np.asarray(mean);std=np.asarray(std);gain=best-mean
    z=np.divide(gain,std,out=np.zeros_like(gain),where=std>1e-12)
    cdf=np.fromiter((.5*(1+math.erf(float(q)/np.sqrt(2))) for q in z),dtype=float,count=len(z))
    density=np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    ei=gain*cdf+std*density
    return np.maximum(np.where(std>1e-12,ei,np.maximum(gain,0)),0)


def metadata(model):
    return {k:v for k,v in model.items() if not isinstance(v,np.ndarray)}
