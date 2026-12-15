"""Audit the fixed 1000-iteration CFD pilot and cross-validate exact latent GPs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.tools/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pilot_gp import fit,predict,loo,metadata,distances,expected_improvement,correlation,ranks
from prepare_cfd_pilot import descriptors
from run_pipeline import save,utc

FEATURES=['fin_volume_mm3','fluid_solid_area_mm2','max_extra_height_mm','frontal_projected_area_mm2']
TARGETS=['base_max_C','pressure_drop_Pa']


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8-sig') as stream:
        w=csv.DictWriter(stream,fieldnames=keys);w.writeheader();w.writerows(rows)


def collect(manifest,out):
    rows=[];details=[];histories={}
    for candidate in manifest['candidates']:
        case=ROOT/'runs'/candidate['run_name'];result=ROOT/'outputs'/candidate['run_name']
        row={k:candidate[k] for k in ('sequence','pair_index','family','run_name')}
        row.update(candidate['descriptors']);row['eligible']=False
        state=json.loads((case/'pipeline.json').read_text()) if (case/'pipeline.json').exists() else {}
        row['pipeline_status']=state.get('status','not_started')
        detail={'pair_index':row['pair_index'],'pipeline_error':state.get('error')}
        if not (result/'summary.json').exists():
            row['failure_reason']='No completed summary';rows.append(row);details.append(detail);continue
        s=json.loads((result/'summary.json').read_text(encoding='utf-8'))
        h=np.loadtxt(result/'convergence.csv',delimiter=',',skiprows=1);histories[row['pair_index']]=h
        tail=h[h[:,0]>=h[-1,0]-200]
        geom=json.loads((result/'geometry_validation.json').read_text()) if (result/'geometry_validation.json').exists() else {}
        checks={**s['checks'],'exactly_1000_iterations':s['latest_iteration']==1000,
            'solved_geometry_matches':geom.get('actual_solved_solid_columns_match_saved_heightmap',False),
            'base_max_stable_within_0_01_K':bool(np.ptp(tail[:,2])<.01)}
        failed=[k for k,v in checks.items() if not v]
        row.update({k:s[k] for k in ('latest_iteration','base_mean_C','base_max_C','pressure_drop_Pa','solver_elapsed_seconds','relative_mass_imbalance','relative_advective_energy_difference')})
        row.update(eligible=not failed,failure_reason='; '.join(failed),
            temperature_mean_last200_span_K=s['last_200_iterations']['base_mean_span_K'],
            temperature_max_last200_span_K=float(np.ptp(tail[:,2])),
            pressure_last200_span_Pa=s['last_200_iterations']['pressure_drop_span_Pa'],
            temperature_max_last200_slope_K_per100=float(np.polyfit(tail[:,0],tail[:,2],1)[0]*100),
            pressure_last200_slope_Pa_per100=float(np.polyfit(tail[:,0],tail[:,3],1)[0]*100),
            pressure_target_misses=s['pressure_linear_solver']['solves_missing_target'],
            pressure_last_residual=s['pressure_linear_solver']['last_final_residual'],
            pressure_final_absolute_target_met=s['pressure_linear_solver']['last_absolute_target_met'],
            pressure_max_inner_iterations=s['pressure_linear_solver']['max_observed_inner_iterations'],
            boundary_nonmanifold_edges=s.get('mesh_topology_advisories',{}).get('solid',{}).get('boundary_nonmanifold_edges',0))
        detail.update(checks=checks,failed_checks=failed,warnings=s['warnings'],pressure=s['pressure_linear_solver'])
        # Save final outer residuals separately from inner linear convergence.
        log=(case/'logs/solver.log').read_text(encoding='utf-8')
        final_step=re.split(r'^Time = ',log,flags=re.M)[-1]
        detail['last_outer_step_linear_solves']=[{'field':m[0],'initial':float(m[1]),'final':float(m[2]),'inner_iterations':int(m[3])} for m in re.findall(r'Solving for (\w+), Initial residual = ([\deE.+-]+), Final residual = ([\deE.+-]+), No Iterations (\d+)',final_step)]
        rows.append(row);details.append(detail)
    write_csv(out/'cfd_results.csv',rows);save(out/'convergence_audit.json',details)
    return rows,histories


def representations(manifest,out):
    pairs=Path(manifest['pairs']);z=np.load(pairs/'z.npy').astype(float)
    selected=np.array([r['pair_index'] for r in manifest['candidates']])
    if not np.array_equal(z[selected],np.load(out/'selected_z.npy')):
        raise ValueError('Frozen latent pool changed after geometry selection')
    transform=np.load(out/'pool_latent_transform.npz')
    standardized=(z-transform['mean'])/transform['scale']
    covariance=standardized.T@standardized/len(z)
    ev,vec=np.linalg.eigh(covariance);order=np.argsort(ev)[::-1];ev=ev[order];vec=vec[:,order]
    projected=standardized@vec[:,:4]
    pc_scale=np.sqrt(ev[:4].sum());projected/=pc_scale
    cache=out/'pool_physical_descriptors_v2.npy'
    if cache.exists():physical=np.load(cache)
    else:
        shapes=np.load(pairs/'decoder_gated.npy',mmap_mode='r');physical=[]
        for shape in shapes:
            d=descriptors(np.floor(np.asarray(shape[0],float)*20+.5)*.5)
            physical.append([d[k] for k in FEATURES])
        physical=np.asarray(physical);np.save(cache,physical)
    pm=physical.mean(0);ps=physical.std(0)
    np.savez(out/'gp_input_transform.npz',latent_mean=transform['mean'],latent_scale=transform['scale'],
        pca_components=vec[:,:4],pca_scale=pc_scale,physical_mean=pm,physical_scale=ps)
    return {'latent128':standardized/np.sqrt(z.shape[1]),'latent_pca4':projected,
            'physical4':(physical-pm)/ps/2},physical,{'pca4_explained_variance':float(ev[:4].sum()/ev.sum()),
        'physical_features':FEATURES,'preprocessing':'All input transformations frozen on the unlabeled 12000-shape pool. Target normalization and GP hyperparameters refit using training rows only in each LOO fold.'}


def plots(out,manifest,rows,histories,cv):
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':9})
    shapes=np.load(out/'selected_meshed_height_mm.npy')
    ncols=5 if len(rows)<=10 else 8
    nrows=int(np.ceil(len(rows)/ncols))
    fig,axes=plt.subplots(nrows,ncols,figsize=(14 if ncols==5 else 19,3.05*nrows),layout='constrained',squeeze=False)
    for ax,row,h in zip(axes.flat,rows,shapes):
        im=ax.imshow(h,origin='lower',extent=(10,30,0,20),vmin=0,vmax=10,cmap='viridis',interpolation='nearest')
        result=f"{row['base_max_C']:.2f}°C / {row['pressure_drop_Pa']:.3f} Pa" if 'base_max_C' in row else row['pipeline_status']
        ax.set(title=f"#{row['pair_index']} {row['family'].replace('_',' ')}\n{result}",xticks=[],yticks=[])
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label='바닥판 위 추가 높이 [mm]')
    for ax in axes.flat[len(rows):]:ax.set_visible(False)
    fig.suptitle(f'실제 계산한 {len(rows)}개 형상 · x 방향 유동 → · 평면 20×20 mm')
    fig.savefig(out/'shapes_with_results.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for row in rows:
        if row['pair_index'] not in histories:continue
        h=histories[row['pair_index']];label=f"#{row['pair_index']}"
        axes[0].plot(h[:,0],h[:,2]-273.15,label=label)
        axes[1].plot(h[:,0],h[:,3],label=label)
        axes[2].plot(h[:,0],abs(h[:,6]-1.2)/1.2*100,label=label)
    for ax in axes:ax.grid(alpha=.2);ax.set_xlabel('정상상태 반복');ax.axvline(800,color='gray',ls=':',lw=1)
    axes[0].set_ylabel('바닥 최고온도 [°C]');axes[1].set_ylabel('압력손실 [Pa]');axes[2].set_ylabel('대류 엔탈피 열수지 차이 [%]')
    axes[2].axhline(2,color='black',ls='--',lw=1);axes[2].set_yscale('log');axes[0].legend(fontsize=7,ncol=2)
    fig.savefig(out/'convergence_overview.png',dpi=150);plt.close(fig)
    if cv:
        fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
        for i,target in enumerate(TARGETS):
            for j,name in enumerate(('latent128','latent_pca4','physical4')):
                ax=axes[i,j];d=cv[(name,target)];y=d['actual'];p=d['prediction'];s=d['std']
                ax.errorbar(y,p,yerr=1.96*s,fmt='o',ms=4,capsize=2,alpha=.8)
                for yy,pp,idx in zip(y,p,d['pair_indices']):ax.annotate(str(idx),(yy,pp),fontsize=6,xytext=(3,3),textcoords='offset points')
                limits=[min(y.min(),p.min()),max(y.max(),p.max())];ax.plot(limits,limits,'k--',lw=1)
                ax.set(title=f"{name}: LOO RMSE={d['metrics']['loo_rmse']:.3f}\n평균 대비 skill={d['metrics']['skill_vs_fold_mean']:.3f}",xlabel='실제 '+target,ylabel='LOO 예측');ax.grid(alpha=.2)
        fig.suptitle('1개씩 제외한 예측 · 막대는 모델의 조건부 95% 구간');fig.savefig(out/'gp_leave_one_out.png',dpi=150);plt.close(fig)
    good=[r for r in rows if 'base_max_C' in r]
    if good:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        sc=axes[0].scatter([r['pressure_drop_Pa'] for r in good],[r['base_max_C'] for r in good],c=[r['fin_volume_mm3'] for r in good],cmap='viridis',s=80)
        axes[1].scatter([r['fin_volume_mm3'] for r in good],[r['base_max_C'] for r in good],s=65)
        for r in good:
            axes[0].annotate(str(r['pair_index']),(r['pressure_drop_Pa'],r['base_max_C']),xytext=(4,4),textcoords='offset points')
            axes[1].annotate(str(r['pair_index']),(r['fin_volume_mm3'],r['base_max_C']),xytext=(4,4),textcoords='offset points')
        axes[0].set(xlabel='압력손실 [Pa]',ylabel='바닥 최고온도 [°C]',title='실제 CFD 결과 · 재료량은 서로 다름')
        axes[1].set(xlabel='핀 부피 [mm³]',ylabel='바닥 최고온도 [°C]',title='재료량에 따른 변화도 함께 확인')
        for ax in axes:ax.grid(alpha=.2)
        fig.colorbar(sc,ax=axes[0],label='핀 부피 [mm³]');fig.savefig(out/'cfd_tradeoff.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true');args=p.parse_args()
    out=args.manifest.resolve().parent;manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    state=json.loads((out/'batch_status.json').read_text())
    if state['status']=='running' and not args.allow_partial:raise RuntimeError('Batch still running; final analysis refused')
    rows,histories=collect(manifest,out);eligible=[r for r in rows if r['eligible']]
    if not args.allow_partial and len(histories)!=len(rows):
        print('Some CFD cases have no summary. Their failure is retained in cfd_results.csv.')
    report={'created_utc':utc(),'batch_status':state['status'],'n_attempted':len(rows),'n_with_summary':len(histories),
        'n_eligible':len(eligible),'excluded_pair_indices':[r['pair_index'] for r in rows if not r['eligible']],
        'eligibility':'Existing 21 CFD checks, exactly 1000 iterations, actual solved geometry match, and last-200 maximum-temperature span <0.01K. Mesh boundary-contact advisories retained separately.',
        'diversity':manifest['diversity'],'models':{},'bo':{}}
    report['analysis_runtime']={'python':sys.version,'numpy':np.__version__,'cpu_only':True}
    report['analysis_status']='provisional' if state['status']=='running' else 'review_completed_with_recorded_caveats'
    report['CFD_summary_sha256']={r['run_name']:hashlib.sha256((ROOT/'outputs'/r['run_name']/'summary.json').read_bytes()).hexdigest()
        for r in rows if (ROOT/'outputs'/r['run_name']/'summary.json').exists()}
    cv={}
    if len(eligible)>=5:
        reps,physical,prep=representations(manifest,out);report['preprocessing']=prep
        ids=np.array([r['pair_index'] for r in eligible]);cvrows=[];models={};folds={}
        report['volume_only_linear_baseline']={}
        for target in TARGETS:
            y=np.array([r[target] for r in eligible]);v=physical[ids,0];pred=[]
            for i in range(len(y)):
                keep=np.arange(len(y))!=i
                coeff=np.polyfit(v[keep],y[keep],1);pred.append(float(np.polyval(coeff,v[i])))
            report['volume_only_linear_baseline'][target]={'loo_rmse':float(np.sqrt(np.mean((np.asarray(pred)-y)**2))),
                'spearman':correlation(ranks(pred),ranks(y)),'predictions':pred,
                'scope':'Simple control for material amount only; slope and intercept refit in each LOO fold'}
        for name,xpool in reps.items():
            x=xpool[ids]
            for target in TARGETS:
                y=np.array([r[target] for r in eligible]);validation=loo(x,y);model=fit(x,y)
                report['models'][name+'__'+target]={'metrics':validation['metrics'],'full_fit':metadata(model)}
                cv[(name,target)]={**validation,'actual':y,'pair_indices':ids}
                models[(name,target)]=model;folds[(name,target)]=validation['fits']
                np.savez(out/f'gp_{name}_{target}.npz',**{k:v for k,v in model.items() if isinstance(v,np.ndarray)},
                    **metadata(model),pair_indices=ids)
                for i,idx in enumerate(ids):cvrows.append({'representation':name,'target':target,'pair_index':int(idx),'actual':float(y[i]),
                    'loo_prediction':float(validation['prediction'][i]),'loo_std':float(validation['std'][i]),
                    'fold_mean_prediction':float(validation['fold_mean'][i]),'nearest_neighbor_prediction':float(validation['nearest'][i]),
                    **metadata(validation['fits'][i])})
        write_csv(out/'gp_loo_predictions.csv',cvrows)
        strict=np.array([r['pressure_final_absolute_target_met'] for r in eligible],dtype=bool)
        report['final_absolute_pressure_target_misses']=[r['pair_index'] for r in eligible if not r['pressure_final_absolute_target_met']]
        report['strict_pressure_sensitivity']={'n':int(strict.sum()),'excluded_pair_indices':report['final_absolute_pressure_target_misses'],
            'scope':'Additional diagnostic requiring the final absolute pressure residual <=1e-9. Primary sample uses the configured absolute OR relative stopping criterion plus physical stability checks. Different subsets are not interchangeable test sets.',
            'models':{}}
        if 5<=strict.sum()<len(eligible):
            for target in TARGETS:
                sy=np.array([r[target] for r in eligible])[strict]
                sx=reps['latent128'][ids[strict]];sv=loo(sx,sy)
                report['strict_pressure_sensitivity']['models'][target]=sv['metrics']
        # Geometry-only preprocessing uses all pool shapes. BO here ranks a finite
        # decoded pool; it does not run a new CFD evaluation or a continuous BO loop.
        excluded={r['pair_index'] for r in rows}|{2110}
        shapes=np.load(Path(manifest['pairs'])/'decoder_gated.npy',mmap_mode='r')
        def shape_hash(i):return hashlib.sha256((np.floor(np.asarray(shapes[i,0],float)*20+.5)*.5).tobytes()).hexdigest()
        excluded_hashes={shape_hash(i) for i in excluded}
        available=np.array([i for i in range(len(physical)) if i not in excluded and shape_hash(i) not in excluded_hashes])
        best=min(r['base_max_C'] for r in eligible);rankings={};poolrows=[]
        records=[json.loads(s) for s in (Path(manifest['pairs'])/'index.jsonl').read_text().splitlines()]
        if len(records)!=len(physical) or any(r['pair_index']!=i for i,r in enumerate(records)):
            raise ValueError('Frozen pool index does not match array row order')
        for name,xpool in reps.items():
            mean,std=predict(models[(name,'base_max_C')],xpool[available]);ei=expected_improvement(mean,std,best)
            dp,dps=predict(models[(name,'pressure_drop_Pa')],xpool[available]);order=np.argsort(-ei,kind='stable')
            rankings[name]=available[order[:20]].tolist();nearest=distances(xpool[available],xpool[ids]).min(1)
            overlaps=[];fold_top=[]
            for i,m in enumerate(folds[(name,'base_max_C')]):
                fm,fs=predict(m,xpool[available]);fb=min(r['base_max_C'] for j,r in enumerate(eligible) if j!=i)
                fei=expected_improvement(fm,fs,fb);top=available[np.argsort(-fei,kind='stable')[:20]].tolist()
                overlaps.append(len(set(top)&set(rankings[name]))/20);fold_top.append(top[0])
            report['bo'][name]={'objective':'Minimize base_max_C; pressure only reported, no pressure constraint specified',
                'pool_size':len(available),'observed_best_C':best,'max_EI_C':float(ei.max()),
                'top20_mean_overlap_with_loo_refits':float(np.mean(overlaps)),
                'loo_refit_top1_pair_indices':fold_top,'full_top20_pair_indices':rankings[name],
                'prediction_mean_range_C':[float(mean.min()),float(mean.max())],
                'scope':'Candidate ranking only; no candidate CFD executed and no observed BO improvement'}
            for rank,k in enumerate(order):
                idx=int(available[k]);poolrows.append({'representation':name,'rank':rank+1,'pair_index':idx,'family':records[idx]['source_family'],
                    'predicted_base_max_C':float(mean[k]),'latent_function_std_C':float(std[k]),'EI_C':float(ei[k]),
                    'predicted_pressure_drop_Pa':float(dp[k]),'pressure_function_std_Pa':float(dps[k]),
                    'nearest_observed_input_distance':float(nearest[k]),**dict(zip(FEATURES,physical[idx].tolist()))})
        write_csv(out/'bo_pool_predictions.csv',poolrows)
        write_csv(out/'bo_top10_proposals.csv',[r for r in poolrows if r['rank']<=10])
        fig,axes=plt.subplots(2,3,figsize=(10,7),layout='constrained')
        proposals=[r for r in poolrows if r['representation']=='latent128' and r['rank']<=6]
        for ax,r in zip(axes.flat,proposals):
            h=np.floor(np.asarray(shapes[r['pair_index'],0],float)*20+.5)*.5
            im=ax.imshow(h,origin='lower',vmin=0,vmax=10,cmap='viridis',interpolation='nearest')
            ax.set(title=f"#{r['pair_index']} {r['family']}\npred. {r['predicted_base_max_C']:.2f} C; EI {r['EI_C']:.2f} C",xticks=[],yticks=[])
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label='Height [mm]')
        fig.suptitle('Latent-GP EI proposals: predictions only, no CFD evaluation')
        fig.savefig(out/'bo_latent_proposals.png',dpi=140);plt.close(fig)
        report['bo_cross_representation_top20_overlap']={a+'__'+b:len(set(rankings[a])&set(rankings[b]))/20
            for a,b in [('latent128','latent_pca4'),('latent128','physical4')]}
        # Separate a stable numerical result from a clean surface certification.
        report['boundary_advisory_pair_indices']=[r['pair_index'] for r in eligible if r['boundary_nonmanifold_edges']]
    plots(out,manifest,rows,histories,cv)
    provenance=out/'analysis_provenance';provenance.mkdir(exist_ok=True)
    source_hashes={}
    for name in ('analyze_cfd_pilot.py','pilot_gp.py','prepare_cfd_pilot.py','write_cfd_pilot_report.py','compare_cfd_pilot_flow.py'):
        source=ROOT/'scripts'/name;shutil.copy2(source,provenance/name)
        source_hashes[name]=hashlib.sha256(source.read_bytes()).hexdigest()
    report['analysis_source_sha256']=source_hashes
    save(out/'pilot_analysis.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
