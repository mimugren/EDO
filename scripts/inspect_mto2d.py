"""Read a reproducible random sample of the public MTO-2D NumPy dataset.

HTTP range reads fetch 128 of 5666 geometries, not the 1.49GB full array.
No remote code, model training, GPU, or simulation is executed.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.tools/matplotlib'))
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
OUT=ROOT/'outputs/mto2d_review_20261109'
DATA=ROOT/'data/mto2d_review_20261109'
REPO='https://huggingface.co/datasets/IDEALLab/MTO-2D'


def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def fetch(url,limit,byte_range=None):
    for attempt in range(3):
        try:
            headers={'User-Agent':'EDO-public-dataset-review/1.0'}
            if byte_range is not None:headers['Range']=f'bytes={byte_range[0]}-{byte_range[1]}'
            request=urllib.request.Request(url,headers=headers)
            with urllib.request.urlopen(request,timeout=60) as response:
                if byte_range is not None:
                    expected=f'bytes {byte_range[0]}-{byte_range[1]}/'
                    if response.status!=206 or not response.headers.get('Content-Range','').startswith(expected):
                        raise RuntimeError(f'Server did not honor the requested byte range: {response.status}')
                data=response.read(limit+1)
                if len(data)>limit:raise ValueError('Response exceeds the bounded download size')
                if byte_range is not None and len(data)!=byte_range[1]-byte_range[0]+1:raise ValueError('Truncated range response')
                return data
        except Exception:
            if attempt==2:raise
            time.sleep(1+attempt)


def download():
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    meta=json.loads(fetch('https://huggingface.co/api/datasets/IDEALLab/MTO-2D',2_000_000))
    revision=meta['sha'];tree=json.loads(fetch(f'https://huggingface.co/api/datasets/IDEALLab/MTO-2D/tree/{revision}',2_000_000))
    base=f'{REPO}/resolve/{revision}/';save(DATA/'repository.json',{'revision':revision,'tree':tree})
    for entry in tree:
        if entry['path'] in ('README.md','inp_paras_5666.npy','meanT_5666.npy','dissP_5666.npy','index_5666.npy'):
            path=DATA/entry['path']
            if not path.exists():path.write_bytes(fetch(base+entry['path'],int(entry['size'])))
            data=path.read_bytes()
            if 'lfs' in entry and hashlib.sha256(data).hexdigest()!=entry['lfs']['oid']:raise ValueError(f'Hash mismatch: {path.name}')
    entry=next(e for e in tree if e['path']=='gamma_5666_half.npy')
    url=base+entry['path'];header=fetch(url+'?review_range=header',4096,(0,4095))
    stream=io.BytesIO(header);version=np.lib.format.read_magic(stream)
    shape,fortran,dtype=(np.lib.format.read_array_header_1_0(stream) if version==(1,0) else np.lib.format.read_array_header_2_0(stream))
    offset=stream.tell()
    if fortran or np.prod(shape)!=5666*256*256 or dtype.hasobject:raise ValueError(f'Unsupported geometry array: {shape} {dtype} F={fortran}')
    n=5666;row_bytes=256*256*dtype.itemsize
    ids=np.sort(np.random.default_rng(20261109).choice(n,128,replace=False))
    np.save(DATA/'sample_indices.npy',ids);chunks=DATA/'sample_rows';chunks.mkdir(exist_ok=True)
    def one(i):
        path=chunks/f'{i:04d}.bin'
        if path.exists() and path.stat().st_size==row_bytes:return int(i)
        start=offset+int(i)*row_bytes;end=start+row_bytes-1
        path.write_bytes(fetch(url+f'?review_range={start}_{end}',row_bytes,(start,end)))
        return int(i)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for count,_ in enumerate(pool.map(one,ids),1):
            if count%16==0:print(f'Downloaded {count}/{len(ids)} geometry rows',flush=True)
    sampled=np.stack([np.frombuffer((chunks/f'{i:04d}.bin').read_bytes(),dtype=dtype).reshape(256,256) for i in ids])
    np.save(DATA/'gamma_sample.npy',sampled)
    save(DATA/'download_manifest.json',{'source':REPO,'revision':revision,'source_array_shape':list(shape),
        'dtype':str(dtype),'fortran_order':fortran,'header_bytes':offset,'source_geometry_bytes':entry['size'],
        'source_geometry_sha256':entry['lfs']['oid'],'sample_count':len(ids),'sampling':'128 uniform random rows without replacement; seed 20261109',
        'sample_indices':ids.tolist(),'geometry_payload_bytes_fetched':int(row_bytes*len(ids)),
        'sample_array_sha256':hashlib.sha256((DATA/'gamma_sample.npy').read_bytes()).hexdigest(),
        'all_geometry_rows_downloaded':False})
    print('Sample download complete',flush=True)


def analyze():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    OUT.mkdir(parents=True,exist_ok=True)
    source=json.loads((DATA/'download_manifest.json').read_text())
    ids=np.load(DATA/'sample_indices.npy');x=np.load(DATA/'gamma_sample.npy');n=len(x)
    p=np.load(DATA/'inp_paras_5666.npy').reshape(5666,3)
    temp=np.load(DATA/'meanT_5666.npy').reshape(-1);power=np.load(DATA/'dissP_5666.npy').reshape(-1)
    index=np.load(DATA/'index_5666.npy').reshape(-1)
    if not all(np.isfinite(a).all() for a in (x,p,temp,power)):raise ValueError('Non-finite dataset values')
    mask=x>=.5;flat=mask.reshape(n,-1);packed=np.packbits(flat,axis=1)
    pop=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    differences=np.array([pop[np.bitwise_xor(packed[i],packed)].sum(1)/flat.shape[1] for i in range(n)])
    counts=flat.sum(1);diffcounts=differences*flat.shape[1]
    intersection=(counts[:,None]+counts[None,:]-diffcounts)/2
    union=(counts[:,None]+counts[None,:]+diffcounts)/2
    iou=intersection/union;nearest=differences.copy();np.fill_diagonal(nearest,np.inf)
    triangles=np.triu_indices(n,1);d=differences[triangles];j=iou[triangles]
    matched=abs(p[ids,2,None]-p[ids,2][None,:])<=.02
    matches=matched[triangles]
    def q(a):return np.quantile(a,[0,.05,.5,.95,1]).tolist()
    stats={'scope':'Geometry diversity metrics use only 128 random rows, not all 5666. Parameter and objective statistics use all rows.',
        'source':source,'n_total':len(p),'metadata_shapes':{k:list(np.load(DATA/k).shape) for k in ('inp_paras_5666.npy','meanT_5666.npy','dissP_5666.npy','index_5666.npy')},
        'parameter_min':p.min(0).tolist(),'parameter_max':p.max(0).tolist(),'unique_condition_vectors':len(np.unique(p,axis=0)),
        'temperature_C_min_p5_median_p95_max':q(temp),'dissipation_normalized_min_p5_median_p95_max':q(power),
        'sample_value_min_max':[float(x.min()),float(x.max())],
        'sample_gray_fraction_0_05_to_0_95':float(((x>.05)&(x<.95)).mean()),
        'sample_exact_unique_arrays':len({hashlib.sha256(a.tobytes()).hexdigest() for a in x}),
        'sample_unique_masks_at_0_5':len({hashlib.sha256(a.tobytes()).hexdigest() for a in packed}),
        'sample_fluid_occupancy_min_p5_median_p95_max':q(flat.mean(1)),
        'sample_pairwise_pixel_difference_min_p5_median_p95_max':q(d),
        'sample_pairwise_fluid_IoU_min_p5_median_p95_max':q(j),
        'sample_nearest_neighbor_pixel_difference_min_p5_median_p95_max':q(nearest.min(1)),
        'sample_pairs_condition_volume_within_0_02':int(matches.sum()),
        'sample_matched_volume_pixel_difference_min_p5_median_p95_max':q(d[matches]),
        'polarity':'gamma=0 solid; gamma=1 fluid. Not height.',
        'display':'Half-domain arrays displayed unrotated; mirrored full-domain views are renderings, not additional samples. Normalized display coordinates are not physical dimensions.'}
    save(OUT/'diversity_summary.json',stats)
    np.savez(OUT/'sample_pairwise_distances.npz',indices=ids,pixel_difference=differences,fluid_iou=iou)
    # Deterministic broad gallery: every fifth member of the volume-sorted sample.
    order=np.argsort(p[ids,2]);selected=order[np.linspace(0,n-1,24,dtype=int)]
    fig,axes=plt.subplots(4,6,figsize=(13,11),layout='constrained')
    for ax,i in zip(axes.flat,selected):
        full=np.concatenate([x[i],x[i,:,::-1]],axis=1)
        ax.imshow(full,cmap='gray',vmin=0,vmax=1,extent=(0,1,0,1),interpolation='nearest')
        ax.set(title=f"row {ids[i]} · vf≤{p[ids[i],2]:.2f}\nu={p[ids[i],0]:.3f}, Jlim={p[ids[i],1]:.1f}",xticks=[],yticks=[])
    fig.suptitle('MTO-2D 실제 데이터 · 검정=고체, 흰색=유체\n128개 무작위 표본 중 부피율 조건순 24개 · 오른쪽은 대칭 복사 · 표시 좌표 정규화')
    fig.savefig(OUT/'shape_gallery.png',dpi=150,bbox_inches='tight');plt.close(fig)
    # Closest sampled shape pairs expose repetition rather than cherry-picking variety.
    flatorder=np.argsort(d);pairs=[];used=set()
    for k in flatorder:
        a,b=int(triangles[0][k]),int(triangles[1][k])
        if a not in used and b not in used:pairs.append((a,b));used.update((a,b))
        if len(pairs)==6:break
    fig,axes=plt.subplots(2,6,figsize=(13,5.5),layout='constrained')
    for col,(a,b) in enumerate(pairs):
        for row,i in enumerate((a,b)):
            axes[row,col].imshow(x[i],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[row,col].set(title=f'row {ids[i]}\nvf≤{p[ids[i],2]:.2f}',xticks=[],yticks=[])
        axes[1,col].set_xlabel(f'다른 픽셀 {differences[a,b]*100:.2f}%')
    fig.suptitle('표본 안에서 가장 비슷한 형상 쌍 6개 · 저장된 왼쪽 절반 그대로')
    fig.savefig(OUT/'closest_shape_pairs.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for k,ax in enumerate(axes):
        ax.hist(p[:,k],bins=30,color='#358095');ax.set(xlabel=['입구 속도 [m/s]','동력 소산 상한 [J/J1]','유체 부피율 상한'][k],ylabel='개수')
    fig.suptitle('전체 5,666개 조건 분포');fig.savefig(OUT/'parameter_distributions.png',dpi=150,bbox_inches='tight');plt.close(fig)
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--download-sample',action='store_true');args=parser.parse_args()
    if args.download_sample:download()
    analyze()
