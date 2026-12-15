"""Learn the distribution of the next spatial layout conditional on its committed history."""
import hashlib
import json
import os
from pathlib import Path
import time

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_layout_decoder import DATA, LayoutDecoder, OUTPUT as RENDER_DIR, inputs, layout_codes


OUT=RENDER_DIR.parents[1]/"learned_sequence/model"
WIDTHS=(64,112,160,208)
MODES=128
FACTORS=10
SEED=87210


def summarize_prefix(raw, scale):
    """All committed columns enter; retain finer y detail for the final overlap."""
    n,_,w=raw.shape
    blocks=raw.reshape(n,32,8,16,w//16)
    density=(blocks>0).mean((2,4),dtype=np.float32)
    height=blocks.mean((2,4),dtype=np.float32)/scale
    seam=layout_codes(raw[:,:,-16:],scale)
    return np.concatenate([density.reshape(n,-1),height.reshape(n,-1),
                           seam.reshape(n,-1),np.full((n,1),w/256,np.float32)],1)


def sequences(maps,ids):
    x=np.empty((len(ids)*4,1537),np.float32)
    future=np.empty((len(ids)*4,64,12,2),np.float32)
    for start in range(0,len(ids),48):
        group=ids[start:start+48]
        rasters=maps[group]
        for step,w in enumerate(WIDTHS):
            idx=4*np.arange(start,start+len(group))+step
            x[idx]=summarize_prefix(rasters[:,:,:w],255)
            future[idx]=layout_codes(rasters[:,:,w:w+48],255)
    return torch.from_numpy(x),torch.from_numpy(future)


def signed_layout(codes):
    """Sharpen the occupancy representation before low-rank stochastic decoding."""
    occ=codes[:,:,:,0].unsqueeze(1)
    inside=(occ>=.5).float()
    outside=1.-inside
    spatial=occ-.5
    for _ in range(3):
        inside=-F.max_pool2d(-inside,3,stride=1,padding=1)
        outside=-F.max_pool2d(-outside,3,stride=1,padding=1)
        spatial=spatial+.6*(inside-outside)
    # Height is extended locally into empty cells so small outline shifts have material.
    height=codes[:,:,:,1].unsqueeze(1)
    extended=F.max_pool2d(height,3,stride=1,padding=1)
    height=torch.where(occ>0,height,extended)
    return torch.stack([spatial[:,0],height[:,0]],dim=-1).flatten(1)


def patterns_from_field(field):
    v=field.reshape(-1,64,12,2)
    occ=(v[:,:,:,0]+.5).clamp(0,1)
    occ=torch.round(occ*16)/16
    h=v[:,:,:,1].clamp(0,1)*(occ>0)
    return torch.stack((occ,h),dim=-1)


def signature(codes):
    occ=codes[:,:,:,0]
    values=torch.stack((occ,occ*codes[:,:,:,1]),dim=-1)
    return values.reshape(-1,32,2,6,2,2).mean((2,4)).flatten(1)


def squared_dist(a,b):
    return (a.square().sum(1,keepdim=True)+b.square().sum(1)[None]-2*a@b.T).clamp_min(0)


def fit_codebook(codes):
    s=signature(codes)
    centers=s[torch.randperm(len(s))[:MODES]].clone()
    for _ in range(12):
        d=squared_dist(s,centers)
        label=d.argmin(1)
        sums=torch.zeros_like(centers).index_add_(0,label,s)
        count=torch.bincount(label,minlength=MODES)
        empty=count==0
        centers=sums/count.clamp_min(1)[:,None]
        if empty.any():
            centers[empty]=s[d.min(1).values.topk(int(empty.sum())).indices]
    distance=squared_dist(s,centers); label=distance.argmin(1)
    counts=torch.bincount(label,minlength=MODES)
    if counts.min()<2:
        raise ValueError("Insufficient support for learned layout classes")
    proto=torch.zeros(MODES,1536)
    basis=torch.zeros(MODES,FACTORS,1536)
    means=torch.zeros(MODES,FACTORS);scales=torch.ones_like(means)
    coeff=torch.zeros(len(codes),FACTORS)
    for k in range(MODES):
        group=torch.where(label==k)[0]
        fields=signed_layout(codes[group])
        proto[k]=fields[distance[group,k].argmin()]
        residual=fields-proto[k]
        q=min(FACTORS+4,len(group),fields.shape[1])
        _,_,v=torch.pca_lowrank(residual,q=q,center=False,niter=2)
        used=min(FACTORS,q)
        basis[k,:used]=v[:,:used].T
        proj=residual@basis[k].T
        means[k]=proj.mean(0)
        scales[k]=proj.std(0,unbiased=False).clamp_min(.3)
        coeff[group]=(proj-means[k])/scales[k]
    return {"centers":centers,"prototype":proto,"basis":basis,"means":means,
            "scales":scales,"counts":counts},label,coeff


class TransitionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.history=nn.Sequential(nn.Linear(1537,224),nn.LayerNorm(224),nn.SiLU(),
                                   nn.Dropout(.08),nn.Linear(224,128),nn.SiLU())
        self.next_mode=nn.Linear(128,MODES)
        self.embedding=nn.Embedding(MODES,40)
        self.coefficients=nn.Sequential(nn.Linear(168,96),nn.SiLU(),nn.Linear(96,2*FACTORS))

    def gaussian(self,state,mode):
        mean,logsd=self.coefficients(torch.cat([state,self.embedding(mode)],1)).chunk(2,dim=1)
        return mean,logsd.clamp(-2,1)


class LearnedProposer:
    def __init__(self,net,book,renderer):
        self.net=net.eval();self.book=book;self.renderer=renderer.eval()

    @classmethod
    def load(cls,path=OUT/"proposer.pt"):
        if Path(path).is_dir():
            path=Path(path)/"proposer.pt"
        data=torch.load(path,map_location="cpu",weights_only=True)
        renderer=Path(data["renderer"])
        if hashlib.sha256(renderer.read_bytes()).hexdigest()!=data["renderer_sha256"]:
            raise ValueError("Frozen native layout decoder differs from its training provenance")
        net=TransitionNet();net.load_state_dict(data["transition_net"])
        return cls(net,data["book"],LayoutDecoder.load(renderer))

    @torch.no_grad()
    def propose(self,prefix_mm,n=64,seed=SEED):
        prefix=np.asarray(prefix_mm)
        if prefix.ndim!=2 or prefix.shape[0]!=256 or prefix.shape[1] not in WIDTHS:
            raise ValueError("Expected [256,64|112|160|208] committed millimetre heights")
        if not np.isfinite(prefix).all() or prefix.min()<0 or prefix.max()>10.00001 or n<1:
            raise ValueError("Invalid prefix dimensions or heights")
        x=torch.from_numpy(summarize_prefix(prefix[None].astype(np.float32),10))
        state=self.net.history(x);prob=self.net.next_mode(state).softmax(1)[0]
        generator=torch.Generator().manual_seed(int(seed))
        mode=torch.multinomial(prob,n,replacement=True,generator=generator)
        noise=torch.randn(n,FACTORS,generator=generator)
        mode[0]=prob.argmax();noise[0]=0
        mu,logsd=self.net.gaussian(state.expand(n,-1),mode)
        normalized=(mu+noise*logsd.exp()).clamp(-3.5,3.5)
        factor=self.book["means"][mode]+self.book["scales"][mode]*normalized
        field=self.book["prototype"][mode]+torch.bmm(factor[:,None],self.book["basis"][mode])[:,0]
        codes=patterns_from_field(field).numpy()
        overlaps=np.broadcast_to(prefix[None,:,-16:],(n,256,16))
        iy,ix=np.divmod(np.arange(768),12);iy=np.broadcast_to(iy,(n,768));ix=np.broadcast_to(ix,(n,768))
        ids=np.arange(n)
        # The frozen renderer sees our sampled layout code and overlap only.
        c,o=inputs(codes,overlaps,ids,ids,np.full(n,16),np.zeros(n,int),iy,ix,10.)
        ls,h=self.renderer(c,o)
        free=self.renderer.material(ls,h).numpy().reshape(n,64,12,4,4)
        free=(10*free.transpose(0,1,3,2,4)).reshape(n,256,48)
        patches=np.concatenate([overlaps,free],axis=2)
        return [(tile,{"sample_index":i,"code_id":int(mode[i]),"mode_probability":float(prob[mode[i]]),
                       "latent_seed":int(seed),"standard_normal_latent":noise[i].tolist(),
                       "normalized_shape_factor":normalized[i].tolist(),"conditional_mean_sample":i==0})
                for i,tile in enumerate(patches)]


def validation_stats(net,x,label,counts):
    with torch.no_grad():
        logit=torch.cat([net.next_mode(net.history(inp)) for inp in x.split(512)])
    marginal=counts.float()/counts.sum()
    return {"conditional_layout_nll_nats":float(F.cross_entropy(logit,label)),
            "marginal_layout_nll_nats":float(-marginal[label].log().mean()),
            "conditional_top1_accuracy":float((logit.argmax(1)==label).float().mean()),
            "marginal_top1_accuracy":float((label==counts.argmax()).float().mean())}


def train():
    torch.set_num_threads(2);torch.manual_seed(SEED)
    begin=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(DATA/"splits.npz") as f:
        tr=np.sort(f["train"]);va=np.sort(f["validation"])
        assert not np.intersect1d(tr,va).size and 1003 not in tr
    maps=np.load(DATA/"heightmaps_uint8.npy",mmap_mode="r")
    x,code=sequences(maps,tr);vx,vcode=sequences(maps,va)
    print("Causal source patch features ready",x.shape,flush=True)
    book,label,coeff=fit_codebook(code)
    vl=squared_dist(signature(vcode),book["centers"]).argmin(1)
    net=TransitionNet()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.002)
    epochs=35;lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
    epoch_log=[]
    for epoch in range(1,epochs+1):
        net.train();los=0.
        for ix in torch.randperm(len(x)).split(256):
            state=net.history(x[ix]);logits=net.next_mode(state)
            mu,logsd=net.gaussian(state,label[ix])
            objective=F.cross_entropy(logits,label[ix],label_smoothing=.015)
            shape_nll=(.5*((coeff[ix]-mu)*(-logsd).exp()).square()+logsd).mean()
            loss=objective+.55*shape_nll
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5)
            opt.step();los+=float(loss.detach())*len(ix)
        lr.step();net.eval()
        stats=validation_stats(net,vx,vl,book["counts"])
        epoch_log.append({"epoch":epoch,"training_loss":los/len(x),**stats})
        if epoch==1 or epoch%5==0:
            print("epoch",epoch,"validation code cross-entropy",round(stats["conditional_layout_nll_nats"],3),flush=True)
    renderer=RENDER_DIR/"layout.pt"
    data={"transition_net":net.state_dict(),"book":book,"renderer":str(renderer),
          "renderer_sha256":hashlib.sha256(renderer.read_bytes()).hexdigest()}
    tmp=OUT/"proposer.writing";torch.save(data,tmp);tmp.replace(OUT/"proposer.pt")
    proposer=LearnedProposer.load()
    probes=[]
    for family in range(7):
        idx=int(va[va//1000==family][0]);prefix=maps[idx,:,:112].astype(np.float32)*(10/255)
        result=proposer.propose(prefix,24,seed=SEED+family)
        tiles=np.stack([r[0] for r in result]);modes=[r[1]["code_id"] for r in result]
        np.testing.assert_array_equal(tiles[:,:,:16],np.broadcast_to(prefix[:,-16:],(24,256,16)))
        free=tiles[:,:,16:]
        pair_distance=np.mean([np.abs(free[i]-free[j]).mean() for i in range(24) for j in range(i)])
        probes.append({"validation_id":idx,"distinct_24_tiles":len({t.tobytes() for t in free}),
                       "distinct_24_coarse_modes":len(set(modes)),"mean_pairwise_height_mae_mm":float(pair_distance)})
    # Retain identical final 16 columns and shuffle only the earlier observed history.
    swap=vx.clone()
    for phase in range(4):
        indices=torch.arange(phase,len(swap),4);swap[indices,:1024]=vx[indices.roll(1),:1024]
    swapped=validation_stats(net,swap,vl,book["counts"])
    report={"train_shapes":len(tr),"train_transitions":len(label),"validation_shapes":len(va),
            "validation_transitions":len(vl),"starts":WIDTHS,"frozen_epochs":epochs,"train_seed":SEED,
            "conditional_inputs":"Complete committed prefix pooled to 32x16 occupancy and height, final 16 columns at 64x4 occupancy/height, and width. No flow or target patch at inference.",
            "model":"Training-only 128-mode spatial codebook (cluster medoids) plus 10 fitted continuous signed-outline/height residual factors per mode. A neural mixture-density model learns next mode and residual Gaussian given committed sequence. Sampled layouts pass to frozen learned native renderer.",
            "geometry_validation_only":True,"performance_labels_used":False,"validation":stats,
            "earlier_history_shuffled_keep_overlap":swapped,"history":epoch_log,"diversity":probes,
            "renderer_sha256":data["renderer_sha256"],"elapsed_seconds":time.monotonic()-begin,
            "checkpoint_sha256":hashlib.sha256((OUT/"proposer.pt").read_bytes()).hexdigest()}
    tmp=OUT/"validation.writing";tmp.write_text(json.dumps(report,indent=2),encoding="utf-8")
    tmp.replace(OUT/"validation.json")
    print("Frozen proposer",report["checkpoint_sha256"],stats,flush=True)


if __name__=="__main__":
    train()
