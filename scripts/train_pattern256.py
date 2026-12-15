"""Train a native-raster conditional VAE for overlapping 256 x 64 heightmap tiles."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RUN = Path(__file__).resolve().parents[1] / "outputs/pattern256_20261208"
WIDTHS = (64, 112, 160, 208)
NEXT = 48
OVERLAP = 16
LATENT = 10
SEED = 120826
DY = np.array([-20, -12, -6, -2, -1, 0, 1, 2, 6, 12, 20])
DX = np.array([1, 2, 3, 4, 6, 8, 10, 13, 16])
HERE = int(np.flatnonzero(DY==0)[0])*len(DX)
LOCAL = len(DX)*len(DY)+1


def put_json(path, obj):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save(model, path):
    tmp = path.with_suffix(".tmp")
    torch.save({"weights":model.state_dict(),"native_size":256,
                "patch_width":64,"stride":48,"left_overlap":16}, tmp)
    tmp.replace(path)


def local_features(maps, ids, widths, rows, divisor):
    """Gather only points at x < current width, at native (unpooled) resolution."""
    yy = np.clip(rows[:,:,None,None] + DY[None,None,:,None], 0, 255)
    xx = widths[:,None,None,None] - DX[None,None,None,:]
    h = maps[ids[:,None,None,None], yy, xx].astype(np.float32) / divisor
    loc = (rows.astype(np.float32)/255)[:,:,None]
    return torch.from_numpy(np.concatenate((h.reshape(*rows.shape,-1),loc),axis=2))


def global_features(overlap, divisor):
    """Use all 16 observed columns. No stage, source ID, or older history enters."""
    b = len(overlap)
    pooled = overlap.reshape(b,16,16,OVERLAP).mean(2,dtype=np.float32)
    return pooled.reshape(b,-1)/divisor


class Sequences:
    def __init__(self, maps, original_ids):
        self.maps = maps
        self.ids = np.repeat(original_ids,len(WIDTHS))
        self.widths = np.tile(WIDTHS,len(original_ids))
        self.context = torch.empty(len(self.ids),256)
        self.future = torch.empty(len(self.ids),192)
        for a in range(0,len(original_ids),64):
            group=original_ids[a:a+64]
            raw=maps[group]
            for j,w in enumerate(WIDTHS):
                positions = np.arange(a,a+len(group))*len(WIDTHS)+j
                self.context[positions] = torch.from_numpy(global_features(raw[:,:,w-OVERLAP:w],255))
                nxt = raw[:,:,w:w+NEXT].reshape(len(group),16,16,12,4)
                compressed = nxt.mean((2,4),dtype=np.float32).reshape(len(group),-1)/255
                self.future[positions] = torch.from_numpy(compressed)

    def batch(self, records, rows):
        ids, widths = self.ids[records],self.widths[records]
        loc = local_features(self.maps,ids,widths,rows,255)
        xx = widths[:,None,None] + np.arange(NEXT)[None,None,:]
        labels = self.maps[ids[:,None,None],rows[:,:,None],xx]
        target = torch.from_numpy(labels.astype(np.float32)/255)
        return self.context[records],loc,self.future[records],target


class PatternModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(256,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
        self.prior = nn.Linear(48,2*LATENT)
        self.posterior = nn.Sequential(nn.Linear(48+192,96),nn.SiLU(),nn.Linear(96,2*LATENT))
        self.row_encoder = nn.Sequential(nn.Linear(LOCAL,96),nn.SiLU(),nn.Linear(96,64))
        self.condition = nn.Linear(48+LATENT,64)
        self.decoder = nn.Sequential(nn.SiLU(),nn.Linear(64,96),nn.SiLU(),nn.Linear(96,2*NEXT))

    @classmethod
    def load(cls,path):
        ckpt=torch.load(path,map_location="cpu",weights_only=True)
        model=cls()
        model.load_state_dict(ckpt["weights"])
        return model.eval()

    def distribution(self,raw):
        mu,lv=raw.chunk(2,dim=-1)
        return mu,lv.clamp(-7,4)

    def decode(self,c,loc,z):
        condition=self.condition(torch.cat([c,z],dim=1))[:,None]
        encoded=self.row_encoder(loc)+condition
        logit,height_logits=self.decoder(encoded).chunk(2,dim=-1)
        return logit,height_logits.sigmoid()

    def prior_prediction(self,context,loc,eps=None):
        c=self.context(context)
        mu,lv=self.distribution(self.prior(c))
        z=mu if eps is None else mu+(lv/2).exp()*eps
        return self.decode(c,loc,z)

    def loss(self,context,loc,future,target,beta):
        c=self.context(context)
        p,pv=self.distribution(self.prior(c))
        q,qv=self.distribution(self.posterior(torch.cat([c,future],dim=1)))
        z=q+(qv/2).exp()*torch.randn_like(q)
        logits,h=self.decode(c,loc,z)
        solid=target>0
        occ=F.binary_cross_entropy_with_logits(logits,solid.float())
        value=F.smooth_l1_loss(h,target,beta=.04,reduction="none")
        height=(value*solid).sum()/solid.sum().clamp_min(1)
        kl=.5*(pv-qv+(qv-pv).exp()+(q-p).square()*(-pv).exp()-1).mean()
        return occ + 1.5*height + beta*kl, kl.detach()

    def geometry_inputs(self,context16):
        original=np.asarray(context16)
        p=np.asarray(original,dtype=np.float32)
        if p.shape!=(256,OVERLAP):
            raise ValueError("Expected a 256-row by 16-column observed overlap")
        if not np.isfinite(p).all() or p.min()<0 or p.max()>10.0001:
            raise ValueError("Pattern heights must be finite and in 0..10 mm")
        w=p.shape[1]
        c=torch.from_numpy(global_features(p[None],10))
        l=local_features(p[None],np.array([0]),np.array([w]),np.arange(256)[None],10)
        return original,c,l

    @torch.no_grad()
    def propose(self,context16,n=24,seed=SEED):
        if n<1:
            raise ValueError("n must be positive")
        p,c,l=self.geometry_inputs(context16)
        eps=torch.randn(n,LATENT,generator=torch.Generator().manual_seed(int(seed)))
        eps[0]=0
        lo,h=self.prior_prediction(c.expand(n,-1),l.expand(n,-1,-1),eps)
        interior=self.material(lo,h).numpy()*10
        overlap=np.broadcast_to(p[None,:,-OVERLAP:],(n,256,OVERLAP))
        tiles=np.concatenate([overlap,interior],axis=2)
        return [(tile,{"latent_index":i,"latent_seed":int(seed),"prior_mean_sample":i==0,
                       "standard_normal_latent":eps[i].tolist()}) for i,tile in enumerate(tiles)]

    @staticmethod
    def material(logit,h):
        # Same 8-bit height lattice as the native synthetic source.
        return (logit>=0)*torch.round(h.clamp(0,1)*255)/255

    def predict(self,context16):
        return self.propose(context16,n=1)[0][0]


@torch.no_grad()
def evaluate(model,ds,records):
    totals=np.zeros(5)
    all_rows=np.arange(256)
    for a in range(0,len(records),12):
        b=records[a:a+12]
        rows=np.broadcast_to(all_rows,(len(b),256))
        ctx,loc,_,target=ds.batch(b,rows)
        lo,h=model.prior_prediction(ctx,loc)
        pred=model.material(lo,h)
        delta=(pred-target).abs()
        carry=loc[:,:,HERE:HERE+1]
        true=target>0
        totals += [float(delta.sum()),float((carry-target).abs().sum()),target.numel(),
                   float(((pred>0)&true).sum()),float(((pred>0)|true).sum())]
    return {"mae_mm":10*totals[0]/totals[2],"carry_last_mae_mm":10*totals[1]/totals[2],
            "solid_iou":totals[3]/max(1,totals[4]),"scored_pixels":int(totals[2]),
            "n_transitions":len(records)}


def edge_reachable(occupied,column):
    reached=np.zeros_like(occupied)
    reached[:,column]=occupied[:,column]
    while True:
        update=reached.copy()
        update[1:] |= reached[:-1]
        update[:-1] |= reached[1:]
        update[:,1:] |= reached[:,:-1]
        update[:,:-1] |= reached[:,1:]
        update &= occupied
        if np.array_equal(update,reached):
            return reached
        reached=update


def verify_sampling(out,data):
    """Test generation itself on overlaps only; never read their future targets."""
    model=PatternModel.load(out/"geometry.pt")
    shapes=np.load(data/"heightmaps_uint8.npy",mmap_mode="r")
    with np.load(data/"splits.npz") as s:
        val=np.sort(s["validation"])
    ids=[int(val[val//1000==family][0]) for family in range(7)]
    results=[]
    for idx in ids:
        # The model API consumes exactly this observation, in physical mm.
        context=shapes[idx,:,96:112].astype(np.float64)*10/255
        proposals=model.propose(context,n=24,seed=SEED)
        history=np.full((256,112),3.125,dtype=np.float64)
        history[:,-16:]=context
        repeated=model.propose(history[:,-16:],n=24,seed=SEED)
        birth=ending=first_start=first_end=0
        distinct=set()
        for (tile,meta),(repeat,other) in zip(proposals,repeated):
            np.testing.assert_array_equal(tile[:,:16],context)
            np.testing.assert_array_equal(tile,repeat)
            assert meta==other
            interior=tile[:,16:]
            distinct.add(interior.tobytes())
            zone=tile[:,15:]>0
            from_left=edge_reachable(zone,0)
            from_right=edge_reachable(zone,-1)
            birth+=int(np.any(zone[:,1:] & ~from_left[:,1:]))
            ending+=int(np.any(zone[:,0] & ~from_right[:,0]))
            first_start+=int(np.any(~zone[:,0] & zone[:,1]))
            first_end+=int(np.any(zone[:,0] & ~zone[:,1]))
        results.append({"source_index":idx,"unique_free_tiles":len(distinct),
                        "candidates_with_component_disconnected_from_overlap":birth,
                        "candidates_with_seam_component_ending_before_right_edge":ending,
                        "candidates_starting_occupied_rows_at_first_free_column":first_start,
                        "candidates_ending_occupied_rows_at_first_free_column":first_end})
    report={"validation_contexts":ids,"candidates_per_context":24,"seed":SEED,
            "exact_overlap_and_repeatability":True,
            "topology":"4-neighbor connectivity in [final overlap column + 48 generated columns]",
            "note":"Generation diagnostics on seven prescribed validation overlaps; no objective selects these candidates.",
            "records":results}
    put_json(out/"generation_checks.json",report)
    return report


def train_geometry(out,data,epochs):
    rng=np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    out.mkdir(parents=True,exist_ok=True)
    maps=np.load(data/"heightmaps_uint8.npy",mmap_mode="r")
    if maps.shape!=(7000,256,256) or maps.dtype!=np.uint8:
        raise ValueError("Expected native [7000,256,256] uint8 source")
    with np.load(data/"splits.npz") as split:
        train_ids=np.sort(split["train"]); val_ids=np.sort(split["validation"])
        if np.intersect1d(train_ids,val_ids).size or 1003 in train_ids or 1003 in val_ids:
            raise ValueError("Contaminated original geometry split")
    start=time.monotonic()
    train=Sequences(maps,train_ids);val=Sequences(maps,val_ids)
    # Fixed family-stratified validation for monitoring. Freeze the final scheduled epoch.
    select_ids=np.concatenate([rng.choice(val_ids[val_ids//1000==k],10,replace=False) for k in range(7)])
    development=np.flatnonzero(np.isin(val.ids,select_ids))
    model=PatternModel()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00025)
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        order=rng.permutation(len(train.ids))
        objective=kl_sum=0.
        for a in range(0,len(order),128):
            b=order[a:a+128]
            rows=rng.integers(0,256,size=(len(b),12))
            ctx,loc,fut,target=train.batch(b,rows)
            loss,kl=model.loss(ctx,loc,fut,target,.014*min(1,epoch/4))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),4)
            opt.step()
            objective+=float(loss.detach())*len(b);kl_sum+=float(kl)*len(b)
        lr.step()
        met=evaluate(model.eval(),val,development)
        rec={"epoch":epoch,"training_loss":objective/len(order),"kl_per_dim":kl_sum/len(order),**met}
        history.append(rec)
        save(model,out/"geometry.pt")
        report={"training_shapes":len(train_ids),"validation_shapes":len(val_ids),
                "training_transitions":len(train.ids),"widths":list(WIDTHS),
                "supervised_interior_shape":[256,NEXT],"random_training_rows_per_transition_per_epoch":12,
                "exact_overlap_columns":OVERLAP,"monitoring_shapes":len(select_ids),"seed":SEED,
                "trained_epochs":epoch,"epochs":history,"elapsed_seconds":time.monotonic()-start,
                "model":"Native-resolution conditional Gaussian VAE with joint pattern-level latent, binary occupancy and occupied height heads. Input only the 16 observed columns. No flow or physical-performance objectives."}
        put_json(out/"geometry_training.json",report)
        print(f"epoch {epoch}/{epochs} 280-transition validation MAE {met['mae_mm']:.3f} mm; carry {met['carry_last_mae_mm']:.3f}",flush=True)
    best_model=PatternModel.load(out/"geometry.pt")
    report["full_validation"]=evaluate(best_model,val,np.arange(len(val.ids)))
    report["per_width_validation"]={str(w):evaluate(best_model,val,np.flatnonzero(val.widths==w)) for w in WIDTHS}
    report["elapsed_seconds"]=time.monotonic()-start
    put_json(out/"geometry_training.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=RUN/"data")
    parser.add_argument("--out",type=Path,default=RUN/"overlap_model")
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--verify-sampling",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.verify_sampling:
        verify_sampling(args.out,args.data)
    else:
        train_geometry(args.out,args.data,args.epochs)
