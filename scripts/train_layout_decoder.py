"""Learn a native-raster geometry renderer from a 4x4 pooled layout and 16 upstream columns."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/pattern256_20261208/data"
OUTPUT = ROOT / "outputs/pattern256_20261208/layout_search/model"
WIDTHS = np.array((64,112,160,208))
SEED = 130826
ROW_OFFSETS = np.array((-4,-2,0,1,2,3,5,7))
COL_OFFSETS = np.array((16,8,4,1))
NB = np.array((-1,0,1))


def layout_codes(height, scale):
    """Encode each 4x4 group as occupied area fraction and mean occupied height."""
    b,h,w = height.shape
    blocks = height.reshape(b,h//4,4,w//4,4)
    count = np.count_nonzero(blocks,axis=(2,4))
    mean_solid = blocks.sum(axis=(2,4),dtype=np.float64)/(scale*np.maximum(count,1))
    return np.stack((count/16,mean_solid),axis=-1).astype(np.float32)


def inputs(layout, raster, ids, raw_ids, starts, guide_origin, iy, ix, height_scale):
    """Use a 3x3 coarse neighborhood and upstream native geometry only."""
    near_y = np.clip(iy[:,:,None,None]+NB[None,None,:,None],0,63)
    near_x = np.clip(ix[:,:,None,None]+NB[None,None,None,:],0,11)
    codes = layout[ids[:,None,None,None],near_y,guide_origin[:,None,None,None]+near_x]
    rows = np.clip(4*iy[:,:,None,None]+ROW_OFFSETS[None,None,:,None],0,255)
    cols = starts[:,None,None,None]-COL_OFFSETS[None,None,None,:]
    obs = raster[raw_ids[:,None,None,None],rows,cols].astype(np.float32)/height_scale
    coords = np.stack((iy/63,ix/11),axis=2).astype(np.float32)
    shape=iy.shape
    coarse = np.concatenate((codes.reshape(*shape,-1).astype(np.float32),coords),axis=2)
    return torch.from_numpy(coarse),torch.from_numpy(obs.reshape(*shape,-1))


class LayoutDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layout_net=nn.Sequential(nn.Linear(20,96),nn.SiLU(),nn.Linear(96,80))
        self.overlap_net=nn.Sequential(nn.Linear(32,48),nn.SiLU(),nn.Linear(48,80))
        self.decoder=nn.Sequential(nn.SiLU(),nn.Linear(80,96),nn.SiLU(),nn.Linear(96,32))

    def forward(self,coarse,overlap,keep=None):
        local=self.overlap_net(overlap)
        if keep is not None:
            local=local*keep
        out=self.decoder(self.layout_net(coarse)+local)
        logits,heights=out.chunk(2,dim=-1)
        return logits,heights.sigmoid()

    @classmethod
    def load(cls,checkpoint):
        ckpt=torch.load(checkpoint,map_location="cpu",weights_only=True)
        model=cls()
        model.load_state_dict(ckpt["weights"])
        return model.eval()

    @staticmethod
    def material(logits,heights):
        return (logits>=0)*torch.round(heights.clamp(0,1)*255)/255

    @torch.no_grad()
    def decode(self,context_mm,guide_mm):
        guide=np.asarray(guide_mm,dtype=np.float32)
        single=guide.ndim==2
        if single:
            guide=guide[None]
        context=np.asarray(context_mm,dtype=np.float32)
        if context.ndim==2:
            context=np.broadcast_to(context,(len(guide),256,16))
        if guide.ndim!=3 or guide.shape[1:]!=(256,48) or context.shape!=(len(guide),256,16):
            raise ValueError("Expected one 256x16 overlap or one per 256x48 guide")
        for a in (guide,context):
            if not np.isfinite(a).all() or a.min()<0 or a.max()>10.0001:
                raise ValueError("Heights must be finite and in 0..10 mm")
        coarse=layout_codes(guide,10.)
        ids=np.arange(len(guide))
        iy,ix=np.divmod(np.arange(64*12),12)
        iy=np.broadcast_to(iy,(len(guide),len(iy)))
        ix=np.broadcast_to(ix,iy.shape)
        c,o=inputs(coarse,context,ids,ids,np.full(len(guide),16),np.zeros(len(guide),int),iy,ix,10.)
        logits,h=self(c,o)
        values=self.material(logits,h).numpy().reshape(-1,64,12,4,4)
        result=10*values.transpose(0,1,3,2,4).reshape(-1,256,48)
        return result[0] if single else result


class Samples:
    def __init__(self,maps,original_ids):
        self.maps=maps
        self.ids=np.asarray(original_ids)
        self.codes=np.empty((len(self.ids),64,64,2),np.float16)
        for a in range(0,len(self.ids),48):
            group=self.ids[a:a+48]
            self.codes[a:a+len(group)]=layout_codes(maps[group],255)
        self.n=len(self.ids)*len(WIDTHS)

    def random_cells(self,records,rng,n=16):
        # For half of the draws, prefer a partially occupied bin among three
        # uniform trials so native within-bin boundaries get frequent updates.
        iy=rng.integers(0,64,(len(records),n,3));ix=rng.integers(0,12,iy.shape)
        shape,stage=np.divmod(records,len(WIDTHS))
        occ=self.codes[shape[:,None,None],iy,WIDTHS[stage,None,None]//4+ix,0]
        choose=np.argmax((occ>0)&(occ<1),axis=2)
        choose[:,n//2:]=0
        return (np.take_along_axis(a,choose[:,:,None],axis=2)[:,:,0] for a in (iy,ix))

    def batch(self,records,iy,ix):
        shape,stage=np.divmod(records,len(WIDTHS))
        start=WIDTHS[stage]
        raw_id=self.ids[shape]
        c,o=inputs(self.codes,self.maps,shape,raw_id,start,start//4,iy,ix,255.)
        rows=4*iy[:,:,None,None]+np.arange(4)[None,None,:,None]
        cols=start[:,None,None,None]+4*ix[:,:,None,None]+np.arange(4)[None,None,None,:]
        raw=self.maps[raw_id[:,None,None,None],rows,cols]
        target=torch.from_numpy(raw.astype(np.float32).reshape(*ix.shape,16)/255)
        return c,o,target


@torch.no_grad()
def evaluate(model, dataset, records):
    sums=np.zeros(5)
    grid_y,grid_x=np.divmod(np.arange(64*12),12)
    for a in range(0,len(records),8):
        b=records[a:a+8]
        iy=np.broadcast_to(grid_y,(len(b),768));ix=np.broadcast_to(grid_x,iy.shape)
        c,o,target=dataset.batch(b,iy,ix)
        logits,h=model(c,o)
        out=model.material(logits,h)
        # Features 8 and 9 describe the central coarse bin before adding coordinates.
        baseline=(c[:,:,8:9]>=.5)*c[:,:,9:10]
        sums += [float((out-target).abs().sum()),float((baseline-target).abs().sum()),target.numel(),
                 float(((out>0)&(target>0)).sum()),float(((out>0)|(target>0)).sum())]
    return {"height_mae_mm":10*sums[0]/sums[2],"nearest_bin_mae_mm":10*sums[1]/sums[2],
            "occupancy_iou":sums[3]/max(1,sums[4]),"scored_native_pixels":int(sums[2]),
            "patches":len(records)}


def save_json(path,data):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def train(out,data,epochs):
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    start=time.monotonic()
    with np.load(data/"splits.npz") as split:
        tr=np.sort(split["train"]);va=np.sort(split["validation"])
        if np.intersect1d(tr,va).size or 1003 in tr or 1003 in va:
            raise ValueError("Contaminated split")
    maps=np.load(data/"heightmaps_uint8.npy",mmap_mode="r")
    training=Samples(maps,tr);validation=Samples(maps,va)
    monitored=np.concatenate([rng.choice(np.flatnonzero(va//1000==f),8,replace=False) for f in range(7)])
    monitor=(monitored[:,None]*4+np.arange(4)).reshape(-1)
    model=LayoutDecoder()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0003)
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        order=rng.permutation(training.n)
        loss_sum=0.
        for a in range(0,len(order),128):
            b=order[a:a+128]
            iy,ix=training.random_cells(b,rng)
            c,o,target=training.batch(b,iy,ix)
            keep=(torch.rand(len(b),1,1)>=.15).float()
            logits,h=model(c,o,keep)
            solid=target>0
            loc=F.binary_cross_entropy_with_logits(logits,solid.float())
            val=F.smooth_l1_loss(h,target,beta=.03,reduction="none")
            loss=loc+2*(val*solid).sum()/solid.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum+=float(loss.detach())*len(b)
        lr.step()
        metrics=evaluate(model.eval(),validation,monitor)
        history.append({"epoch":epoch,"training_loss":loss_sum/len(order),**metrics})
        tmp=out/"layout.tmp"
        torch.save({"weights":model.state_dict(),"bin_size":4,"input_guide_shape":[64,12,2],
                    "context_shape":[256,16],"output_shape":[256,48]},tmp)
        tmp.replace(out/"layout.pt")
        report={"train_source_ids":len(tr),"validation_source_ids":len(va),"train_transitions":training.n,
                "source_positions":WIDTHS.tolist(),"native_mm_max":10,"seed":SEED,"device":"cpu",
                "observed_overlap_shape":[256,16],"free_raster_shape":[256,48],
                "layout_code_shape":[64,12,2],"native_bin_shape":[4,4],
                "code_channels":["fraction of occupied pixels","mean height of occupied pixels"],
                "context_dropout":0.15,"training":"Same-source adjacent patches. Context embedding randomly disabled for 15% of training patches to reduce dependence on upstream morphology when guide changes. No cross-source target synthesis.",
                "scope":"Training/validation reconstruct native geometry given the original coarse layout. No thermal/pressure/novelty or candidate ordering is implied.",
                "fixed_epochs":epochs,"completed_epochs":epoch,"epochs":history,
                "elapsed_seconds":time.monotonic()-start}
        save_json(out/"training.json",report)
        if epoch==1 or epoch%4==0 or epoch==epochs:
            print(f"epoch {epoch}/{epochs} | guided validation MAE {metrics['height_mae_mm']:.3f} mm",flush=True)
    report["full_validation"]=evaluate(model,validation,np.arange(validation.n))
    report["elapsed_seconds"]=time.monotonic()-start
    save_json(out/"training.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    parser.add_argument("--epochs",type=int,default=20)
    args=parser.parse_args()
    torch.set_num_threads(2)
    train(args.out,args.data,args.epochs)
