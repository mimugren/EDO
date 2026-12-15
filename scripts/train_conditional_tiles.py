"""Train and sample a conditional next-heightmap-tile VAE on serial CPU."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sequential_tile_model import DATA, coarse_mm

OUT = DATA.parents[1] / "outputs/trained_sequential_tiles_20261208/model"
LATENT = 8
RNG_SEED = 41208
FLOW_DIM = 12


def inputs(prefix):
    p = np.asarray(prefix, dtype=np.float32)
    if p.ndim == 2:
        p = p[None]
    batch, rows, w = p.shape
    if rows != 16 or not 1 <= w <= 12 or not np.isfinite(p).all():
        raise ValueError("Expected finite [batch,16,1..12] committed prefix")
    pad = np.zeros((batch, 16, 12), dtype=np.float32)
    pad[:, :, -w:] = p / 10
    mask = np.zeros((batch, 12), dtype=np.float32)
    mask[:, -w:] = 1
    return torch.from_numpy(np.concatenate((pad.reshape(batch,-1), mask), axis=1))


def flow_features(velocity, z_mm):
    u = np.asarray(velocity, dtype=np.float32)
    if u.ndim != 3 or u.shape[1:] != (16, 3):
        raise ValueError("Velocity must have dimensions [nz,16,3]")
    z = np.arange(len(u)) + 0.5 if z_mm is None else np.asarray(z_mm)
    if z.shape != (len(u),) or not np.all(np.diff(z) > 0):
        raise ValueError("z_mm must increase from the base")
    feat = []
    valid = np.isfinite(u).all(axis=2)
    if not valid.any():
        raise ValueError("Empty flow plane")
    for lo, hi in ((0,4), (4,8), (8,np.inf)):
        band = (z >= lo) & (z < hi)
        if not band.any():
            raise ValueError("Velocity plane must sample the three height bands")
        good = valid[band]
        denom = np.maximum(1, good.sum(axis=0))
        avg = np.where(good[:,:,None], u[band], 0).sum(axis=0) / denom[:,None]
        feat.extend((avg, good.mean(axis=0)[:,None]))
    return torch.from_numpy(np.concatenate(feat, axis=1).astype(np.float32))


class ConditionalTiles(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(204,160),nn.SiLU(),nn.Linear(160,96),nn.SiLU())
        self.prior = nn.Linear(96, 2*LATENT)
        self.posterior = nn.Sequential(nn.Linear(96 + 48,80),nn.SiLU(),nn.Linear(80,2*LATENT))
        self.decoder = nn.Sequential(nn.Linear(96 + LATENT,160),nn.SiLU(),nn.Linear(160,128),
                                     nn.SiLU(),nn.Linear(128,48))
        # Shared row-wise residual, learned only from observed prefix CFD pairs.
        self.adapter = nn.Linear(FLOW_DIM, 3, bias=False)
        nn.init.zeros_(self.adapter.weight)
        self.register_buffer("flow_mean", torch.zeros(FLOW_DIM))
        self.register_buffer("flow_sd", torch.ones(FLOW_DIM))

    def distribution(self, x):
        mu, raw = x.chunk(2, dim=-1)
        return mu, raw.clamp(-7,4)

    def reconstruct(self, x, c, z):
        seam = x[:,:192].reshape(-1,16,12)[:,:,-1:]
        delta = self.decoder(torch.cat((c, z),dim=1)).reshape(-1,16,3)
        return seam + delta

    def objective(self, x, target, beta):
        c = self.context(x)
        p, pv = self.distribution(self.prior(c))
        q, qv = self.distribution(self.posterior(torch.cat((c,target.flatten(1)),dim=1)))
        z = q + torch.exp(qv/2) * torch.randn_like(q)
        pred = self.reconstruct(x,c,z)
        recon = F.smooth_l1_loss(pred, target, beta=0.05)
        kl = 0.5 * (pv - qv + torch.exp(qv-pv) + (q-p).square()*torch.exp(-pv) - 1).mean()
        return recon + beta * kl, recon.detach(), kl.detach()

    def base_prediction(self, x, eps=None):
        c = self.context(x)
        p,pv = self.distribution(self.prior(c))
        z = p if eps is None else p + (pv/2).exp()*eps
        return self.reconstruct(x,c,z)

    def correction(self, features):
        normalized = ((features - self.flow_mean) / self.flow_sd).clamp(-4,4)
        return self.adapter(normalized)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        model.load_state_dict(ckpt["model"])
        return model.eval()

    @torch.no_grad()
    def _draw(self, prefix_mm, inlet_velocity, z_mm, eps):
        prefix = np.asarray(prefix_mm, dtype=np.float32)
        if prefix.ndim != 2:
            raise ValueError("Expected a single [16,width] prefix")
        x = inputs(prefix).expand(len(eps),-1)
        interior = self.base_prediction(x,eps)
        if inlet_velocity is not None:
            interior += self.correction(flow_features(inlet_velocity,z_mm))[None]
        heights = torch.floor((10*interior).clamp(0,10)+0.5).numpy()
        seam = np.broadcast_to(prefix[:, -1:],(len(eps),16,1))
        return np.concatenate([seam,heights],axis=2)

    def predict(self,prefix_mm,inlet_velocity=None,z_mm=None):
        return self._draw(prefix_mm,inlet_velocity,z_mm,torch.zeros(1,LATENT))[0]

    def propose(self,prefix_mm,inlet_velocity=None,n=16,z_mm=None,seed=RNG_SEED):
        if n < 1:
            raise ValueError("n must be positive")
        g = torch.Generator().manual_seed(int(seed))
        eps = torch.randn((n,LATENT),generator=g)
        eps[0] = 0
        tiles = self._draw(prefix_mm,inlet_velocity,z_mm,eps)
        return [(tile, {"latent_index": i, "latent_seed": int(seed),
                        "standard_normal_latent": v.tolist(),"prior_mean_sample": i==0})
                for i,(tile,v) in enumerate(zip(tiles,eps))]


def examples(maps,ids):
    arr = np.empty((len(ids),16,16),np.uint8)
    for a in range(0,len(ids),256):
        idx = ids[a:a+256]
        arr[a:a+len(idx)] = coarse_mm(maps[idx,0])
    xs,ys=[],[]
    for w in (4,8,12):
        xs.append(inputs(arr[:,:,:w]))
        ys.append(torch.from_numpy(arr[:,:,w+1:w+4].astype(np.float32))/10)
    return torch.cat(xs),torch.cat(ys)


def atomic_json(path,data):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def save_model(model,path):
    tmp=path.with_suffix(".tmp")
    torch.save({"model":model.state_dict()},tmp)
    tmp.replace(path)


@torch.no_grad()
def validate(model,x,y):
    pred=torch.cat([model.base_prediction(b) for b in x.split(512)])
    mm=torch.floor((10*pred).clamp(0,10)+.5)
    return float((mm-10*y).abs().mean()),float((pred-y).abs().mean()*10)


def train_geometry(out,epochs):
    out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(RNG_SEED)
    train_start=time.monotonic()
    maps=np.load(DATA/"heightmaps.npy",mmap_mode="r")
    with np.load(DATA/"splits.npz") as split:
        ids=np.sort(split["train"])
        vids=np.sort(split["validation"])
        assert not set(ids)&set(vids) and 1003 not in ids and 1003 not in vids
    x,y=examples(maps,ids)
    xv,yv=examples(maps,vids)
    model=ConditionalTiles()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0003)
    hist=[]
    best=float("inf")
    best_epoch=0
    baseline=float((xv[:,:192].reshape(-1,16,12)[:,:,-1:]-yv).abs().mean()*10)
    for epoch in range(1,epochs+1):
        model.train()
        sum_recon=sum_kl=0.
        for idx in torch.randperm(len(x)).split(256):
            loss,rec,kl=model.objective(x[idx],y[idx],.006*min(1.,epoch/6))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),4.)
            opt.step()
            sum_recon+=len(idx)*float(rec)
            sum_kl+=len(idx)*float(kl)
        model.eval()
        mae,raw=validate(model,xv,yv)
        hist.append(dict(epoch=epoch,posterior_smooth_l1=sum_recon/len(x),
                         kl_per_dim=sum_kl/len(x),validation_mae_mm=mae,validation_raw_mae_mm=raw))
        if raw<best:
            best=raw
            best_epoch=epoch
            save_model(model,out/"geometry.pt")
        schedule.step()
        report={"method":"CPU conditional VAE, prior/recognition/decoder, training split only",
                "split_source":str(DATA/"splits.npz"),"seed":RNG_SEED,"device":"cpu",
                "widths":[4,8,12],"height_mm_max":10,"fixed_left_columns":1,
                "original_training_ids":len(ids),"original_validation_ids":len(vids),
                "training_transitions":len(x),"validation_transitions":len(xv),
                "validation_previous_column_mae_mm":baseline,"best_epoch":best_epoch,
                "best_validation_mae_mm":hist[best_epoch-1]["validation_mae_mm"],"epochs":hist,
                "elapsed_seconds":time.monotonic()-train_start}
        atomic_json(out/"geometry_training.json",report)
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(f"epoch {epoch}/{epochs}, validation MAE {mae:.3f} mm, persistence {baseline:.3f}",flush=True)


def paired_training_data(rows, original_train, model):
    features, expected, base, identities = [], [], [], []
    source_maps = np.load(DATA/"heightmaps.npy",mmap_mode="r")
    seen = set()
    for row in rows:
        if row["split"] != "train":
            continue
        idx, width = int(row["source_index"]), int(row["prefix_width"])
        if idx not in original_train or idx == 1003 or (idx, width) in seen:
            raise ValueError(f"Invalid/repeated training source {idx}, width {width}")
        seen.add((idx,width))
        with np.load(row["flow_npz"]) as rec:
            prefix = rec["prefix_mm"]
            target = rec["target_tile_mm"]
            source = coarse_mm(source_maps[idx,0])
            np.testing.assert_array_equal(prefix,source[:,:width])
            np.testing.assert_array_equal(target[:,:1],prefix[:,-1:])
            np.testing.assert_array_equal(target[:,1:],source[:,width+1:width+4])
            features.append(flow_features(rec["velocity"],rec["z_mm"]))
            expected.append(torch.from_numpy(target[:,1:].astype(np.float32))/10)
            with torch.no_grad():
                base.append(model.base_prediction(inputs(prefix))[0])
        identities.append({"id":idx,"width":width,"case":row["case"],
                           "case_signature":row["case_signature"],"flow_npz":row["flow_npz"]})
    if len(seen)<2:
        raise ValueError("At least two authentic training pairs are required")
    return torch.stack(features),torch.stack(expected),torch.stack(base),identities


def train_adapter(out,manifest):
    torch.manual_seed(RNG_SEED)
    desc=json.loads(Path(manifest).read_text(encoding="utf-8"))
    with np.load(DATA/"splits.npz") as split:
        train=set(split["train"].tolist())
    model=ConditionalTiles.load(out/"geometry.pt")
    for p in model.parameters():
        p.requires_grad_(False)
    feat,target,base,ids=paired_training_data(desc["records"],train,model)
    model.adapter.weight.requires_grad_(True)
    model.flow_mean.copy_(feat.mean(dim=(0,1)))
    model.flow_sd.copy_(feat.std(dim=(0,1),unbiased=False).clamp_min(.04))
    # Fixed regularization; neither test nor validation targets choose this fit.
    penalty=.10
    opt=torch.optim.Adam(model.adapter.parameters(),lr=.003)
    for _ in range(160):
        prediction = base + model.correction(feat)
        loss=F.smooth_l1_loss(prediction,target,beta=.07) + penalty * model.adapter.weight.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    save_model(model,out/"conditioned.pt")
    with torch.no_grad():
        before=(torch.floor((10*base).clamp(0,10)+.5)-10*target).abs().mean()
        after=base+model.correction(feat)
        mm=torch.floor((10*after).clamp(0,10)+.5)
        report={"flow_training_ids":ids,"n_training_pairs":len(ids),"source_manifest":str(manifest),
                "geometry_checkpoint":str(out/"geometry.pt"),"checkpoint":str(out/"conditioned.pt"),
                "method":"Freeze VAE. Learn a single row-shared 12-to-3 linear residual using true upstream CFD velocities; train on direct continuation labels from source heightmaps.",
                "flow_features":"For heights 0–4, 4–8 and 8+ mm above base: mean Ux,Uy,Uz over fluid samples and valid fraction. Normalize on training pairs only.",
                "heldout_used_in_fit":False,"epochs":160,"loss":"Huber, beta=0.07 normalized height",
                "weight_decay_loss":penalty,"geometry_train_pair_mae_mm":float(before),
                "conditioned_train_pair_mae_mm":float((mm-10*target).abs().mean()),
                "adapter_parameter_count":model.adapter.weight.numel(),"weight_l2":float(model.adapter.weight.norm()),
                "scope":"Supervised continuation of procedural geometry. A CFD profile is a condition, not a thermal performance training label."}
    atomic_json(out/"flow_adapter_training.json",report)
    print(f"flow fit completed, {len(ids)} independent train pairs; parameter L2 {report['weight_l2']:.5f}",flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=OUT)
    ap.add_argument("--epochs",type=int,default=35)
    ap.add_argument("--flow-manifest",type=Path,help="Train only the flow adapter of an existing geometry.pt")
    args=ap.parse_args()
    torch.set_num_threads(2)
    if args.flow_manifest:
        train_adapter(args.output,args.flow_manifest)
    else:
        train_geometry(args.output,args.epochs)


if __name__=="__main__":
    main()
