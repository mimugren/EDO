import sys
from pathlib import Path
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/heightmap_ae'))
from model import DeblurredHeightmapAE, load_model
from train_deblur import loss_fn


class DeblurTests(unittest.TestCase):
    def test_identity_initialization_and_latent_only_decode(self):
        torch.set_num_threads(2)
        model=DeblurredHeightmapAE().eval()
        x=torch.rand(2,1,64,64)
        with torch.no_grad():
            z=model.encode(x)
            self.assertTrue(torch.equal(model.decode(z),model.ae.decode(z)))
            self.assertTrue(torch.equal(model(x),model.decode(z)))

    def test_final_loss_trains_refiner_then_ae(self):
        model=DeblurredHeightmapAE();model.ae.requires_grad_(False)
        x=torch.rand(2,1,64,64)
        loss_fn(model(x),x,{'mse_weight':1.,'gradient_weight':.3}).backward()
        self.assertTrue(all(p.grad is None for p in model.ae.parameters()))
        self.assertGreater(float(model.refiner[-1].weight.grad.abs().sum()),0)
        model.zero_grad(set_to_none=True);model.ae.requires_grad_(True)
        loss_fn(model(x),x,{'mse_weight':1.,'gradient_weight':.3}).backward()
        self.assertGreater(float(model.ae.to_latent.weight.grad.abs().sum()),0)

    def test_checkpoint_model_dispatch_and_output_range(self):
        model=DeblurredHeightmapAE()
        state={'model_type':'ae_with_deblur','resolution':64,'config':{'training':{'latent_dim':128},'deblur':{'channels':8}},'model':model.state_dict()}
        restored=load_model(state).eval()
        x=torch.rand(2,1,64,64)
        with torch.no_grad():
            a=model(x);b=restored(x)
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(bool(((b>=0)&(b<=1)).all()))


if __name__=='__main__':unittest.main()
