import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/heightmap_ae'))
from train_deblur import mask_loss,loss_fn


class MaskLossTests(unittest.TestCase):
    def setUp(self):
        self.cfg={'threshold':.05,'temperature':.01,'bce_weight':.01,'dice_weight':.05}

    def test_missing_and_spurious_pixels_receive_correct_gradient(self):
        x=torch.tensor([[[[.4,0.]]]])
        y=torch.tensor([[[[.02,.12]]]],requires_grad=True)
        mask_loss(y,x,self.cfg).backward()
        self.assertLess(float(y.grad[0,0,0,0]),0)
        self.assertGreater(float(y.grad[0,0,0,1]),0)
        self.assertGreater(float(mask_loss(y,x,self.cfg).detach()),float(mask_loss(x,x,self.cfg)))

    def test_zero_weights_preserve_old_objective(self):
        x=torch.rand(2,1,8,8);y=torch.rand_like(x)
        cfg={'mse_weight':1.,'gradient_weight':.3}
        old=loss_fn(y,x,cfg)
        cfg['mask_loss']={**self.cfg,'bce_weight':0.,'dice_weight':0.}
        self.assertEqual(float(old),float(loss_fn(y,x,cfg)))

    def test_empty_and_full_targets_have_finite_loss_and_gradient(self):
        for value in (0.,1.):
            x=torch.full((2,1,8,8),value);y=torch.full_like(x,.05,requires_grad=True)
            loss=mask_loss(y,x,self.cfg);loss.backward()
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertTrue(bool(torch.isfinite(y.grad).all()))


if __name__=='__main__':unittest.main()
