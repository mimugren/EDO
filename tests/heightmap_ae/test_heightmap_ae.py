import os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/heightmap_ae'))
from generate import FAMILIES,generate_sample,gate_height
from model import HeightmapAE,reconstruction_loss

class HeightmapTests(unittest.TestCase):
    def test_continuous_single_channel_and_reproducibility(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                a=generate_sample(64,family,20261109)
                np.testing.assert_array_equal(a,generate_sample(64,family,20261109))
                self.assertEqual(a.shape,(64,64));self.assertEqual(a.dtype,np.float32)
                self.assertTrue(np.isfinite(a).all());self.assertGreater(a.max(),0)
                self.assertGreaterEqual(a.min(),0);self.assertLessEqual(a.max(),1)
                self.assertTrue(np.any((a>0)&(a<1)))
                self.assertTrue(np.all(a[:2]==0));self.assertTrue(np.all(a[:,:2]==0))
    def test_gate_preserves_heights_above_threshold(self):
        a=np.array([0,.001,.049,.05,.21,.78,1],dtype=np.float32)
        b=gate_height(a,.05)
        np.testing.assert_array_equal(b[:3],np.zeros(3))
        np.testing.assert_array_equal(b[3:],a[3:])
        np.testing.assert_array_equal(gate_height(a,0),a)
        with self.assertRaises(ValueError):gate_height(a,-.1)
    def test_cpu_autoencoder_forward_backward(self):
        self.assertIsNone(torch.version.cuda)
        torch.set_num_threads(2)
        m=HeightmapAE(64,128).to('cpu');x=torch.rand(2,1,64,64,device='cpu')
        z=m.encode(x);y=m.decode(z)
        self.assertEqual(tuple(z.shape),(2,128));self.assertEqual(y.shape,x.shape)
        self.assertTrue(bool(((y>=0)&(y<=1)).all()))
        loss=reconstruction_loss(y,x);loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

if __name__=='__main__':unittest.main()
