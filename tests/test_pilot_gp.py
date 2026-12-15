import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pilot_gp import fit,predict,expected_improvement,matern52,loo
from prepare_cfd_pilot import descriptors


class PilotGPTests(unittest.TestCase):
    def test_contact_area_excludes_channel_side_walls(self):
        h=np.ones((64,64));d=descriptors(h)
        self.assertEqual(d['fin_volume_mm3'],400)
        self.assertEqual(d['fluid_solid_area_mm2'],1240)
        self.assertEqual(d['frontal_projected_area_mm2'],20)

    def test_kernel_and_exact_posterior(self):
        x=np.linspace(0,1,7)[:,None];y=np.sin(x[:,0]*2)
        model=fit(x,y);m,s=predict(model,x)
        self.assertLess(float(abs(m-y).max()),.02)
        self.assertTrue(np.isfinite(s).all());self.assertTrue((s>=0).all())
        self.assertEqual(float(matern52(np.array([0.]),1)[0]),1)

    def test_loo_does_not_fit_held_out_target(self):
        x=np.linspace(0,1,5)[:,None];y=np.array([0.,1.,2.,3.,4.])
        a=loo(x,y);other=y.copy();other[2]=1000;b=loo(x,other)
        self.assertEqual(float(a['prediction'][2]),float(b['prediction'][2]))
        self.assertEqual(float(a['std'][2]),float(b['std'][2]))

    def test_ei_limiting_cases(self):
        ei=expected_improvement(np.array([1.,3.,2.]),np.array([0.,0.,1.]),2.)
        np.testing.assert_allclose(ei[:2],[1,0]);self.assertAlmostEqual(ei[2],1/np.sqrt(2*np.pi))


if __name__=='__main__':unittest.main()
