import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from make_heightmap_case import mesh_dictionary,quantize_height,load_config


class HeightmapCaseTests(unittest.TestCase):
    def setUp(self):self.cfg=load_config(Path(__file__).resolve().parents[1]/'configs/heightmap_openfoam.json')

    def test_geometry_preserves_pixel_grid_and_domain(self):
        text,edges=mesh_dictionary(self.cfg,64)
        self.assertEqual(len(edges['x'])-1,104);self.assertEqual(len(edges['y'])-1,64);self.assertEqual(len(edges['z'])-1,44)
        self.assertEqual(text.count('hex ('),6)
        self.assertEqual((edges['x'][-1],edges['y'][-1],edges['z'][-1]),(60,20,22))
        xs=np.array(edges['x']);active=xs[(xs>=10)&(xs<=30)]
        np.testing.assert_allclose(np.diff(active),.3125)

    def test_quantization_bound_and_zero_preservation(self):
        h=np.linspace(0,1,4096).reshape(64,64)
        q=quantize_height(h,self.cfg)
        self.assertLessEqual(float(abs(q-h*10).max()),.25)
        self.assertEqual(q[0,0],0)
        self.assertTrue(np.all(q[h>=.05]>0))

    def test_localized_patch_preserves_baseline_grid(self):
        _, baseline = mesh_dictionary(self.cfg, 32)
        dictionary, localized = mesh_dictionary(self.cfg, 32, localized_heater=True)
        for axis in baseline:
            np.testing.assert_allclose(baseline[axis], localized[axis])
        self.assertIn('unheatedBase', dictionary)
        self.assertEqual(dictionary.count('hex ('), 30)

    def test_scaled_duct_preserves_fin_grid_when_roof_is_lowered(self):
        kwargs = dict(localized_heater=True, scale=(5, 5, 2))
        _, full = mesh_dictionary(self.cfg, 32, **kwargs)
        _, low = mesh_dictionary(self.cfg, 32, air_height_mm=20, **kwargs)
        self.assertEqual((low['x'][-1], low['y'][-1], low['z'][-1]), (300, 100, 24))
        self.assertEqual(full['x'], low['x'])
        self.assertEqual(full['y'], low['y'])
        self.assertEqual(full['z'][:len(low['z'])], low['z'])


if __name__=='__main__':unittest.main()
