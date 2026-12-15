import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/heightmap_ae'))
from generate_structured import FAMILIES,generate_sample


class StructuredTests(unittest.TestCase):
    def test_reproducible_shared_field_shapes(self):
        for f in FAMILIES:
            for seed in (101,202,303):
                a,meta=generate_sample(64,f,seed);b,other=generate_sample(64,f,seed)
                np.testing.assert_array_equal(a,b);self.assertEqual(meta,other)
                self.assertEqual(a.shape,(64,64));self.assertEqual(a.dtype,np.float32)
                self.assertTrue(np.isfinite(a).all());self.assertLessEqual(float(a.max()),1)
                self.assertGreater(float(a.max()),.3);self.assertGreater(float((a>.05).mean()),.08)
                self.assertTrue(np.all(a[:3]==0));self.assertTrue(np.all(a[-3:]==0))
                self.assertTrue(np.all(a[:,:3]==0));self.assertTrue(np.all(a[:,-3:]==0))
                # Height within bodies has smooth nonbinary variation.
                self.assertGreater(len(np.unique(a[a>0])),20)

    def test_seed_changes_geometry(self):
        for f in FAMILIES:
            a,_=generate_sample(64,f,10);b,_=generate_sample(64,f,11)
            self.assertFalse(np.array_equal(a>.05,b>.05))


if __name__=='__main__':unittest.main()
