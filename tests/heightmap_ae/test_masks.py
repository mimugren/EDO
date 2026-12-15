import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/heightmap_ae'))
from evaluate_masks import topology,scores


class MaskTests(unittest.TestCase):
    def test_holes_components_and_diagonal_convention(self):
        a=np.zeros((7,7),bool);a[1:6,1:6]=True;a[2:5,2:5]=False
        self.assertEqual(topology(a),(1,1))
        a[1,3]=False
        self.assertEqual(topology(a),(1,0))
        b=np.eye(3,dtype=bool)
        self.assertEqual(topology(b),(1,0))
        self.assertEqual(topology(np.zeros((3,3),bool)),(0,0))
        self.assertEqual(topology(np.ones((3,3),bool)),(1,0))

    def test_deletion_and_identity(self):
        a=np.zeros((7,7),bool);a[2:5,3]=True
        b=a.copy();b[2,3]=False
        self.assertAlmostEqual(scores(a,b)['recall'],2/3)
        self.assertAlmostEqual(scores(a,b)['iou'],2/3)
        for key in ('iou','dice','precision','recall','boundary_f1_1px'):
            self.assertEqual(scores(a,a)[key],1)
        self.assertEqual(scores(a,np.zeros_like(a))['boundary_f1_1px'],0)


if __name__=='__main__':unittest.main()
