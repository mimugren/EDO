import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from csg_shapes import evaluate,render,sample_program,FAMILIES

class CSGTests(unittest.TestCase):
    def test_boolean_geometry(self):
        axis=np.linspace(-1,1,101);x,y=np.meshgrid(axis,axis)
        circle={'kind':'circle','radius':.8};rect={'kind':'rectangle','a':.5,'b':.7}
        a=evaluate(circle,x,y);b=evaluate(rect,x,y)
        for op,expected in [('union',a|b),('intersection',a&b),('difference',a&~b)]:
            np.testing.assert_array_equal(evaluate({'kind':op,'a':circle,'b':rect},x,y),expected)
        half=evaluate({'kind':'intersection','a':circle,'b':{'kind':'halfplane','offset':0}},x,y)
        self.assertFalse(half[x>0].any());self.assertTrue(half[x<0].any())
    def test_exact_program_replay(self):
        for family in FAMILIES:
            p=sample_program(family,12345);h=render(p)
            np.testing.assert_array_equal(h,render(json.loads(json.dumps(p))))
            self.assertEqual(h.shape,(128,128));self.assertEqual(h.dtype,np.float32)
            self.assertTrue(np.isfinite(h).all());self.assertTrue((h>=0).all() and (h<=1).all())
            self.assertTrue((h[:3]==0).all());self.assertTrue((h[:,:3]==0).all())
            self.assertTrue((h>.05).any())

if __name__=='__main__':unittest.main()
