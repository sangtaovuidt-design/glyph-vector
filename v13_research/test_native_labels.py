"""Numerical checks for the new labels before spending training compute."""
import unittest
import numpy as np
from smooth_data import NativePen, labels, rounded_rect, tangent


class NativeLabelsTest(unittest.TestCase):
    def test_round_has_no_corner_target_and_g1_joins(self):
        segs=rounded_rect(60.25,65.25,136,126,3.)
        y=labels([segs])
        self.assertEqual(float(y[1].max()),0.)
        self.assertGreater(int(y[2].sum()),0)
        self.assertGreater(int(y[3].sum()),0)
        for i,(_,q) in enumerate(segs):
            self.assertGreater(tangent(segs[i-1][1],True)@tangent(q,False),.999999)

    def test_sharp_rectangle_has_four_corner_peaks(self):
        from scipy import ndimage
        y=labels([rounded_rect(60.25,65.25,136,126,0.)])
        self.assertEqual(ndimage.label(y[1]>.42)[1],4)

    def test_reverse_card_has_correct_hole_sign(self):
        shape=rounded_rect(60.25,65.25,136,126,3.)
        positive=labels([shape])
        reverse=labels([rounded_rect(10,10,236,236,16),shape])
        self.assertGreater(positive[0,128,128],0)
        self.assertLess(reverse[0,128,128],0)
        self.assertGreater(reverse[0,40,128],0)
        self.assertLess(reverse[0,0,0],0)

    def test_quadratic_to_cubic_is_exact(self):
        p=NativePen(None);p._moveTo((0.,0.));p._qCurveToOne((30.,-10.),(50.,20.))
        q=p.current[0][1];t=np.linspace(0,1,101)[:,None]
        expected=(1-t)**2*q[0]+2*(1-t)*t*np.array([30.,-10.])+t*t*q[3]
        actual=(1-t)**3*q[0]+3*(1-t)**2*t*q[1]+3*(1-t)*t*t*q[2]+t**3*q[3]
        np.testing.assert_allclose(expected,actual,atol=1e-12)


if __name__=='__main__':unittest.main()
