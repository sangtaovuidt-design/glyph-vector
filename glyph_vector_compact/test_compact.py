import unittest
import numpy as np
import torch
from pathlib import Path
from PIL import Image

from model import GlyphBoundaryNet
from data import preprocess
from geometric_targets import geometric_sdf
from exporter import export,clean_single_cell_holes
from metrics import render,compare,topology
from vectorize_legacy import field_to_svg as legacy_svg


class CompactTests(unittest.TestCase):
    config={'tolerance':.25,'smoothing':.8,'corner_angle':55}

    def test_circle_has_few_anchors(self):
        y,x=np.mgrid[:128,:128];r=np.hypot(x+.5-64,y+.5-64)
        field=np.clip((40-r)/8,-1,1)
        svg,info=export(field,self.config)
        self.assertLessEqual(info['anchor_points'],12)
        self.assertEqual(info['closed_contours'],1)
        target=render('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><circle cx="128" cy="128" r="80"/></svg>')
        self.assertGreater(compare(render(svg),target)['iou'],.985)

    def test_counter_is_preserved(self):
        y,x=np.mgrid[:128,:128];r=np.hypot(x+.5-64,y+.5-64)
        field=np.clip(np.minimum(40-r,r-20)/8,-1,1)
        svg,info=export(field,self.config)
        self.assertEqual(topology(render(svg)),(1,1))
        self.assertEqual(info['closed_contours'],2)
        self.assertLessEqual(info['anchor_points'],24)

    def test_sharp_L_corners_and_straight_stems(self):
        coords=[(40,30),(170,30),(170,60),(70,60),(70,200),(40,200)]
        commands=[{'op':'M','values':list(coords[0])}]+[{'op':'L','values':list(p)} for p in coords[1:]]+[{'op':'Z','values':[]}]
        field=geometric_sdf(commands)[0].astype(float)
        svg,info=export(field,self.config)
        path='M '+' L '.join(f'{x} {y}' for x,y in coords)+' Z'
        target=render(f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><path d="{path}"/></svg>')
        self.assertGreater(compare(render(svg),target)['iou'],.99)
        # Sampled implicit corners can need short curved joins; require a
        # substantial reduction over the old exporter while preserving shape.
        _,old_info=legacy_svg(field)
        self.assertLessEqual(info['anchor_points'],.7*old_info['cubic_segments'])
        self.assertGreaterEqual(info['line_segments'],3)

    def test_only_single_cell_holes_are_removed(self):
        field=np.full((32,32),-1.,dtype=float);field[5:27,5:27]=1
        field[10,10]=-1;field[18:21,18:21]=-1
        result,count=clean_single_cell_holes(field)
        self.assertEqual(count,1);self.assertGreater(result[10,10],0)
        self.assertTrue((result[18:21,18:21]<0).all())

    def test_checkpoint_and_b_forward_are_real(self):
        root=Path(__file__).resolve().parent
        torch.set_num_threads(1)
        bundle=torch.load(root/'run_v3/best.pt',weights_only=True,map_location='cpu')
        parent=torch.load(root/'parent_v2.pt',weights_only=True,map_location='cpu')
        self.assertTrue(any(not torch.equal(v,parent['state_dict'][k]) for k,v in bundle['state_dict'].items()))
        self.assertTrue(all(torch.isfinite(v).all() for v in bundle['state_dict'].values()))
        model=GlyphBoundaryNet();model.load_state_dict(bundle['state_dict']);model.eval()
        x=preprocess(Image.open(root/'demo_b/input_normalized.png'),auto_frame=False)
        with torch.inference_mode():actual=model(torch.from_numpy(x)[None])[0,0].numpy()
        saved=np.load(root/'demo_b/b_model_v3_compact.field.npy')
        np.testing.assert_allclose(actual,saved,atol=1e-6)


if __name__=='__main__':unittest.main()
