import unittest
from pathlib import Path

import numpy as np
import torch

from exporter_v5 import export
from metrics import compare, render, topology
from model_v5 import GlyphBoundaryNetV5
from prepare_v5_data import DISTANCE_SCALE, geometric_sdf_and_corners_256
from train_v5_gpu import loss_fn_v5


class V5UpgradeTests(unittest.TestCase):
    config = {'tolerance': 0.25, 'smoothing': 0.8, 'corner_angle': 55}

    def test_v5_model_identity_and_corner_loss_grad(self):
        model = GlyphBoundaryNetV5()
        x = torch.randn(2, 2, 256, 256)
        y = torch.randn(2, 1, 256, 256)
        w = torch.rand(2, 1, 256, 256)
        out = model(x)
        self.assertEqual(out.shape, (2, 1, 256, 256))
        torch.testing.assert_close(out, x[:, 1:2], atol=1e-6, rtol=1e-6)
        loss = loss_fn_v5(out, y, w)
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None), 0.0)

    def test_v5_256_sharp_corners_and_short_serif_cap(self):
        # L-shape with a short 4px cap to verify short serif cap un-rounding
        coords = [(40, 30), (170, 30), (170, 35), (70, 60), (70, 200), (40, 200)]
        commands = [{'op': 'M', 'values': list(coords[0])}] + [{'op': 'L', 'values': list(p)} for p in coords[1:]] + [{'op': 'Z', 'values': []}]
        yw = geometric_sdf_and_corners_256(commands)
        self.assertEqual(yw.shape, (2, 256, 256))
        self.assertGreater(float(yw[1].max()), 0.5)
        field = yw[0].astype(float)
        svg, info = export(field, self.config)
        path = 'M ' + ' L '.join(f'{x} {y}' for x, y in coords) + ' Z'
        target = render(f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><path d="{path}"/></svg>')
        self.assertGreater(compare(render(svg), target)['iou'], 0.99)
        self.assertLessEqual(info['anchor_points'], 12)


if __name__ == '__main__':
    unittest.main()
