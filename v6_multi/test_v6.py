import unittest

import numpy as np
import torch

from exporter_v6 import clean_single_cell_holes, export
from metrics import compare, render, topology
from model_v6 import GlyphBoundaryNetV6, predict_tiled
from train_v6_gpu import loss_fn_v6


class V6MultiTests(unittest.TestCase):
    config = {'tolerance': 0.25, 'smoothing': 0.8, 'corner_angle': 55}

    def test_v6_model_translation_equivariance_and_tiling(self):
        model = GlyphBoundaryNetV6().eval()
        # Give head non-zero weights so we test real feature maps, not trivial zeros
        torch.manual_seed(7)
        for p in model.parameters():
            p.data.normal_(0, 0.02)
        x = torch.randn(1, 2, 256, 512)
        with torch.inference_mode():
            full = model(x)[0, 0].numpy()
            tiled = predict_tiled(model, x[0].numpy(), torch.device('cpu'), tile_size=256, overlap=64)
        self.assertEqual(full.shape, (256, 512))
        self.assertEqual(tiled.shape, (256, 512))
        # Center overlap region should agree closely with full-frame FCN evaluation
        diff = np.abs(full[40:-40, 200:312] - tiled[40:-40, 200:312]).mean()
        self.assertLess(diff, 0.02)

    def test_v6_loss_backward(self):
        model = GlyphBoundaryNetV6()
        x = torch.randn(2, 2, 256, 256)
        y = torch.randn(2, 1, 256, 256)
        w = torch.rand(2, 1, 256, 256)
        out = model(x)
        loss = loss_fn_v6(out, y, w)
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None), 0.0)

    def test_non_square_512x256_multi_component_and_touching_export(self):
        y, x = np.mgrid[:256, :512]
        # Left circle + touching double-circle (neck) + right square
        r1 = np.hypot(x + 0.5 - 90, y + 0.5 - 128)
        r2 = np.hypot(x + 0.5 - 220, y + 0.5 - 128)
        r3 = np.hypot(x + 0.5 - 275, y + 0.5 - 128)
        c_touch = np.maximum(34 - r2, 34 - r3)
        sq = np.minimum(45 - np.abs(x + 0.5 - 410), 45 - np.abs(y + 0.5 - 128))
        field = np.clip(np.maximum.reduce([38 - r1, c_touch, sq]) / 12.0, -1, 1)

        svg, info = export(field, self.config, width=512, height=256)
        self.assertIn('width="512" height="256"', svg)
        self.assertEqual(info['closed_contours'], 3)
        self.assertFalse(info['legacy_fallback'])

        rendered = render(svg)
        self.assertEqual(rendered.size, (512, 256))
        self.assertEqual(topology(rendered), (3, 0))
        target = render(
            '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="256">'
            '<circle cx="90" cy="128" r="38"/>'
            '<circle cx="220" cy="128" r="34"/><circle cx="275" cy="128" r="34"/>'
            '<rect x="365" y="83" width="90" height="90"/></svg>'
        )
        self.assertGreater(compare(rendered, target)['iou'], 0.985)

    def test_thin_counter_is_not_erased_by_hole_cleanup(self):
        # Small 1px counter inside thin 1px walls (cardinal neighbors <= 0.08) must be preserved
        field = np.full((32, 32), -0.5, dtype=float)
        field[10:15, 10:15] = 0.05
        field[12, 12] = -0.05
        cleaned, count = clean_single_cell_holes(field)
        self.assertEqual(count, 0)
        self.assertLess(cleaned[12, 12], 0)


if __name__ == '__main__':
    unittest.main()
