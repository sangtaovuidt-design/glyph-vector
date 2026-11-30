import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import preprocess
from exporter import clean_single_cell_holes, export
from geometric_targets import geometric_sdf
from metrics import compare, render, topology
from model import GlyphBoundaryNet, GlyphBoundaryNetV4, MODEL_CONFIG_V4, load_model_from_bundle
from train_v4 import geometric_loss_v3, loss_fn_v4
from vectorize_legacy import field_to_svg as legacy_svg


class V4UpgradeTests(unittest.TestCase):
    config = {'tolerance': 0.25, 'smoothing': 0.8, 'corner_angle': 55}

    def test_v4_model_zero_init_identity_and_grad(self):
        model = GlyphBoundaryNetV4()
        x = torch.randn(2, 2, 128, 128)
        y = torch.randn(2, 1, 128, 128)
        out = model(x)
        self.assertEqual(out.shape, (2, 1, 128, 128))
        torch.testing.assert_close(out, x[:, 1:2], atol=1e-6, rtol=1e-6)
        loss = loss_fn_v4(out, y)
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None), 0.0)

    def test_bundle_loader_supports_v2_and_v4(self):
        m4 = GlyphBoundaryNetV4()
        bundle4 = {'state_dict': m4.state_dict(), 'model_config': MODEL_CONFIG_V4}
        loaded4 = load_model_from_bundle(bundle4)
        self.assertIsInstance(loaded4, GlyphBoundaryNetV4)

        v3_ckpt = Path(r'D:\glyph_vector\glyph_vector_compact\run_v3\best.pt')
        if v3_ckpt.exists():
            bundle3 = torch.load(v3_ckpt, weights_only=True, map_location='cpu')
            loaded3 = load_model_from_bundle(bundle3)
            self.assertIsInstance(loaded3, GlyphBoundaryNet)

    def test_circle_and_counter_export(self):
        y, x = np.mgrid[:128, :128]
        r = np.hypot(x + 0.5 - 64, y + 0.5 - 64)
        field = np.clip(np.minimum(40 - r, r - 20) / 8, -1, 1)
        svg, info = export(field, self.config)
        self.assertEqual(topology(render(svg)), (1, 1))
        self.assertEqual(info['closed_contours'], 2)
        self.assertLessEqual(info['anchor_points'], 24)

    def test_sharp_L_corners_and_straight_stems(self):
        coords = [(40, 30), (170, 30), (170, 60), (70, 60), (70, 200), (40, 200)]
        commands = [{'op': 'M', 'values': list(coords[0])}] + [{'op': 'L', 'values': list(p)} for p in coords[1:]] + [{'op': 'Z', 'values': []}]
        field = geometric_sdf(commands)[0].astype(float)
        svg, info = export(field, self.config)
        path = 'M ' + ' L '.join(f'{x} {y}' for x, y in coords) + ' Z'
        target = render(f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><path d="{path}"/></svg>')
        self.assertGreater(compare(render(svg), target)['iou'], 0.99)
        _, old_info = legacy_svg(field)
        self.assertLessEqual(info['anchor_points'], 0.7 * old_info['cubic_segments'])
        self.assertGreaterEqual(info['line_segments'], 3)


if __name__ == '__main__':
    unittest.main()
