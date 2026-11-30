"""Small learned boundary refiner; vector tracing is an explicit post-process."""
import torch
from torch import nn
from torch.nn import functional as F

MODEL_CONFIG = {'name': 'GlyphBoundaryNet-v2', 'image_size': 128, 'distance_scale': 8.0,
                'preprocessing': 'antialias-aware signed distance, pixel-center convention'}


class GlyphBoundaryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 12, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(12, 12, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(12, 8, 3, padding=1), nn.ReLU(),
        )
        self.refine = nn.Sequential(nn.Conv2d(10, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 1, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, image):
        context = self.coarse(F.avg_pool2d(image, 2))
        context = F.interpolate(context, size=image.shape[-2:], mode='bilinear', align_corners=False)
        correction = self.refine(torch.cat((image, context), dim=1))
        return image[:, 1:2] + .25 * torch.tanh(correction)


def objective(prediction, target):
    weights = 1.0 + 5.0 * torch.exp(-target.abs() * 6.0)
    sdf = (F.smooth_l1_loss(prediction,target,reduction='none',beta=.05) * weights).mean()
    segmentation = F.binary_cross_entropy_with_logits(prediction * 12, (target > 0).float(), weight=weights)
    return sdf + .002 * segmentation
