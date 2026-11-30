"""Learned glyph boundary refiners (v2/v3 legacy and v4 multi-scale Residual U-Net)."""
import torch
from torch import nn
from torch.nn import functional as F

MODEL_CONFIG = {
    'name': 'GlyphBoundaryNet-v2',
    'image_size': 128,
    'distance_scale': 8.0,
    'preprocessing': 'antialias-aware signed distance, pixel-center convention',
}

MODEL_CONFIG_V4 = {
    'name': 'GlyphBoundaryNet-v4',
    'image_size': 128,
    'distance_scale': 8.0,
    'preprocessing': 'antialias-aware signed distance, pixel-center convention',
    'channels': [16, 24, 36],
}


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
        return image[:, 1:2] + 0.25 * torch.tanh(correction)


class ResBlock(nn.Module):
    """Residual 3x3 block with GroupNorm and SiLU for stable CPU training."""

    def __init__(self, channels, groups, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.net(x))


class GlyphBoundaryNetV4(nn.Module):
    """Multi-scale 3-level Residual U-Net predicting subpixel signed-distance corrections."""

    def __init__(self, c1=16, c2=24, c3=36):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, c1, 3, padding=1),
            nn.GroupNorm(4, c1),
            nn.SiLU(inplace=True),
            ResBlock(c1, 4),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            nn.GroupNorm(6, c2),
            nn.SiLU(inplace=True),
            ResBlock(c2, 6),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, stride=2, padding=1),
            nn.GroupNorm(6, c3),
            nn.SiLU(inplace=True),
            ResBlock(c3, 6),
            ResBlock(c3, 6, dilation=2),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(c3 + c2, c2, 1),
            nn.GroupNorm(6, c2),
            nn.SiLU(inplace=True),
            ResBlock(c2, 6),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(c2 + c1, c1, 1),
            nn.GroupNorm(4, c1),
            nn.SiLU(inplace=True),
            ResBlock(c1, 4),
        )
        self.head = nn.Conv2d(c1, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, image):
        s1 = self.stem(image)
        s2 = self.down1(s1)
        b = self.down2(s2)
        u2 = self.up2(torch.cat((F.interpolate(b, size=s2.shape[-2:], mode='bilinear', align_corners=False), s2), dim=1))
        u1 = self.up1(torch.cat((F.interpolate(u2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1), dim=1))
        return image[:, 1:2] + 0.5 * torch.tanh(self.head(u1))


def load_model_from_bundle(bundle):
    """Instantiate the matching architecture from a saved checkpoint bundle."""
    cfg = bundle.get('model_config', MODEL_CONFIG)
    name = cfg.get('name', 'GlyphBoundaryNet-v2')
    if name == 'GlyphBoundaryNet-v4':
        c1, c2, c3 = cfg.get('channels', [16, 24, 36])
        model = GlyphBoundaryNetV4(c1=c1, c2=c2, c3=c3)
    elif name == 'GlyphBoundaryNet-v2':
        model = GlyphBoundaryNet()
    else:
        raise ValueError(f'Unknown model architecture: {name}')
    model.load_state_dict(bundle['state_dict'])
    model.eval()
    return model
