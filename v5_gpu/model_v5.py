"""GlyphBoundaryNet-v5: 256x256 4-level Residual U-Net for subpixel SDF & sharp-corner preservation."""
import torch
from torch import nn
from torch.nn import functional as F

MODEL_CONFIG_V5 = {
    'name': 'GlyphBoundaryNet-v5',
    'image_size': 256,
    'distance_scale': 12.0,
    'preprocessing': 'antialias-aware signed distance at 256x256, pixel-center convention',
    'channels': [16, 32, 48, 64],
}


class ResBlock(nn.Module):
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


class GlyphBoundaryNetV5(nn.Module):
    """4-scale 256x256 Residual U-Net predicting subpixel signed-distance corrections."""

    def __init__(self, c1=16, c2=32, c3=48, c4=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, c1, 3, padding=1),
            nn.GroupNorm(4, c1),
            nn.SiLU(inplace=True),
            ResBlock(c1, 4),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(inplace=True),
            ResBlock(c2, 8),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, stride=2, padding=1),
            nn.GroupNorm(8, c3),
            nn.SiLU(inplace=True),
            ResBlock(c3, 8),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(c3, c4, 3, stride=2, padding=1),
            nn.GroupNorm(8, c4),
            nn.SiLU(inplace=True),
            ResBlock(c4, 8),
            ResBlock(c4, 8, dilation=2),
        )
        self.up3 = nn.Sequential(
            nn.Conv2d(c4 + c3, c3, 1),
            nn.GroupNorm(8, c3),
            nn.SiLU(inplace=True),
            ResBlock(c3, 8),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(c3 + c2, c2, 1),
            nn.GroupNorm(8, c2),
            nn.SiLU(inplace=True),
            ResBlock(c2, 8),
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
        s3 = self.down2(s2)
        b = self.down3(s3)
        u3 = self.up3(torch.cat((F.interpolate(b, size=s3.shape[-2:], mode='bilinear', align_corners=False), s3), dim=1))
        u2 = self.up2(torch.cat((F.interpolate(u3, size=s2.shape[-2:], mode='bilinear', align_corners=False), s2), dim=1))
        u1 = self.up1(torch.cat((F.interpolate(u2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1), dim=1))
        return image[:, 1:2] + 0.5 * torch.tanh(self.head(u1))


def load_v5_model(bundle, device='cpu'):
    cfg = bundle['model_config']
    c1, c2, c3, c4 = cfg.get('channels', [16, 32, 48, 64])
    model = GlyphBoundaryNetV5(c1=c1, c2=c2, c3=c3, c4=c4)
    model.load_state_dict(bundle['state_dict'])
    model.to(device)
    model.eval()
    return model
