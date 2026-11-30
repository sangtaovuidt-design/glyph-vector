"""GlyphBoundaryNet-v6: Translation-equivariant (GroupNorm-free) Residual U-Net + Hann overlap-tile inference."""
import math
import torch
from torch import nn
from torch.nn import functional as F

MODEL_CONFIG_V6 = {
    'name': 'GlyphBoundaryNet-v6',
    'tile_size': 256,
    'distance_scale': 12.0,
    'preprocessing': 'antialias-aware signed distance at arbitrary (H, W), GroupNorm-free local FCN',
    'channels': [16, 32, 48, 64],
}


class LocalResBlock(nn.Module):
    """Purely local residual block with learnable channel scaling (no spatial GroupNorm coupling)."""

    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x):
        return x + self.gamma * self.conv2(self.act(self.conv1(x)))


class GlyphBoundaryNetV6(nn.Module):
    """4-scale translation-equivariant Residual U-Net supporting arbitrary (H, W) and overlap tiling."""

    def __init__(self, c1=16, c2=32, c3=48, c4=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, c1, 3, padding=1),
            nn.SiLU(inplace=True),
            LocalResBlock(c1),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            LocalResBlock(c2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            LocalResBlock(c3),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(c3, c4, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            LocalResBlock(c4, dilation=1),
            LocalResBlock(c4, dilation=2),
            LocalResBlock(c4, dilation=4),
        )
        self.up3 = nn.Sequential(
            nn.Conv2d(c4 + c3, c3, 1),
            nn.SiLU(inplace=True),
            LocalResBlock(c3),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(c3 + c2, c2, 1),
            nn.SiLU(inplace=True),
            LocalResBlock(c2),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(c2 + c1, c1, 1),
            nn.SiLU(inplace=True),
            LocalResBlock(c1),
        )
        self.head = nn.Conv2d(c1, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, image):
        h, w = image.shape[-2:]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        x = F.pad(image, (0, pad_w, 0, pad_h), mode='replicate') if (pad_h or pad_w) else image

        s1 = self.stem(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        b = self.down3(s3)
        u3 = self.up3(torch.cat((F.interpolate(b, size=s3.shape[-2:], mode='bilinear', align_corners=False), s3), dim=1))
        u2 = self.up2(torch.cat((F.interpolate(u3, size=s2.shape[-2:], mode='bilinear', align_corners=False), s2), dim=1))
        u1 = self.up1(torch.cat((F.interpolate(u2, size=s1.shape[-2:], mode='bilinear', align_corners=False), s1), dim=1))
        out = x[:, 1:2] + 0.5 * torch.tanh(self.head(u1))
        return out[:, :, :h, :w] if (pad_h or pad_w) else out


def _hann_window_2d(tile_h, tile_w, border=16):
    def _1d(n):
        w = torch.ones(n, dtype=torch.float32)
        if n > 2 * border:
            ramp = 0.5 * (1.0 - torch.cos(math.pi * torch.arange(border, dtype=torch.float32) / max(1, border - 1)))
            w[:border] = ramp.clamp_min(1e-3)
            w[-border:] = ramp.flip(0).clamp_min(1e-3)
        return w
    return _1d(tile_h)[:, None] * _1d(tile_w)[None, :]


@torch.inference_mode()
def predict_tiled(model, x_np, device, tile_size=256, overlap=64):
    """Run GlyphBoundaryNetV6 on an arbitrary (2, H, W) numpy tensor with Hann overlap blending."""
    _, H, W = x_np.shape
    if H <= tile_size and W <= tile_size:
        tx = torch.from_numpy(x_np.astype('float32'))[None].to(device)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            out = model(tx)[0, 0]
        return out.float().cpu().numpy()

    stride = tile_size - overlap
    th = min(tile_size, H)
    tw = min(tile_size, W)
    ys = [0] if H <= th else sorted(set(list(range(0, H - th, stride)) + [H - th]))
    xs = [0] if W <= tw else sorted(set(list(range(0, W - tw, stride)) + [W - tw]))

    win = _hann_window_2d(th, tw, border=min(overlap // 2, th // 4, tw // 4)).numpy()
    acc = torch.zeros((H, W), dtype=torch.float32)
    w_acc = torch.zeros((H, W), dtype=torch.float32)
    win_t = torch.from_numpy(win)

    for y0 in ys:
        for x0 in xs:
            patch = torch.from_numpy(x_np[:, y0:y0 + th, x0:x0 + tw].astype('float32'))[None].to(device)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                pred = model(patch)[0, 0].float().cpu()
            acc[y0:y0 + th, x0:x0 + tw] += pred * win_t
            w_acc[y0:y0 + th, x0:x0 + tw] += win_t

    return (acc / w_acc.clamp_min(1e-6)).numpy()


def load_v6_model(bundle, device='cpu'):
    cfg = bundle['model_config']
    c1, c2, c3, c4 = cfg.get('channels', [16, 32, 48, 64])
    model = GlyphBoundaryNetV6(c1=c1, c2=c2, c3=c3, c4=c4)
    model.load_state_dict(bundle['state_dict'])
    model.to(device)
    model.eval()
    return model
