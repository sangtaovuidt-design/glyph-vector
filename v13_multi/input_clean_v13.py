"""V13 monochrome pre-filter: clean off-black/off-white haze + directional flat-edge de-waving before resize (preserves corners & diagonal curves)."""
import numpy as np
from PIL import Image
from scipy import ndimage


def clean_monochrome_array_v13(gray_arr):
    """Clean dirty black/white levels and suppress sub-pixel horizontal/vertical edge wave noise."""
    arr = np.asarray(gray_arr, dtype=np.float32)

    # 1. Adaptive black-floor & white-ceiling level cleanup (erases faint gray compression/AI haze)
    dark = arr[arr < 64.0]
    bright = arr[arr > 192.0]
    black_floor = float(np.clip(np.percentile(dark, 30) + 12.0, 10.0, 26.0)) if len(dark) >= 32 else 16.0
    white_ceil = float(np.clip(np.percentile(bright, 70) - 12.0, 228.0, 245.0)) if len(bright) >= 32 else 239.0
    if white_ceil - black_floor < 140.0:
        black_floor, white_ceil = 16.0, 239.0

    arr = np.clip((arr - black_floor) * (255.0 / (white_ceil - black_floor)), 0.0, 255.0)

    # 2. Directional edge-tangent smoothing strictly along long flat H/V boundary strips (zero effect on corners/diagonals)
    if arr.shape[0] >= 7 and arr.shape[1] >= 7:
        padded = np.pad(arr, 2, mode='edge')
        # Orthogonal vertical contrast across y-1..y+1 vs horizontal variation along x-2..x+2
        dv = np.abs(padded[1:-3, 2:-2] - padded[3:-1, 2:-2])
        dh_span = np.abs(padded[2:-2, :-4] - padded[2:-2, 4:]) + np.abs(padded[2:-2, 1:-3] - padded[2:-2, 3:-1])
        # Smooth 5-tap 1D along x where boundary is strictly horizontal & locally straight
        w5 = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float32)
        h_smooth = (
            w5[0] * padded[2:-2, :-4]
            + w5[1] * padded[2:-2, 1:-3]
            + w5[2] * padded[2:-2, 2:-2]
            + w5[3] * padded[2:-2, 3:-1]
            + w5[4] * padded[2:-2, 4:]
        )
        # Only on transition pixels (10 < arr < 245) along flat horizontal strips (high dv, low dh_span, and neighbors also near transition)
        h_band = (arr > 8.0) & (arr < 247.0) & (dv >= 90.0) & (dh_span <= 36.0)
        # Require continuous flat edge (don't touch corners where adjacent orthogonal pixels vary steeply along x)
        dv_left = np.abs(padded[1:-3, 1:-3] - padded[3:-1, 1:-3])
        dv_right = np.abs(padded[1:-3, 3:-1] - padded[3:-1, 3:-1])
        h_mask = h_band & (dv_left >= 80.0) & (dv_right >= 80.0)
        arr = np.where(h_mask, h_smooth, arr)

        # Symmetric 1D along vertical straight strips
        padded = np.pad(arr, 2, mode='edge')
        dh = np.abs(padded[2:-2, 1:-3] - padded[2:-2, 3:-1])
        dv_span = np.abs(padded[:-4, 2:-2] - padded[4:, 2:-2]) + np.abs(padded[1:-3, 2:-2] - padded[3:-1, 2:-2])
        v_smooth = (
            w5[0] * padded[:-4, 2:-2]
            + w5[1] * padded[1:-3, 2:-2]
            + w5[2] * padded[2:-2, 2:-2]
            + w5[3] * padded[3:-1, 2:-2]
            + w5[4] * padded[4:, 2:-2]
        )
        dh_up = np.abs(padded[1:-3, 1:-3] - padded[1:-3, 3:-1])
        dh_dn = np.abs(padded[3:-1, 1:-3] - padded[3:-1, 3:-1])
        v_mask = (arr > 8.0) & (arr < 247.0) & (dh >= 90.0) & (dv_span <= 36.0) & (dh_up >= 80.0) & (dh_dn >= 80.0) & (~h_mask)
        arr = np.where(v_mask, v_smooth, arr)

    # 3. Drop isolated 1-px bright/dark specks inside solid regions
    med = ndimage.median_filter(arr, size=3)
    speck = np.abs(arr - med) > 45.0
    # Protect sharp 1-px line tips: only replace specks when all 4 cardinal neighbors agree with med
    if speck.any():
        p1 = np.pad(arr, 1, mode='edge')
        card_min = np.minimum(np.minimum(p1[:-2, 1:-1], p1[2:, 1:-1]), np.minimum(p1[1:-1, :-2], p1[1:-1, 2:]))
        card_max = np.maximum(np.maximum(p1[:-2, 1:-1], p1[2:, 1:-1]), np.maximum(p1[1:-1, :-2], p1[1:-1, 2:]))
        true_speck = speck & ((card_max < 40.0) | (card_min > 215.0))
        arr = np.where(true_speck, med, arr)

    return np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8)


def preprocess_crop_v13(crop_arr, scale, profile_name):
    """Pre-clean monochrome crop and resize cleanly without Lanczos ringing artifacts."""
    cleaned = clean_monochrome_array_v13(crop_arr)
    arr = cleaned.astype(np.float32)
    if profile_name == 'SoftJpeg':
        arr = np.clip((arr - 8.0) * (255.0 / 239.0), 0.0, 255.0)

    im = Image.fromarray(np.round(arr).astype(np.uint8))
    cw, ch = im.size
    sw, sh = max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))
    if abs(scale - 1.0) >= 1e-3:
        # BICUBIC avoids Lanczos sinc ringing ripples along flat crisp boundaries
        im = im.resize((sw, sh), Image.Resampling.BICUBIC)

    out = np.asarray(im, dtype=np.float32)
    # Suppress tiny bicubic overshoot outside pure black/white floors
    out = np.where(out <= 6.0, 0.0, np.where(out >= 249.0, 255.0, out))
    if profile_name == 'SoftJpeg' and scale >= 1.5:
        blurred = ndimage.gaussian_filter(out, sigma=0.40)
        edge_zone = (out > 25.0) & (out < 230.0)
        out = np.where(edge_zone, 0.70 * out + 0.30 * blurred, out)
    return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)
