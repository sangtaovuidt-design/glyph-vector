"""Input quality profiling and adaptive preprocessing for V11."""
import numpy as np
from PIL import Image
from scipy import ndimage


def classify_input(gray_arr):
    """Classify image into CrispPrint or SoftJpeg using JPEG halo ratio and Laplacian sharpness."""
    arr = np.asarray(gray_arr, dtype=np.uint8)
    halo_ratio = float(np.mean((arr > 20) & (arr < 235)))
    lap = ndimage.laplace(arr.astype(np.float32))
    lap_var = float(np.var(lap))

    mask = arr < 185
    if mask.any():
        edt = ndimage.distance_transform_edt(mask)
        min_stroke_px = float(2.0 * np.percentile(edt[mask], 25))
    else:
        min_stroke_px = 24.0

    # High intermediate-gray band ratio (ringing/compression halo) or soft focus -> SoftJpeg
    is_soft = halo_ratio >= 0.095 or (lap_var < 600.0 and halo_ratio >= 0.075)
    return {
        'profile': 'SoftJpeg' if is_soft else 'CrispPrint',
        'halo_ratio': halo_ratio,
        'laplacian_var': lap_var,
        'min_stroke_px': min_stroke_px,
    }


def preprocess_crop(crop_arr, scale, profile_name):
    """Resize crop and apply light de-halo / contrast normalization only when SoftJpeg needs it."""
    arr = np.asarray(crop_arr, dtype=np.float32)
    if profile_name == 'SoftJpeg':
        # Suppress light JPEG mosquito halo (>236 -> 255) and slightly deepen dark cores (<12 -> 0)
        arr = np.clip((arr - 12.0) * (255.0 / (236.0 - 12.0)), 0.0, 255.0)

    im = Image.fromarray(np.round(arr).astype(np.uint8))
    cw, ch = im.size
    sw, sh = max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))
    if abs(scale - 1.0) >= 1e-3:
        im = im.resize((sw, sh), Image.Resampling.LANCZOS)

    out = np.asarray(im, dtype=np.float32)
    if profile_name == 'SoftJpeg' and scale >= 1.5:
        # Mild edge-aware smoothing suppresses upscaled block ringing without rounding sharp tips
        blurred = ndimage.gaussian_filter(out, sigma=0.45)
        edge_zone = (out > 25.0) & (out < 230.0)
        out = np.where(edge_zone, 0.65 * out + 0.35 * blurred, out)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)
