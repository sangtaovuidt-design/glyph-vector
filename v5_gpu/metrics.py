import io
import os
if os.name == 'nt' and os.path.isdir(r'C:\Program Files\Inkscape\bin'):
    os.add_dll_directory(r'C:\Program Files\Inkscape\bin')

import numpy as np
import cairosvg
from PIL import Image
from scipy import ndimage


def render(svg):
    return Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), background_color='white'))).convert('L')


def topology(image):
    mask = np.asarray(image) < 128
    _, ink = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    _, white = ndimage.label(~mask)
    return (int(ink), int(white - 1))


def compare(image, target):
    a = np.asarray(image) < 128
    b = np.asarray(target) < 128
    iou = float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))
    edge_a = a & ~ndimage.binary_erosion(a)
    edge_b = b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~edge_a)
    db = ndimage.distance_transform_edt(~edge_b)
    distance = float((db[edge_a].mean() + da[edge_b].mean()) / 2) if edge_a.any() and edge_b.any() else 256.0
    maximum = float(max(np.percentile(db[edge_a], 99), np.percentile(da[edge_b], 99))) if edge_a.any() and edge_b.any() else 256.0
    return {'iou': iou, 'mean_boundary_distance_px': distance, 'boundary_distance_p99_px': maximum}
