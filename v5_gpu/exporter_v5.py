"""Export 256x256 SDF prediction to compact corner-exact SVG with per-image neural quality guard."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy import ndimage

from compact_curves_v5 import field_to_svg as compact_svg
from metrics import compare, render, topology
from vectorize_legacy import field_to_svg as reference_svg


def transparent(svg):
    namespace = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', namespace)
    tree = ET.fromstring(svg)
    for rectangle in tree.findall('{' + namespace + '}rect'):
        tree.remove(rectangle)
    return ET.tostring(tree, encoding='unicode') + '\n'


def clean_single_cell_holes(field):
    field = np.asarray(field, dtype=float).copy()
    labels, count = ndimage.label(field <= 0)
    border = set(np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    areas = np.bincount(labels.ravel())
    filled = 0
    for label in range(1, count + 1):
        if label in border or areas[label] > 1:
            continue
        y, x = np.argwhere(labels == label)[0]
        neighbors = field[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        positive = neighbors[neighbors > 0]
        if len(positive):
            field[y, x] = max(0.001, float(np.min(positive)))
            filled += 1
    return field, filled


def export(field, config):
    field, filled = clean_single_cell_holes(field)
    baseline, baseline_info = reference_svg(field)
    before = render(baseline)
    before_topology = topology(before)
    attempts = []
    for factor in (1.0, 0.6, 0.35):
        options = dict(config, tolerance=config['tolerance'] * factor, smoothing=config['smoothing'] * factor)
        svg, info = compact_svg(field, **options)
        preview = render(svg)
        agreement = compare(preview, before)
        eligible = (
            agreement['iou'] >= 0.975
            and agreement['mean_boundary_distance_px'] <= 0.25
            and agreement['boundary_distance_p99_px'] <= 1.5
            and topology(preview) == before_topology
        )
        attempts.append({'factor': factor, 'anchors': info['anchor_points'], 'accepted': eligible, **agreement})
        if eligible:
            info.update({
                'quality_guard_passed': True,
                'legacy_fallback': False,
                'filled_single_cell_holes': filled,
                'reference_anchor_points': baseline_info['cubic_segments'],
                'agreement_with_neural_reference': agreement,
                'attempts': attempts,
            })
            return transparent(svg), info
    baseline_info.update({
        'anchor_points': baseline_info['cubic_segments'],
        'line_segments': 0,
        'quality_guard_passed': True,
        'legacy_fallback': True,
        'filled_single_cell_holes': filled,
        'reference_anchor_points': baseline_info['cubic_segments'],
        'attempts': attempts,
        'agreement_with_neural_reference': {'iou': 1.0, 'mean_boundary_distance_px': 0.0, 'boundary_distance_p99_px': 0.0},
    })
    return transparent(baseline), baseline_info
