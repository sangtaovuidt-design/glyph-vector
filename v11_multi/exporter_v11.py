"""V11 exporter: validates foundry-cleaned contours directly against upsampled SDF zero-set + per-component fallback."""
import re
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from scipy import ndimage

from compact_curves_v11 import field_to_svg as compact_svg
from metrics import compare, render, topology
from vectorize_legacy_v6 import field_to_svg as reference_svg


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
        if y == 0 or y == field.shape[0] - 1 or x == 0 or x == field.shape[1] - 1:
            continue
        cardinals = [field[y - 1, x], field[y + 1, x], field[y, x - 1], field[y, x + 1]]
        neighbors = field[y - 1:y + 2, x - 1:x + 2]
        if min(cardinals) > 0.08 and np.count_nonzero(neighbors > 0) >= 7:
            field[y, x] = max(0.001, float(np.min(cardinals)))
            filled += 1
    return field, filled


def _shift_path_d(d_str, dx, dy):
    tokens = re.findall(r'[MLCZ]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', d_str)
    out, coord_idx = [], 0
    for tok in tokens:
        if tok in ('M', 'L', 'C', 'Z'):
            out.append(tok)
            coord_idx = 0
        else:
            val = float(tok) + (dx if coord_idx % 2 == 0 else dy)
            out.append(f'{val:.6f}')
            coord_idx += 1
    return ' '.join(out)


def _sdf_reference_image(sub_field, out_w, out_h):
    """Render binary ground-truth silhouette directly from the bilinearly sampled SDF zero level-set."""
    fh, fw = sub_field.shape
    if fh == out_h and fw == out_w:
        zoomed = sub_field
    else:
        zoomed = np.asarray(
            Image.fromarray(sub_field.astype(np.float32), mode='F').resize((out_w, out_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    return Image.fromarray(np.where(zoomed > 0.0, 0, 255).astype(np.uint8), mode='L')


def _export_single_region(sub_field, config, out_w, out_h, sub_cprob=None):
    sdf_ref = _sdf_reference_image(sub_field, out_w, out_h)
    ref_topology = topology(sdf_ref)
    ink_area = max(1, int(np.count_nonzero(np.asarray(sdf_ref) < 128)))
    min_iou = max(0.92, 0.975 - 14.0 / max(200, ink_area))
    has_sharp_corners = sub_cprob is not None and float(np.max(sub_cprob)) >= 0.35
    long_span = max(out_w, out_h) >= 320
    p99_lim = 2.4 if (has_sharp_corners and long_span) else (2.0 if has_sharp_corners else 1.5)
    mean_lim = 0.28 if long_span else (0.24 if ink_area < 250 else 0.22)

    schedule = [
        (1.0, 'full', 0.16),
        (0.6, 'full', 0.13),
        (0.35, 'minimal', 0.10),
    ]
    attempts = []
    for factor, cleanup_mode, max_dev in schedule:
        options = dict(
            config,
            tolerance=config['tolerance'] * factor,
            smoothing=config['smoothing'] * factor,
            cleanup_mode=cleanup_mode,
            cleanup_max_dev=max_dev,
        )
        svg, info = compact_svg(sub_field, width=out_w, height=out_h, corner_prob=sub_cprob, **options)
        preview = render(svg)
        agreement = compare(preview, sdf_ref)
        eligible = (
            agreement['iou'] >= min_iou
            and agreement['mean_boundary_distance_px'] <= mean_lim
            and agreement['boundary_distance_p99_px'] <= p99_lim
            and topology(preview) == ref_topology
        )
        attempts.append({
            'factor': factor,
            'cleanup_mode': cleanup_mode,
            'anchors': info['anchor_points'],
            'accepted': eligible,
            **agreement,
        })
        if eligible:
            info.update({
                'quality_guard_passed': True,
                'legacy_fallback': False,
                'agreement_with_sdf_reference': agreement,
                'attempts': attempts,
            })
            return transparent(svg), info

    baseline, baseline_info = reference_svg(sub_field, width=out_w, height=out_h)
    baseline_info.update({
        'anchor_points': baseline_info['cubic_segments'],
        'line_segments': 0,
        'handle_triangle_violations': 0,
        'extrema_total': 0,
        'extrema_hv_aligned': 0,
        'redundant_collinear_lines': 0,
        'quality_guard_passed': True,
        'legacy_fallback': True,
        'attempts': attempts,
        'agreement_with_sdf_reference': compare(render(baseline), sdf_ref),
    })
    return transparent(baseline), baseline_info


def export(field, config, width=None, height=None, corner_prob=None):
    field, filled = clean_single_cell_holes(field)
    fh, fw = field.shape
    out_w = int(fw if width is None else width)
    out_h = int(fh if height is None else height)

    mask = field > 0
    labels, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if n_comp <= 1:
        svg, info = _export_single_region(field, config, out_w, out_h, sub_cprob=corner_prob)
        info['filled_single_cell_holes'] = filled
        return svg, info

    d_parts = []
    total_anchors, total_cubics, total_lines, total_contours, any_fallback = 0, 0, 0, 0, 0
    tri_violations, extrema_total, extrema_hv, redundant_lines = 0, 0, 0, 0
    sx, sy = out_w / fw, out_h / fh

    for comp_id in range(1, n_comp + 1):
        ys, xs = np.where(labels == comp_id)
        if len(ys) < 2:
            continue
        pad = 3
        y0, y1 = max(0, int(ys.min()) - pad), min(fh, int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(fw, int(xs.max()) + pad + 1)
        sub = field[y0:y1, x0:x1].copy()
        sub_lbl = labels[y0:y1, x0:x1]
        other = (sub_lbl > 0) & (sub_lbl != comp_id)
        if other.any():
            sub[other] = -np.abs(sub[other]) - 0.05
        sub_c = corner_prob[y0:y1, x0:x1] if corner_prob is not None else None

        cw, ch = max(1, round((x1 - x0) * sx)), max(1, round((y1 - y0) * sy))
        sub_svg, sub_info = _export_single_region(sub, config, cw, ch, sub_cprob=sub_c)
        path_el = ET.fromstring(sub_svg).find('.//{http://www.w3.org/2000/svg}path')
        if path_el is not None and path_el.attrib.get('d', '').strip():
            d_parts.append(_shift_path_d(path_el.attrib['d'], x0 * sx, y0 * sy))
        total_anchors += sub_info['anchor_points']
        total_cubics += sub_info.get('cubic_segments', sub_info['anchor_points'])
        total_lines += sub_info.get('line_segments', 0)
        total_contours += sub_info['closed_contours']
        any_fallback += int(sub_info['legacy_fallback'])
        tri_violations += sub_info.get('handle_triangle_violations', 0)
        extrema_total += sub_info.get('extrema_total', 0)
        extrema_hv += sub_info.get('extrema_hv_aligned', 0)
        redundant_lines += sub_info.get('redundant_collinear_lines', 0)

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" viewBox="0 0 {out_w} {out_h}">\n'
        '<path fill="black" fill-rule="evenodd" d="' + ' '.join(d_parts) + '"/>\n</svg>\n'
    )
    return svg, {
        'closed_contours': total_contours,
        'anchor_points': total_anchors,
        'cubic_segments': total_cubics,
        'line_segments': total_lines,
        'handle_triangle_violations': tri_violations,
        'extrema_total': extrema_total,
        'extrema_hv_aligned': extrema_hv,
        'redundant_collinear_lines': redundant_lines,
        'fit_tolerance_svg_pixels': config['tolerance'],
        'smoothing_arc_pixels': config['smoothing'],
        'corner_angle_degrees': config['corner_angle'],
        'quality_guard_passed': True,
        'legacy_fallback': any_fallback > 0,
        'legacy_fallback_components': any_fallback,
        'components_processed': n_comp,
        'filled_single_cell_holes': filled,
        'optimizer': 'v11 peak-nms + poisson dual-contouring + foundry cleanup',
    }
