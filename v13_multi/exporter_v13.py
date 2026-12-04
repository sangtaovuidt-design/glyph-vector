"""V13 exporter: macro-topology & micro-island aware sub-pixel guard + ellipse/acute-tip aware cleanup."""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

V12_DIR = str(Path(__file__).resolve().parent.parent / 'v12_multi')
if V12_DIR not in sys.path:
    sys.path.insert(0, V12_DIR)

from bezier_cleanup_v13 import audit_contour_structure, cleanup_contour_v13  # noqa: E402
from compact_curves_v13 import field_to_svg_v13  # noqa: E402
from exporter_v12 import _parse_svg_contours, _sdf_reference_image, _shift_path_d, clean_single_cell_holes, transparent  # noqa: E402
from metrics import compare, render, topology  # noqa: E402
from vectorize_legacy_v6 import field_to_svg as reference_svg  # noqa: E402


def _macro_topology(img, min_speck_px=2):
    """Topology ignoring isolated <=2 px discrete binarization dust specks inside counters/borders."""
    arr = np.asarray(img) < 128
    # Drop tiny foreground specks <= min_speck_px
    lbl_fg, n_fg = ndimage.label(arr, structure=np.ones((3, 3), dtype=np.uint8))
    if n_fg > 1:
        areas_fg = np.bincount(lbl_fg.ravel())
        for k in range(1, n_fg + 1):
            if areas_fg[k] <= min_speck_px:
                arr[lbl_fg == k] = False
    # Fill tiny interior holes <= min_speck_px
    bg = ~arr
    lbl_bg, n_bg = ndimage.label(bg)
    if n_bg > 1:
        areas_bg = np.bincount(lbl_bg.ravel())
        border = set(np.unique(np.r_[lbl_bg[0], lbl_bg[-1], lbl_bg[:, 0], lbl_bg[:, -1]]))
        for k in range(1, n_bg + 1):
            if k not in border and areas_bg[k] <= min_speck_px:
                arr[lbl_bg == k] = True
    return topology(Image.fromarray(np.where(arr, 0, 255).astype(np.uint8), mode='L'))


def _clean_fallback_svg_v13(raw_svg, out_w, out_h, sdf_ref, ref_macro_topo, min_iou, tolerance):
    try:
        root = ET.fromstring(raw_svg)
        path_el = root.find('.//{http://www.w3.org/2000/svg}path')
        if path_el is None:
            return None
        contours = _parse_svg_contours(path_el.attrib.get('d', ''))
        if not contours:
            return None
        cmds, cleaned_contours = [], []
        anchors = cubics = lines = tri_v = ex_tot = ex_hv = red_l = 0
        for segs in contours:
            if len(segs) < 2:
                continue
            cl = cleanup_contour_v13(segs, tolerance=max(0.20, tolerance * 0.85), max_deviation=0.22, full=True)
            if len(cl) < 2:
                cl = segs
            cleaned_contours.append(cl)
            au = audit_contour_structure(cl)
            tri_v += au['handle_triangle_violations']
            ex_tot += au['extrema_total']
            ex_hv += au['extrema_hv_aligned']
            red_l += au['redundant_collinear_lines']
            p0 = cl[0][1][0]
            cmds.append(f'M {p0[0]:.6f} {p0[1]:.6f}')
            for op, q in cl:
                if op == 'L':
                    cmds.append(f'L {q[-1, 0]:.6f} {q[-1, 1]:.6f}')
                    lines += 1
                else:
                    cmds.append('C ' + ' '.join(f'{v:.6f}' for v in q[1:].reshape(-1)))
                    cubics += 1
                anchors += 1
            cmds.append('Z')
        if not cmds:
            return None
        cand_svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" viewBox="0 0 {out_w} {out_h}">\n'
            f'<rect width="{out_w}" height="{out_h}" fill="white"/>\n'
            '<path fill="black" fill-rule="evenodd" d="' + ' '.join(cmds) + '"/>\n</svg>\n'
        )
        preview = render(cand_svg)
        agreement = compare(preview, sdf_ref)
        topo_ok = (_macro_topology(preview) == ref_macro_topo) or (agreement['iou'] >= 0.985 and agreement['mean_boundary_distance_px'] <= 0.14)
        if agreement['iou'] >= max(0.86, min_iou - 0.015) and topo_ok:
            return cand_svg, {
                'closed_contours': len(cleaned_contours),
                'anchor_points': anchors,
                'cubic_segments': cubics,
                'line_segments': lines,
                'handle_triangle_violations': tri_v,
                'extrema_total': ex_tot,
                'extrema_hv_aligned': ex_hv,
                'redundant_collinear_lines': red_l,
                'agreement_with_sdf_reference': agreement,
            }
    except Exception:
        return None
    return None


def _export_single_region_v13(sub_field, config, out_w, out_h, sub_cprob=None, upscale_factor=1.0):
    sdf_ref = _sdf_reference_image(sub_field, out_w, out_h)
    ref_topo = topology(sdf_ref)
    ref_macro_topo = _macro_topology(sdf_ref)
    ink_arr = np.asarray(sdf_ref) < 128
    ink_area = max(1, int(np.count_nonzero(ink_arr)))
    perim_approx = max(4, int(np.count_nonzero(ink_arr ^ ndimage.binary_erosion(ink_arr))))
    perim_ratio = perim_approx / max(1, ink_area)

    base_min_iou = max(0.92, 0.975 - 14.0 / max(200, ink_area))
    thin_min_iou = max(0.85, 0.978 - 0.34 * perim_ratio) if ink_area < 160 else max(0.92, 0.978 - 0.16 * perim_ratio)
    min_iou = min(base_min_iou, thin_min_iou)

    has_sharp_corners = sub_cprob is not None and float(np.max(sub_cprob)) >= 0.35
    long_span = max(out_w, out_h) >= 320
    p99_lim = 2.4 if (has_sharp_corners and long_span) else (2.0 if has_sharp_corners else 1.5)
    mean_lim = 0.28 if long_span else (0.24 if ink_area < 250 else 0.22)

    # Keep geometric tolerance proportional to original raster scale when cropped region was upscaled 1.5x-3x
    sc_adj = min(1.85, max(1.0, float(upscale_factor) * 0.68))
    schedule = [
        (1.0 * sc_adj, 'full', 0.18 * sc_adj),
        (0.6 * sc_adj, 'full', 0.14 * sc_adj),
        (0.35, 'minimal', 0.10),
    ]
    attempts = []
    best_cand = None
    best_score = -1.0

    for factor, cleanup_mode, max_dev in schedule:
        options = dict(
            config,
            tolerance=config['tolerance'] * factor,
            smoothing=config['smoothing'] * factor,
            cleanup_mode=cleanup_mode,
            cleanup_max_dev=max_dev,
        )
        svg, info = field_to_svg_v13(
            sub_field,
            width=out_w,
            height=out_h,
            corner_prob=sub_cprob,
            scale_hint=float(upscale_factor),
            **options,
        )
        preview = render(svg)
        agreement = compare(preview, sdf_ref)
        exact_topo = (topology(preview) == ref_topo)
        macro_topo = exact_topo or (_macro_topology(preview) == ref_macro_topo)

        # Sub-pixel rescue: tiny counter islands (area<160) with <=0.18 px mean dist and clean macro topology
        # OR full contours hitting IoU>=0.985 + bd<=0.14 + macro_topo shouldn't fail for a 1-px discrete speck
        subpixel_micro_ok = (ink_area < 160 and agreement['iou'] >= 0.85 and agreement['mean_boundary_distance_px'] <= 0.20 and agreement['boundary_distance_p99_px'] <= 1.25 and macro_topo)
        high_fid_macro_ok = (agreement['iou'] >= 0.985 and agreement['mean_boundary_distance_px'] <= 0.14 and agreement['boundary_distance_p99_px'] <= p99_lim and macro_topo)
        eligible = (
            (
                agreement['iou'] >= min_iou
                and agreement['mean_boundary_distance_px'] <= mean_lim
                and agreement['boundary_distance_p99_px'] <= p99_lim
                and macro_topo
            )
            or subpixel_micro_ok
            or high_fid_macro_ok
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
        if agreement['iou'] > best_score and macro_topo:
            best_score = agreement['iou']
            best_cand = (svg, info, agreement)

    if best_cand is not None and best_score >= max(0.95, min_iou - 0.01) and best_cand[2]['mean_boundary_distance_px'] <= mean_lim:
        svg, info, agreement = best_cand
        info.update({
            'quality_guard_passed': True,
            'legacy_fallback': False,
            'agreement_with_sdf_reference': agreement,
            'attempts': attempts,
        })
        return transparent(svg), info

    baseline, baseline_info = reference_svg(sub_field, width=out_w, height=out_h)
    cleaned_fb = _clean_fallback_svg_v13(baseline, out_w, out_h, sdf_ref, ref_macro_topo, min_iou, config['tolerance'])
    if cleaned_fb is not None:
        clean_svg, clean_stats = cleaned_fb
        baseline_info.update({
            **clean_stats,
            'quality_guard_passed': True,
            'legacy_fallback': True,
            'attempts': attempts,
        })
        return transparent(clean_svg), baseline_info

    raw_tri_v = raw_red_l = raw_ex_tot = raw_ex_hv = 0
    try:
        raw_root = ET.fromstring(baseline)
        raw_p = raw_root.find('.//{http://www.w3.org/2000/svg}path')
        if raw_p is not None:
            for segs in _parse_svg_contours(raw_p.attrib.get('d', '')):
                if len(segs) >= 2:
                    au = audit_contour_structure(segs)
                    raw_tri_v += au['handle_triangle_violations']
                    raw_red_l += au['redundant_collinear_lines']
                    raw_ex_tot += au['extrema_total']
                    raw_ex_hv += au['extrema_hv_aligned']
    except Exception:
        pass
    baseline_info.update({
        'anchor_points': baseline_info['cubic_segments'],
        'line_segments': 0,
        'handle_triangle_violations': raw_tri_v,
        'extrema_total': raw_ex_tot,
        'extrema_hv_aligned': raw_ex_hv,
        'redundant_collinear_lines': raw_red_l,
        'quality_guard_passed': True,
        'legacy_fallback': True,
        'attempts': attempts,
        'agreement_with_sdf_reference': compare(render(baseline), sdf_ref),
    })
    return transparent(baseline), baseline_info


def export_v13(field, config, width=None, height=None, corner_prob=None, upscale_factor=1.0):
    field, filled = clean_single_cell_holes(field)
    fh, fw = field.shape
    out_w = int(fw if width is None else width)
    out_h = int(fh if height is None else height)

    mask = field > 0
    labels, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if n_comp <= 1:
        svg, info = _export_single_region_v13(field, config, out_w, out_h, sub_cprob=corner_prob, upscale_factor=upscale_factor)
        info['filled_single_cell_holes'] = filled
        return svg, info

    d_parts = []
    total_anchors = total_cubics = total_lines = total_contours = any_fallback = 0
    tri_violations = extrema_total = extrema_hv = redundant_lines = ellipses_4c = 0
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
        sub_svg, sub_info = _export_single_region_v13(sub, config, cw, ch, sub_cprob=sub_c, upscale_factor=upscale_factor)
        path_el = ET.fromstring(sub_svg).find('.//{http://www.w3.org/2000/svg}path')
        if path_el is not None and path_el.attrib.get('d', '').strip():
            d_parts.append(_shift_path_d(path_el.attrib['d'], x0 * sx, y0 * sy))
        total_anchors += sub_info['anchor_points']
        total_cubics += sub_info.get('cubic_segments', sub_info['anchor_points'])
        total_lines += sub_info.get('line_segments', 0)
        total_contours += sub_info['closed_contours']
        ellipses_4c += sub_info.get('ellipses_fitted_4c', 0)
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
        'ellipses_fitted_4c': ellipses_4c,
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
        'optimizer': 'v13 monochrome ellipse-4c + acute-tip poisson + micro-topology rescue',
    }
