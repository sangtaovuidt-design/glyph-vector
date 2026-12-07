"""Làm trơn điểm nối (G1) ở những chỗ không phải góc: bước cuối, tùy chọn, của hậu xử lý V13.

Vì sao (BH-020, chẩn đoán 07/12/2026 bằng _tam_thu_r2/chan_doan_khung.py trên ca khóa FR và SDASDASCX):
mọi điểm nối "khựng" (gãy 8-45°) của mốc v12 đều KHÔNG nằm ở điểm góc do detect_corners_v13 đặt. Chúng sinh ra lúc
khớp đường cong: compact_curves_v12.generate() thử nghiệm bình phương tối thiểu tự do cho cả hai tay nắm, bỏ qua hướng
tiếp tuyến được giao, nên hai đoạn cong kề nhau (hoặc cong kề thẳng) không chung tiếp tuyến; smooth_refit chỉ chạy ở
vài nhánh. Bước dọn đường sau đó coi mọi chỗ gãy dưới 25° là chỗ trơn nhưng không làm trơn lại.

Cách làm, cho từng điểm nối của một đường bao đã dọn xong:
- bỏ qua điểm nối trùng điểm góc do bước bắt góc đặt (trong `cach_goc_px`), điểm nối gãy từ `gay_toi_da` độ trở lên
  (để yên góc thật và góc do bước dọn vát tạo ra), và nối thẳng-thẳng (không làm trơn được mà không đổi hình);
- đặt hướng chung: nối thẳng-cong theo hướng đoạn thẳng; nối cong-cong theo phân giác hai tiếp tuyến;
- giữ nguyên điểm neo và hướng mới, tính lại độ dài tay nắm của các đoạn cong kề bên cho khớp hình đoạn cũ nhất
  (bình phương tối thiểu kiểu Schneider, có tham số hóa lại);
- chỉ nhận nếu đoạn mới lệch khỏi đoạn cũ không quá `lech_toi_da` px (đo hai chiều); không thì trả lại như cũ.
"""
import math

import numpy as np

from bezier_cleanup_v12 import _clamp_cubic, eval_cubic, segments_max_deviation


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else None


def _tt_dau(op, q):
    for v in q[1:] - q[0]:
        u = _unit(v)
        if u is not None:
            return u
    return None


def _tt_cuoi(op, q):
    for v in q[-1] - q[-2::-1]:
        u = _unit(v)
        if u is not None:
            return u
    return None


def _goc_gay(a, b):
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


def _khop_tay_nam(q_cu, d0, d1, so_mau=24):
    """Cubic mới cùng điểm đầu/cuối với q_cu, tay nắm đầu theo d0, tay nắm cuối theo -d1 (d1 là hướng đi tới tại điểm
    cuối), độ dài tay nắm khớp hình q_cu. None nếu không giải được."""
    p0, p3 = q_cu[0], q_cu[-1]
    u = np.linspace(0.0, 1.0, so_mau)
    pts = eval_cubic(q_cu, u)
    left, right = d0, -d1
    q = None
    for _ in range(3):
        t = u[:, None]
        s = 1.0 - t
        a1, a2 = 3 * s * s * t * left, 3 * s * t * t * right
        res = pts - (s ** 3 + 3 * s * s * t) * p0 - (3 * s * t * t + t ** 3) * p3
        c = np.array([[np.sum(a1 * a1), np.sum(a1 * a2)], [np.sum(a1 * a2), np.sum(a2 * a2)]])
        rhs = np.array([np.sum(a1 * res), np.sum(a2 * res)])
        if abs(np.linalg.det(c)) <= 1e-12:
            return None
        al = np.linalg.solve(c, rhs)
        chord = float(np.linalg.norm(p3 - p0))
        if min(al) <= chord * 1e-3 or max(al) > 3.0 * max(chord, 1e-6):
            return None
        q = np.array([p0, p0 + left * al[0], p3 + right * al[1], p3])
        # tham số hóa lại: chiếu mỗi điểm mẫu lên cubic mới (một bước Newton)
        val = eval_cubic(q, u)
        d = 3 * (q[1:] - q[:-1])
        dd = 2 * (d[1:] - d[:-1])
        tt = u[:, None]
        ss = 1 - tt
        first = ss * ss * d[0] + 2 * ss * tt * d[1] + tt * tt * d[2]
        second = ss * dd[0] + tt * dd[1]
        diff = val - pts
        den = np.sum(first * first + diff * second, axis=1)
        num = np.sum(diff * first, axis=1)
        step = np.divide(num, den, out=np.zeros_like(u), where=np.abs(den) > 1e-12)
        un = np.clip(u - np.clip(step, -0.1, 0.1), 0, 1)
        un[0], un[-1] = 0.0, 1.0
        if np.any(np.diff(un) < 0):
            break
        u = un
    # giữ tay nắm trong tam giác tiếp tuyến và tầm với <= 0,9 dây cung, như cap_handles của bước dọn
    return _clamp_cubic(q)[0] if q is not None else None


def lam_tron_noi(segments, diem_goc=(), lech_toi_da=0.25, gay_toi_da=30.0, cach_goc_px=0.75, gay_toi_thieu=0.5,
                 xs_tai=None, xs_giu=0.5, xs_giu_tu_gay=20.0):
    """Trả về (segments mới, thống kê). segments: danh sách ('L'|'C', mảng điểm) của MỘT đường bao kín.
    xs_tai: hàm (x, y) -> xác suất góc của model quanh điểm đó. Điểm nối gãy từ xs_giu_tu_gay độ trở lên mà xác suất
    >= xs_giu thì để yên: đó thường là một góc thật mà bước bắt góc dựng chưa đúng (vd góc trong bị tách thành hai chỗ
    gãy), làm trơn sẽ thành vết võng. Chỗ gãy nhỏ hơn thì luôn làm trơn, kể cả khi model cho xác suất cao (vai chữ R
    của CA-001 với GeoPrim: gãy 15,5°, xác suất 0,90): góc thật không bao giờ được vẽ đúng bằng một chỗ gãy nhỏ."""
    n = len(segments)
    tk = {'xet': 0, 'lam_tron': 0, 'qua_lech': 0, 'khong_giai': 0, 'bo_goc': 0, 'bo_LL': 0, 'bo_gay_lon': 0,
          'bo_xs_cao': 0}
    if n < 2:
        return segments, tk
    goc = np.asarray(diem_goc, dtype=float).reshape(-1, 2)
    cu = [(op, np.array(q, float)) for op, q in segments]
    out = [(op, q.copy()) for op, q in cu]
    # hướng đã chốt tại đầu/cuối mỗi đoạn cong (để đoạn bị sửa cả hai đầu dùng đúng hướng ở đầu kia)
    huong_dau = [None] * n
    huong_cuoi = [None] * n
    for i in range(n):
        j = (i - 1) % n  # điểm nối i: cuối đoạn j -> đầu đoạn i
        op_a, qa = out[j]
        op_b, qb = out[i]
        a, b = _tt_cuoi(op_a, qa), _tt_dau(op_b, qb)
        if a is None or b is None:
            continue
        gay = _goc_gay(a, b)
        if gay < gay_toi_thieu:
            continue
        P = qb[0]
        if len(goc) and float(np.min(np.hypot(goc[:, 0] - P[0], goc[:, 1] - P[1]))) <= cach_goc_px:
            tk['bo_goc'] += 1
            continue
        if gay >= gay_toi_da:
            tk['bo_gay_lon'] += 1
            continue
        if op_a == 'L' and op_b == 'L':
            tk['bo_LL'] += 1
            continue
        if xs_tai is not None and gay >= xs_giu_tu_gay:
            xs = xs_tai(float(P[0]), float(P[1]))
            if xs is not None and xs >= xs_giu:
                tk['bo_xs_cao'] += 1
                continue
        tk['xet'] += 1
        if op_a == 'L':
            huong_thu = [a]
        elif op_b == 'L':
            huong_thu = [b]
        else:
            # hướng chung chưa chắc là phân giác: thử vài hướng giữa a và b (0 = giữ đoạn trước, 1 = giữ đoạn sau)
            huong_thu = [h for h in (_unit((1 - f) * a + f * b) for f in (0.5, 0.35, 0.65, 0.2, 0.8, 0.0, 1.0))
                         if h is not None]
        tot = None
        for d in huong_thu:
            moi = {}
            ok = True
            if op_a == 'C':
                d0 = huong_dau[j] if huong_dau[j] is not None else _tt_dau('C', out[j][1])
                q = out[j][1] if _goc_gay(d, a) < 1e-6 else _khop_tay_nam(cu[j][1], d0, d)
                ok = q is not None
                if ok:
                    moi[j] = q
            if ok and op_b == 'C':
                d1 = huong_cuoi[i] if huong_cuoi[i] is not None else _tt_cuoi('C', out[i][1])
                q = out[i][1] if _goc_gay(d, b) < 1e-6 else _khop_tay_nam(cu[i][1], d, d1)
                ok = q is not None
                if ok:
                    moi[i] = q
            if not ok:
                continue
            lech = max(segments_max_deviation([cu[k]], [('C', q)]) for k, q in moi.items())
            if np.isfinite(lech) and (tot is None or lech < tot[0]):
                tot = (lech, d, moi)
        if tot is None:
            tk['khong_giai'] += 1
            continue
        lech, d, moi = tot
        if lech > lech_toi_da:
            tk['qua_lech'] += 1
            continue
        for k, q in moi.items():
            out[k] = ('C', q)
        if op_a == 'C':
            huong_cuoi[j] = d
        if op_b == 'C':
            huong_dau[i] = d
        tk['lam_tron'] += 1
    # giữ khép kín tuyệt đối
    for i in range(n):
        out[(i + 1) % n][1][0] = out[i][1][-1].copy()
    return out, tk
