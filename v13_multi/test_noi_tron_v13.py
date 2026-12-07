"""Test hình học cho bước làm trơn điểm nối (noi_tron_v13.lam_tron_noi)."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'v12_multi'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bezier_cleanup_v12 import segments_max_deviation  # noqa: E402
from noi_tron_v13 import _goc_gay, _tt_cuoi, _tt_dau, lam_tron_noi  # noqa: E402

K = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0


def _vong_tron(r=20.0, lech_do=0.0):
    """Đường tròn 4 cubic; lech_do xoay tay nắm cuối của cung đầu để tạo một chỗ gãy giả."""
    segs = []
    for k in range(4):
        a0, a1 = k * math.pi / 2, (k + 1) * math.pi / 2
        p0 = np.array([r * math.cos(a0), r * math.sin(a0)])
        p3 = np.array([r * math.cos(a1), r * math.sin(a1)])
        t0 = np.array([-math.sin(a0), math.cos(a0)])
        t1 = np.array([-math.sin(a1), math.cos(a1)])
        segs.append(['C', np.array([p0, p0 + K * r * t0, p3 - K * r * t1, p3])])
    if lech_do:
        q = segs[0][1]
        v = q[2] - q[3]
        c, s = math.cos(math.radians(lech_do)), math.sin(math.radians(lech_do))
        q[2] = q[3] + np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
    return [(op, q) for op, q in segs]


def _gay_tai(segs, i):
    return _goc_gay(_tt_cuoi(*segs[i - 1]), _tt_dau(*segs[i]))


def test_lam_tron_cho_gay_gia_tren_duong_tron():
    segs = _vong_tron(lech_do=12.0)
    assert _gay_tai(segs, 1) > 10.0
    out, tk = lam_tron_noi(segs, lech_toi_da=1.0)
    assert tk['lam_tron'] >= 1
    assert max(_gay_tai(out, i) for i in range(4)) < 0.5
    assert segments_max_deviation(segs, out) <= 1.0 + 1e-6
    # điểm neo giữ nguyên
    for (_, a), (_, b) in zip(segs, out):
        assert np.allclose(a[0], b[0]) and np.allclose(a[-1], b[-1])


def test_giu_goc_da_bat_va_goc_lon():
    # hình vuông: 4 nối thẳng-thẳng 90°, không được đổi
    P = [np.array(p, float) for p in ((0, 0), (30, 0), (30, 30), (0, 30))]
    vuong = [('L', np.array([P[i], P[(i + 1) % 4]])) for i in range(4)]
    out, tk = lam_tron_noi(vuong)
    assert all(np.allclose(a, b) for (_, a), (_, b) in zip(vuong, out))
    # chỗ gãy 12° nhưng trùng điểm góc do bước bắt góc đặt: giữ nguyên
    segs = _vong_tron(lech_do=12.0)
    out, tk = lam_tron_noi(segs, diem_goc=[segs[1][1][0]], lech_toi_da=1.0)
    assert _gay_tai(out, 1) > 10.0 and tk['bo_goc'] >= 1
    # chỗ gãy 35° vượt gay_toi_da 30°: giữ nguyên
    segs = _vong_tron(lech_do=35.0)
    out, tk = lam_tron_noi(segs, lech_toi_da=5.0, gay_toi_da=30.0)
    assert _gay_tai(out, 1) > 30.0 and tk['bo_gay_lon'] >= 1


def test_khong_nhan_khi_lech_qua_gioi_han():
    segs = _vong_tron(lech_do=25.0)
    out, tk = lam_tron_noi(segs, lech_toi_da=0.01)
    assert tk['qua_lech'] >= 1
    assert all(np.allclose(a, b) for (_, a), (_, b) in zip(segs, out))


def test_noi_thang_cong_theo_huong_doan_thang():
    # đoạn thẳng rồi một cung lệch hướng 10°: tay nắm đầu cung phải xoay theo đoạn thẳng, đoạn thẳng giữ nguyên
    p0, p1 = np.array([0.0, 0.0]), np.array([20.0, 0.0])
    goc = math.radians(10.0)
    h = np.array([math.cos(goc), math.sin(goc)]) * 6.0
    cung = np.array([p1, p1 + h, np.array([34.0, 8.0]), np.array([38.0, 14.0])])
    ve = np.array([[38.0, 14.0], [0.0, 14.0]])
    ve2 = np.array([[0.0, 14.0], [0.0, 0.0]])
    segs = [('L', np.array([p0, p1])), ('C', cung), ('L', ve), ('L', ve2)]
    assert _gay_tai(segs, 1) > 9.0
    out, tk = lam_tron_noi(segs, lech_toi_da=1.0)
    assert _gay_tai(out, 1) < 0.5
    assert np.allclose(out[0][1], segs[0][1])


def test_luat_xac_suat_goc():
    def xs_cao(x, y):
        return 0.95
    # gãy nhỏ (12°) dù model chắc là góc: vẫn làm trơn
    segs = _vong_tron(lech_do=12.0)
    out, tk = lam_tron_noi(segs, lech_toi_da=1.0, xs_tai=xs_cao)
    assert _gay_tai(out, 1) < 0.5 and tk['bo_xs_cao'] == 0
    # gãy 25° và model chắc là góc: để yên
    segs = _vong_tron(lech_do=25.0)
    out, tk = lam_tron_noi(segs, lech_toi_da=5.0, xs_tai=xs_cao)
    assert _gay_tai(out, 1) > 20.0 and tk['bo_xs_cao'] >= 1
