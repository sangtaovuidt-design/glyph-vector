# Kế hoạch sửa quy trình huấn luyện (tuần 07–11/12/2026)

Thống nhất với người dùng ngày 05/12/2026: lên kế hoạch trước, làm vào tuần sau. Khi làm, đánh dấu `[x]` vào từng việc và ghi số đo thực tế vào cạnh việc đó.

> **Cập nhật 05/12/2026, 00:40:** tối 04/12 đã có thêm **V13-GeoPrim**.
> - Checkpoint `v13_multi/run_v13_geoprim/best.pt`, train tiếp từ `run_v12_negfonts/best.pt`.
> - Replay vẫn thiếu v11 và v8.
> - `infer_v13.py` và `evaluate_v13.py` đã đổi mặc định sang bản này.
>
> Việc đầu tiên của thứ 2: chạy `kiem_hoi_quy.py --checkpoint geoprim=v13_multi/run_v13_geoprim/best.pt`. Thêm `prepare_geoprim_data.py` vào kiểm tra nếu nó dùng font. Coi geoprim là "model đang dùng" trong mọi phép so sánh dưới đây (BH-012).

## Đích đến (đo được)

1. `kiem_ro_ri_font.py` báo **0 xung đột nặng**. Ngày 05/12 đang có 19 nặng, 4 nhẹ.
2. Model mới **không `GIAM_THAT` ở tập nào** so với mốc `run_v12/best.pt` (`kiem_hoi_quy.py`). Riêng ảnh mờ (v11_blur) phải lấy lại khoảng 0.909 IoU và khoảng 0.675 corner F1 theo nhãn. Model đang dùng (negfonts) hiện là 0.9035 và 0.638. v8 corner F1 cũng phải về mức mốc.
3. Chọn model bằng **cả số trên SVG cuối**: fallback, lỗi tay nắm, topology, p99, và các ca khóa.

## Số đo ngày 05/12/2026 (điểm xuất phát)

`hoc_huan_luyen/bao_cao/hoi_quy_2026-12-05.json` (GPU, theo nhãn), negfonts so với v12:

| Tập | mask IoU | thin-gap | corner F1 |
|---|---|---|---|
| v11_blur | −0.0057 GIẢM THẬT | −0.0180 GIẢM THẬT | −0.0369 GIẢM THẬT |
| v8 | ổn định | ổn định | −0.0226 GIẢM THẬT |
| v12, cyrpack, embassy, knockout, negfonts | tăng hoặc ổn định | tăng | tăng (trừ v12 ổn định) |

Một số mức tăng (cyrpack, negfonts, v12) có thể bị thổi phồng vì font trùng (BH-001). Chỉ tin sau khi sinh lại dữ liệu sạch.

## Nguyên tắc suốt tuần

- **Không xoá, không ghi đè** cache hay checkpoint cũ. Đồ mới để trong thư mục mới (đề xuất `v14_multi/`, `data_cache_*_r2`).
- **Môi trường:** env `invsr_gpu` cho mọi thứ có torch. File tạm để trên ổ D (ổ C chỉ còn khoảng 52 GB).
- **Đầu mỗi ngày:** `so_bai_hoc.py tom-tat`.
- **Cuối mỗi ngày:** ghi bài học mới và cập nhật bằng chứng.

## Thứ 2: mốc ban đầu và sổ font chung

> **Tiến độ 07/12/2026.** Xong phần máy làm được. Còn chờ người dùng duyệt sổ font và quyết việc tải font OFL. Chi tiết ở `hoc_huan_luyen/bao_cao/so_font_de_xuat_2026-12-07.md`.
> - GeoPrim so với v12 (`hoi_quy_2026-12-07_geoprim.json`): v11_blur giảm thật ở cả 3 chỉ số (mask −0.0068, thin −0.0192, corner −0.0219); v8 corner −0.0160. **Không đạt cổng.**
> - Thống kê thiệt hại cả chuỗi (v10 → GeoPrim) để bàn giao: `hoc_huan_luyen/bao_cao/thong_ke_thiet_hai_2026-12-07.md`. Ảnh mờ hỏng từ bước embassy; góc trên v8 giảm thật từ bước knockout.

- [x] **Commit trạng thái hiện tại.** Commit 558c9fa9, nhãn cục bộ `truoc-khi-sua-2026-12`.
- [x] **Ghi sha256** của mốc v12, geoprim và negfonts vào `cau_hinh.json`. `kiem_hoi_quy.py` giờ dừng nếu mốc bị thay.
- [ ] **Người dùng duyệt `nhom_thiet_ke`** (nay là các nhóm trong `hoc_huan_luyen/so_font.json`, mục nào có `ngo` là ca còn ngờ). Có bảng mẫu `so_font_mau_chu_2026-12-07.png`. Các trường hợp còn ngờ:
  - Arial với Helvetica/Swiss;
  - Century (Monotype) với UTM Centur với Century751;
  - các font UTM có phải bản Việt hóa của một font gốc khác không.
- [x] **Lập sổ font chung**: bản đề xuất `hoc_huan_luyen/so_font.json` (116 nhóm: 56 train, 29 val, 30 test, 1 không dùng) và `so_font_tep.json` (677 file kèm sha256). Lệnh: `so_font.py`. Gom từ:
  - manifest v7/v8;
  - 4 script v12 (negfonts, knockout, embassy, cyrpack);
  - `v13_research/smooth_data.py`.

  `kiem_ro_ri_font.py --liet-ke-ho` in sẵn họ của từng file.
- [x] **Quy tắc gán khi trùng** (đã áp vào sổ đề xuất; `prepare_geoprim_data.py` không dùng font):
  - Nhóm đang ở val/test của manifest v8 (dữ liệu cache v8/v9/v11/v12) giữ ở val/test: Georgia, Bodoni BT, UTM Centur, và các font val/test khác của v8. Gỡ chúng khỏi train của negfonts và embassy.
  - Các xung đột còn lại phải chọn một phía rồi thay font cho phía kia. Danh sách đầy đủ ở `hoc_huan_luyen/bao_cao/ro_ri_font.json`: Segoe UI, Calibri, Century Gothic, Artifakt Element, Montserrat, Futura BT, Swiss 721 (Cn, WGL4) / UTM Swiss / UTM Helve, Roboto Slab, Times New Roman, Segoe Script, UTM Edwardian, UTM Copperplate, Clarendon BT, GeoSlab703, Century751.
  - AlexBrush, Allura, Parisienne, Tangerine chỉ xung đột với cache v7 (mức nhẹ, qua tổ tiên; xem BH-010). Nên dọn nhưng không gấp.
  - `v13_research` cần val/test mới, vì Segoe UI và Calibri đã được train.
- [x] **Đếm font mỗi loại** (`so_font.py dem`). Đã bù từ font có sẵn trên máy. Còn thiếu: serif tương phản (val 2), slab (val 2, test 2). Nếu gộp siêu họ Century thì train serif tương phản chỉ còn Playfair. Chờ người dùng đồng ý tải font OFL.
- [x] **Chép font** vào `hoc_huan_luyen/font_kho` (662 file, 692 MB, kiểm sha256 đủ 662, đã thêm vào `.gitignore`).
- [x] **Mở rộng `kiem_ro_ri_font.py`** để đọc sổ: `lech_so`, `chua_xep`, `bi_loc`. Ngày 07/12 nó báo 19 nhóm xung đột nặng, 67 chỗ lệch sổ (danh sách việc của thứ 3) và 8 font negfonts bị lọc âm thầm.

**Xong khi:** 0 xung đột nặng trên cấu hình mới và người dùng đã duyệt sổ font.

## Thứ 3: sửa script sinh dữ liệu và sinh lại

- [ ] **Sửa 4 `prepare_*.py`:**
  - Lấy font từ sổ chung theo phần và loại.
  - Thiếu font thì dừng (bỏ `_pick_existing` / `_resolve_fonts` âm thầm).
  - Ghi `*_meta.json` cho từng mẫu: font, nhóm, chiều cao, kiểu làm nhiễu.
- [ ] **Thêm 4 script mới vào `nguon_font`** của `cau_hinh.json`, chạy `kiem_ro_ri_font.py`.
- [ ] **Sinh lại 4 bộ vào thư mục mới:** mỗi bộ khoảng 15–25 phút với 12 worker, tổng khoảng 9 GB.
- [ ] **QC:** xem ảnh qc, đếm mẫu theo loại.
- [ ] **Thêm 4 bộ `_r2` vào `bo_kiem_hoi_quy`.** Giữ bộ cũ thêm một thời gian để so.

**Xong khi:** có 4 cache mới, kiểm rò rỉ sạch, có meta từng mẫu.

## Thứ 4: bộ kiểm hồi quy đầy đủ và train lại gộp (chạy qua đêm)

Phần đo pixel đã có từ 05/12: `kiem_hoi_quy.py`. Cần làm thêm:

- [ ] **Đo trên SVG cuối:** mỗi tập lấy khoảng 50 nhãn, chạy hậu xử lý V13, ghi fallback, lỗi tay nắm, topology, p99. Gộp vào báo cáo của `kiem_hoi_quy.py` (thêm tùy chọn `--svg`).
- [ ] **Biến các ca khóa thành lệnh chạy được:** CA-001 (Gemini_m8w7) cùng `thetys_xanh`, `sdasdascx`. Tổng quát hóa `qc_corners.py` để đo độ gãy tiếp tuyến cho ca bất kỳ.
- [ ] **Đối chiếu mặc định của `infer_v13.py` / `evaluate_v13.py`** (hiện là `run_v13_geoprim/best.pt`) với kết quả kiểm hồi quy. Chỉ giữ nếu nó không `GIAM_THAT`.
- [ ] **Viết script train gộp** `v14_multi/train_v14_gpu.py`:
  - **Xuất phát** từ `run_v12/best.pt`.
  - **Dữ liệu mỗi epoch** khoảng 38–40 nghìn mẫu, bốc lại mỗi epoch:

    | Bộ | Số mẫu |
    |---|---|
    | v12 gốc | khoảng 8.000 |
    | v11_blur | khoảng 6.000 |
    | v9 | khoảng 4.000 |
    | v8 | khoảng 3.000 |
    | cyrpack_r2 | khoảng 4.000 |
    | embassy_r2 | khoảng 4.000 |
    | knockout_r2 | khoảng 3.500 |
    | negfonts_r2 | khoảng 6.000 |

  - **L2-SP** cố định ở v12; corner head cũng được neo (hệ số nhẹ hơn); corner LR khoảng 8e-5; không weight decay trên tham số đã neo.
  - **Có `--resume`**; lưu `last.pt` mỗi epoch.
  - **Sau mỗi epoch** chạy `kiem_hoi_quy.py` (khoảng 1 phút trên GPU).
  - **Ghi vào `training_summary.json`:** sha256 mốc, phiên bản sổ font, dấu vân tay cache.
- [ ] **Chạy 8–10 epoch:** khoảng 11 phút mỗi epoch ở 60 mẫu/giây, tổng khoảng 2–2,5 giờ.

## Thứ 5: đọc kết quả, chạy lượt hai nếu cần

- **Còn `GIAM_THAT` ở v11_blur hoặc v8:** tăng tỉ lệ bộ đó, hạ LR trunk, hoặc khóa các lớp đầu.
- **Kém negfonts/knockout hiện tại vượt khoảng tin cậy:** tăng tỉ lệ hai bộ đó.
- **Lượt đối chứng (tùy chọn):** L2-SP 60 so với 150; có và không có negfonts/knockout.
- **Ghi bài học** cho mọi điều bất ngờ.

## Thứ 6: nghiệm thu bằng SVG cuối

- [ ] **Đo lại cả model đang dùng lẫn model mới** trên **test sạch** (bộ `_r2`) và test v9/v12, cùng hậu xử lý V13. Số cũ của negfonts có phần nhờ font trùng.
- [ ] **Người dùng mở các ca khóa trong Illustrator** và so cạnh nhau.
- [ ] **Chỉ đổi checkpoint mặc định** (`infer_v13`, MCP, skill glyph-vector, README) khi: không `GIAM_THAT`, số SVG không kém đi, và người dùng đồng ý.
- [ ] **Commit:** script, `cau_hinh.json`, sổ font, sổ bài học, báo cáo. Cập nhật trạng thái các bài học đã chặn (`da_chan`).

## Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Thiếu font cho val/test sau khi gỡ trùng | Tải font OFL (hỏi trước) hoặc cân lại |
| Model gộp kém bản chuyên biệt một chút | Chấp nhận nếu trong khoảng tin cậy |
| Laptop nóng, ngắt giữa chừng | Có `--resume`, lưu mỗi epoch |
| Train không cải thiện thêm | Vẫn có lợi: lấy lại phần ảnh mờ đã mất và có số đo trung thực. Sau đó dồn sức vào hậu xử lý |
