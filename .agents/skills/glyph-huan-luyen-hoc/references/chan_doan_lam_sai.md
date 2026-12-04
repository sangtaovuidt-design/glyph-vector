# Chẩn đoán một kết quả vector hóa làm sai

Mục tiêu: biết lỗi nằm ở tầng nào trước khi sửa. Sửa nhầm tầng thường làm hỏng chỗ khác. Ví dụ ở CA-001: tắt bắt góc thì chữ R mượt, nhưng góc vuông của chữ F lại bị bo.

## 1. Tái hiện

- Ghi đúng lệnh, checkpoint (có sha256 nếu được), bộ hậu xử lý (V10/V12/V13) và ảnh nguồn.
- Tái hiện được lỗi rồi mới đi tiếp. Không tái hiện được thì hỏi người dùng đã chạy bằng gì.

## 2. Gọi tên loại lỗi

| Loại lỗi | Dấu hiệu trên SVG | Cách đo |
|---|---|---|
| Gãy góc giả | Điểm nối cubic có tiếp tuyến lệch lớn ở chỗ đáng ra cong mượt (lòng chữ R) | Độ gãy tiếp tuyến tại điểm nối (`qc_corners.py`) |
| Mất bo | Góc bo nhỏ thành góc nhọn (nắp thùng) | So bo nguồn với đỉnh vector khi phóng lớn; bán kính dưới 1 px ở đầu vào thì chỉ báo "thiếu mẫu" |
| Cạnh lượn hoặc nghiêng | Cạnh thẳng bị chia nhiều đoạn, gãy vài độ | Độ lệch pháp tuyến dọc cạnh, số đoạn L liên tiếp gần thẳng hàng |
| Mất nét mảnh | Nét mảnh, khe hẹp, chấm nhỏ biến mất hoặc dính | thin_gap_iou, so topology (số thành phần, số lỗ) |
| Sai topology | Thừa hoặc thiếu lỗ, dính hai chữ | `topology_matches` trong evaluate |
| Sai cực tính | Chữ trắng trên nền đen bị lấy nhầm vùng | Xem ảnh đầu vào sau tiền xử lý |

## 3. Tách tầng gây lỗi

Thử theo thứ tự. Mỗi bước loại trừ một tầng.

1. **Ảnh vào.**
   - Ảnh có bị thu nhỏ trước khi vào model không? CA-001 bị thu còn khoảng 75%, chữ cao khoảng 51 px chỉ còn 38 px.
   - Thử crop vùng lỗi ở 1×, 2×, 4× (`v13_research/diagnose_fr.py` có sẵn cách làm).
   - Lỗi biến mất khi phóng to thì vấn đề là độ phân giải đầu vào, không phải model.
2. **SDF.**
   - Xem đường zero của SDF dự đoán (trước mọi hậu xử lý).
   - Đường zero đã sai hình (lượn, mất nét, dính) thì lỗi ở SDF.
3. **Corner head.**
   - Giữ SDF dự đoán, thay corner bằng 0, rồi bằng nhãn chuẩn nếu có (`v13_research/oracle_probe.py`).
   - Trên 6 hình chuẩn của CA-001, kết quả là:

     | SDF | Corner | Số nút gãy sai |
     |---|---|---|
     | chuẩn | chuẩn | 0 |
     | chuẩn | dự đoán | 6 |
     | dự đoán | chuẩn | 1 |
     | dự đoán | dự đoán | 7 |

     Tức là lỗi chủ yếu nằm ở corner head.
4. **Hậu xử lý.**
   - Giữ nguyên SDF và corner, bỏ cleanup hoặc giảm điểm neo.
   - Lỗi xuất hiện chỉ khi bật cleanup thì sửa ở `bezier_cleanup_*` hoặc `compact_curves_*`, không train lại.
   - Nhớ rằng V13 chỉ đổi hậu xử lý mà đã giảm lỗi tay nắm khoảng 20 lần (BH-005).

## 4. Sửa và chặn

- **Sửa đúng tầng.**
  - Lỗi ở ảnh vào: sửa tiền xử lý hoặc tỉ lệ crop.
  - Lỗi ở hậu xử lý: sửa luật khớp đường cong, rồi thêm test hình học (kiểu `test_v13_geometry.py`).
  - Lỗi ở corner hay SDF: thêm dữ liệu có chủ đích (cặp hình đối chứng bo và nhọn, nhãn tiếp tuyến lấy từ vector gốc của font), rồi train theo `quy_tac_huan_luyen.md`.
- **Sau khi sửa:**
  - chạy lại ca đó;
  - chạy lại mọi ca khóa khác;
  - chạy bộ kiểm hồi quy nếu đụng tới model.
- **Ghi lại:**
  - Ghi chẩn đoán vào ca (`ca-cap-nhat --chan-doan`).
  - Ghi bài học nếu có điều mới.
  - Đề xuất một phép kiểm giữ cho lỗi không quay lại: một test, một ca khóa, hoặc một luật trong script kiểm.
- **Đặt `da_sua` chỉ khi người dùng xác nhận.**

## Công cụ có sẵn trong dự án

- `outputs/Gemini_m8w7_qc/qc_corners.py`: đo độ gãy tiếp tuyến tại điểm nối trên SVG đã giao. Đang viết cứng cho ảnh Gemini_m8w7, cần tổng quát hóa nếu dùng cho ca khác.
- `v13_research/diagnose_fr.py`: thử crop 1×/2×/4×, hai cực tính, bỏ corner, bỏ cleanup.
- `v13_research/oracle_probe.py`: kết hợp SDF/corner chuẩn và dự đoán trên hình chuẩn.
- `v12_multi/audit_svg_paths.py`, `bezier_cleanup_v12.audit_contour_structure`: vi phạm tam giác tay nắm, cực trị H/V, đoạn thẳng thừa.
- `v13_multi/evaluate_v13.py`: đánh giá toàn bộ hậu xử lý V13 trên tập test. Luôn truyền `--checkpoint`.
