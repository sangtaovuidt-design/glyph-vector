# Báo cáo fine-tune và tinh gọn điểm neo v3

**Đã fine-tune model và kiểm tra SVG trên toàn bộ 1176 ảnh test.**
Chữ b của bạn giảm từ **50 xuống 25 điểm neo**.

## Train tiếp thực tế

- Dùng lại 4.677 ảnh train và 1.166 ảnh validation đã lọc QC; không thêm ảnh b của bạn vào train.
- Bắt đầu từ checkpoint v2 epoch 9. Chạy thêm **5 epoch**, chọn epoch bổ sung **1**.
- Thời gian vòng train tiếp: 3.40 phút.
- Validation geometric loss giảm từ 0.008206 xuống 0.005780.
- Checkpoint được chọn bằng validation geometric loss, với điều kiện IoU mask không thấp hơn checkpoint cha quá 0,2 điểm phần trăm.
- Cấu hình vector được chọn trên 95 ảnh validation thuộc 32 nhóm glyph, không dùng test để chọn cấu hình.
- Bản chọn ưu tiên chất lượng: mất không quá 0,15 điểm phần trăm IoU trung bình và tăng không quá 0,02px khoảng cách biên trên tập calibration.

## So sánh trên test — 256 × 256

| Chỉ số | V2 cũ | V3 mới |
|---|---:|---:|
| Điểm neo trung bình/ảnh | 90.30 | 59.67 |
| IoU so với ảnh sạch gốc | 98.280% | 98.197% |
| Khoảng cách biên trung bình | 0.1646px | 0.1731px |
| Ảnh có số vùng nét/lỗ khớp bản gốc ở ngưỡng 128 | 1175/1176 | 1175/1176 |

Điểm neo trung bình giảm **33.92%**.
IoU thay đổi -0.082 điểm phần trăm; khoảng cách
biên trung bình tăng 0.0086px.
Đây là mức đánh đổi đo được; không tuyên bố SVG giống hoàn toàn mọi điểm của bản gốc.

Thời gian đánh giá đầy đủ: 4.47 phút. Kết quả từng font, từng
loại ảnh và từng mẫu có trong JSON/CSV. Không có mẫu cần quay về bộ fit cũ:
0/1176. Một số mẫu dùng tolerance nhỏ hơn cấu hình
ban đầu theo điều kiện kiểm tra đường biên của chính mạng.

## Chữ b bạn cung cấp

- Đếm trực tiếp từ SVG: **50 → 25 điểm**, giảm **50%**.
- Đầu ra mới có 22 đoạn cubic và 3 đoạn thẳng.
- Giữ 2 contour: một đường ngoài và một lỗ chữ; không đếm tay nắm điều khiển vào số điểm neo.
- Khoảng cách biên trung bình so với ảnh đầu vào đã chuẩn hóa: cũ 0.130px, mới 0.222px.
- IoU so với chính ảnh đầu vào chuẩn hóa: cũ 98.638%, mới 97.724%.
  Đây là mức khớp raster, không phải so với một vector gốc được cung cấp độc lập.
- Có lọc 1 lỗ âm cô lập một ô trong trường dự đoán, trước khi tạo đường vector.

Xem `demo_b/anchor_comparison.png`: các chấm xanh là vị trí neo thật của hai file SVG.
File SVG mới có nền trong suốt và chỉ một compound path, không nhúng ảnh, không cần font.

## Phân biệt phần học và phần hình học

CNN đã được cập nhật trọng số bằng target khoảng cách liên tục tính từ vector.
CNN vẫn dự đoán trường đường biên. Sự giảm số điểm chủ yếu đến từ bộ fit Bézier
và tối ưu tay nắm chung sau dự đoán, không phải một decoder học trực tiếp chuỗi
điểm neo gốc. Chưa có bảo đảm khôi phục đúng bộ neo/tay nắm của font.

Kiểm tra mỗi ảnh so SVG ít điểm với cách fit dày của cùng trường dự đoán: IoU
tối thiểu 0,975, khoảng cách biên trung bình tối đa 0,25px, phân vị 99% khoảng
cách biên tối đa 1,5px và số vùng nét/lỗ giống nhau. Các ngưỡng này so với đường
biên của model, không phải bảo đảm sai số tối đa trên vector gốc chưa biết.
