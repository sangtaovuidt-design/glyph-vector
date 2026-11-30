# Kết quả QC mở rộng — bộ dữ liệu phiên bản 1

**Đạt yêu cầu bộ dữ liệu tối thiểu 10 font và đủ điều kiện chạy thử pipeline
ảnh → vector. Chưa có bằng chứng về độ chính xác của model trên ảnh thực tế.**

## Kiểm tra đã đạt

| Hạng mục | Kết quả |
|---|---|
| Font | 12 họ font khác nhau, font gốc và giấy phép được lưu kèm |
| Độ phủ | Đủ 196 ký tự/font, đối chiếu bằng danh sách tiếng Việt độc lập |
| Ghép cặp | 2.352 SVG + 2.352 nhãn JSON + 7.056 PNG, không thiếu file |
| Hình học | 5.719 contour đều đóng; không bị cắt hoặc lệch tâm |
| Đối chiếu font gốc | Đúng Unicode, glyph, bounding box, advance width, units per em và ma trận biến đổi |
| Raster hóa | Cả 7.056 ảnh khớp từng pixel với công thức xuất tương ứng |
| Ảnh sạch so với font nguồn | Sai số pixel lớn nhất = 0 trong phép đối chiếu SVG pen độc lập |
| Manifest | 14.112 dòng CSV đối chiếu khớp JSONL, gồm bản tổng và bản từng tập |
| Trùng chính xác | 0 nhóm trùng pixel grayscale; 0 nhóm trùng toàn bộ chuỗi lệnh vector |
| Tách tập | Không lặp font ID hoặc các phiên bản của cùng glyph giữa train/val/test |

## 37 ảnh cần lưu ý khi bắt đầu train

Ở ngưỡng nhị phân hóa 128, **37/7.056 ảnh (0,524%)** có số vùng nét rời hoặc
số lỗ khác bản sạch: 34 ảnh `pixelated_64`, 3 ảnh `smooth_128`.
Các thay đổi gồm dấu tiếng Việt chạm nhau và lỗ rất nhỏ không còn ở ngưỡng đó.
Có 27 ảnh thuộc train, 10 ảnh thuộc val, 0 ảnh thuộc test.

Đây là cảnh báo do độ phân giải/ngưỡng nhị phân hóa, không phải bằng chứng nhãn
SVG sai. Ảnh vẫn xuất đúng từ SVG và có ích để thử độ bền của model. Vì thế
dữ liệu và manifest gốc **được giữ nguyên**.

Đã tạo danh sách lọc tùy chọn tại `metadata/qc_filtered/<split>/manifest.jsonl`:

| Tập | Ảnh gốc | Ảnh sau lọc |
|---|---:|---:|
| train | 4.704 | 4.677 |
| val | 1.176 | 1.166 |
| test | 1.176 | 1.176 |
| Tổng | 7.056 | 7.019 |

Danh sách lọc vẫn giữ đủ toàn bộ 2.352 mẫu vector, vì mỗi glyph còn ảnh sạch.
Mọi đường dẫn trong manifest lọc vẫn tính từ thư mục gốc bộ dữ liệu.
Từng ảnh có cờ QC trong `metadata/sample_qc.jsonl`.
Xem `preview_qc_topology.png` để kiểm tra trực quan 24 trường hợp đầu.

## Font khác nhau vẫn có thể rất giống nhau

Đã so sánh **7.056 cặp cùng ký tự ở khác tập**, bằng IoU của mặt nạ nét
đen ở ngưỡng 128. Có 7 cặp đạt IoU ≥ 0,99, trong đó 3 cặp đạt ≥ 0,995.

Ví dụ chữ `l` của Open Sans và Latin Modern Sans có mặt nạ nhị phân giống nhau
(IoU = 1), mặc dù ảnh grayscale và chuỗi vector không trùng chính xác.
Chữ `u`, `k`, `n`, `h`, `e`, `ế` của Liberation Sans và Liberation Mono cũng
rất gần nhau. Điều này không chứng minh rò rỉ mẫu; nó cho thấy việc tách theo
tên họ font chưa đảm bảo các kiểu nét độc lập hoàn toàn.

Phép kiểm tra gần trùng này chỉ so sánh cùng Unicode giữa các tập, không kiểm
tra toàn bộ cặp khác ký tự hoặc mọi cách biểu diễn đường cong tương đương.
Khi cần benchmark nghiêm ngặt, nên thêm nhiều thiết kế khác nhau và tách cả
dòng font có chung thiết kế gốc. Xem `metadata/near_similarity_report.json`.

## Đủ để làm gì và còn thiếu gì

- **Đủ cho yêu cầu hiện tại:** ít nhất 10 font, chữ vector thật, ảnh xuất từ vector,
  nhãn ghép cặp, thư mục và manifest trước khi train.
- **Đủ để chạy thử model:** kiểm tra đọc dữ liệu, token hóa lệnh, học ảnh → đường
  cong và đo sai số trên font chưa xuất hiện trong train. Có thể bắt đầu bằng ảnh
  `clean_256` hoặc danh sách lọc, sau đó thêm các ảnh khó.
- **Chưa đủ để cam kết chất lượng sử dụng thực tế:** chỉ có 12 kiểu Regular/Book,
  8 font trong train, 3 cách raster hóa cố định, nền trắng và chữ được đặt giữa.
  Chưa có ảnh chụp, nền đa dạng, JPEG, phối cảnh, từ/câu, dấu câu, chữ viết tay.
- **Chưa chứng minh khôi phục đúng điểm neo:** model chưa được train/đánh giá;
  cùng hình có thể có nhiều chuỗi điểm neo. Nhãn hiện tại còn phụ thuộc font gốc
  về lệnh Q/C, điểm bắt đầu contour và thứ tự contour. Khi đánh giá, cần đo cả
  hình render/đường biên, thay vì chỉ so sánh từng token tọa độ.

## Tái lập kết quả

```bash
python glyph_vector_dataset/tools/validate_dataset.py
python glyph_vector_dataset/tools/qc_dataset.py
```

Kết quả máy đọc nằm trong `metadata/validation_report.json`, `metadata/qc_report.json`
và `metadata/near_similarity_report.json`. Chưa có quá trình train nào được chạy.
