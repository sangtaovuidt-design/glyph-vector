# Nghiên cứu bổ sung: góc nhọn, góc bo và chữ âm bản

Thư mục này chứa thử nghiệm riêng, không thay thế checkpoint V7–V12 hay sửa bộ xuất hiện có.
Ảnh FR người dùng cung cấp là mẫu kiểm tra lỗi; không coi raster/ảnh chụp Illustrator là vector chuẩn để train.

## Các kết luận đã đo

- Với V12-Embassy, vùng có FR từ ảnh 1582 × 672 được lấy ở bbox `[643, 67, 1442, 571]`, rồi thu từ 799 × 504 xuống 599 × 378, tức khoảng **75%**. Chữ cao khoảng 51 px chỉ còn khoảng 38 px tại đầu vào model.
- Khi giữ nguyên SDF dự đoán và thay corner probability bằng 0, các vùng cong trong R mềm lại nhưng các góc đúng của F cũng bị bo. Không thể sửa bằng cách tắt bắt góc trên toàn hình.
- Trên 6 hình chuẩn gồm hai cực tính và bán kính 3, 6, 12 px: SDF chuẩn + corner chuẩn có **0** nút gãy sai; SDF chuẩn + corner dự đoán có tổng **6** nút gãy sai; SDF dự đoán + corner chuẩn có **1**; cả hai dự đoán có **7**. Đây là ablation trên bộ khớp trực tiếp, cố ý không dùng fallback. Mẫu nhỏ này không phải benchmark tổng quát.
- Bỏ cleanup nhưng giữ bắt góc vẫn còn lỗi trên FR. Bước phát hiện/khôi phục góc trước cleanup cũng cần kiểm tra, không chỉ bước giảm node cuối cùng.
- Các hàm sinh chữ V12/Embassy được kiểm tra chủ yếu vẽ path đen trên nền trắng. Mẫu chữ trắng nằm trong thẻ đen cần được bổ sung có chủ đích. Chưa kết luận toàn bộ replay cũ hoàn toàn không có chữ âm bản.

Ảnh và số liệu gốc nằm trong `../outputs/Gemini_m8w7_research/`:

- `production_ablation.png`: ảnh gốc, đường zero của model, fit có corner, bỏ cleanup, bỏ corner.
- `diagnostics.json`: bbox, tỉ lệ, checkpoint và các phép thử crop 1×/2×/4×, hai cực tính.
- `oracle/results.json`: 48 phép thử kết hợp SDF chuẩn/dự đoán và corner chuẩn/dự đoán.

## Dữ liệu pilot và nhãn

`smooth_data.py` đọc đường L/Q/C gốc từ font. Q được chuyển chính xác sang C.
Góc nhọn được gắn nhãn từ độ đổi hướng **tiếp tuyến của đoạn gốc**, trước khi chia đường thành polygon.
Các đoạn cong liên tục, cạnh thẳng và góc nhọn có nhãn tách biệt.
SDF lấy khoảng cách tới mẫu đường gốc với bước không quá 0,15 px theo độ dài polygon điều khiển; đây là xấp xỉ, không gọi là khoảng cách giải tích chính xác.

- Train: Arial, Tahoma, Verdana và các trọng lượng cùng họ.
- Validation: Segoe UI.
- Test: Calibri; không dùng test để chọn epoch.
- Có chữ dương bản/âm bản, các chiều cao 28–144 px, bo 0–16 px, blur, downsample và JPEG.
- Mẫu pilot nhỏ chỉ dùng kiểm chứng hướng, chưa đủ để công bố chất lượng production.

## Pilot có giới hạn

`train_corner_pilot.py` fine-tune **riêng corner head**, giữ nguyên toàn bộ trunk và SDF, trộn 128 mẫu replay V9, kiểm tra 64 mẫu validation V9 và các font mới chưa train. Có kiểm tra trọng số SDF/trunk không thay đổi sau train.
Checkpoint pilot chỉ nằm trong thư mục thử nghiệm. Dù validation tốt hơn vẫn cần kiểm tra SVG cuối, góc bo, góc nhọn, độ thẳng và topology trước khi nâng thành model chính.

### Kết quả pilot đã chạy

Đã chạy **3 epoch trên RTX 3050**, 64 mẫu mới + 128 mẫu replay train, validation mới 16 mẫu và replay validation 64 mẫu. Trunk và SDF được kiểm tra không đổi trọng số.

| Chỉ số validation | Trước train | Sau epoch 3 |
|---|---:|---:|
| F1 góc, font chưa train | 0,91483 | 0,91358 |
| Đỉnh góc sai trên vùng cong / ảnh | 0,625 | 1,0625 |
| Recall góc trên replay cũ | 0,90592 | 0,86343 |
| F1 góc trên replay cũ | 0,78193 | 0,75917 |

**Cả 3 epoch đều bị gate từ chối.** `run_corner_pilot/best.pt` giữ epoch 0, tức baseline chưa sửa; `last.pt` là ứng viên thất bại, không dùng làm model chính. `summary.json` và `history.jsonl` ghi kết quả thực tế. Test cuối chỉ được chạy sau chọn epoch; vì không epoch nào đạt, nó đánh giá lại baseline, không phải model đã cải thiện.

Đây là bằng chứng chống lại việc chỉ train tiếp cấu hình cũ rồi coi loss giảm là thành công. Bộ pilot chỉ có 64 mẫu mới; nhãn native hiện dùng góc đổi hướng ≥25° và sigma 1,0 px, khác nhãn polygon cũ (36°, sigma 1,35 px). Cần hiệu chỉnh tương thích nhãn và tăng độ phủ, không quy hết thất bại cho một nguyên nhân hay chỉ tăng epoch.

Hướng tiếp theo trước full train:

1. Giữ các hình bo/nhọn có chung kích thước và raster gần giống nhau thành cặp đối chứng; lấy nhãn tiếp tuyến/độ bo từ vector gốc.
2. Hiệu chỉnh độ rộng heatmap, ngưỡng góc và hard-negative trên validation, giữ test theo họ font và tham số hình chưa từng dùng.
3. Bổ sung đủ chữ âm bản trong thẻ lớn, glyph nhỏ, góc bo 0,5–3 px, cạnh thẳng, giao L–C/C–C. Tránh thu nhỏ cả thẻ dựa vào độ dày mảng đen làm mất chi tiết chữ nhỏ.
4. Chỉ mở train SDF khi ablation raw zero contour chứng minh cần; tách lỗi SDF và lỗi corner để không đánh đổi góc bo lấy góc nhọn.
5. Nếu nhánh corner nhị phân vẫn không phân biệt tốt, thử nhánh phụ smooth/line với nhãn đã chuẩn bị. Tại export, ép G1 chỉ trên đoạn được xác nhận smooth và giữ đỉnh nhọn thật; không làm mượt mọi node.
6. Nghiệm thu trên **SVG cuối**: false-sharp, lost-fillet, sai tiếp tuyến, độ cong cạnh thẳng, topology và mẫu FR/nắp thùng đã khóa, ngoài IoU.

Chạy trên máy hiện tại:

```powershell
& 'C:\Users\Admin\Anaconda3\python.exe' v13_research\test_native_labels.py
& 'C:\Users\Admin\Anaconda3\python.exe' v13_research\diagnose_fr.py
& 'C:\Users\Admin\Anaconda3\python.exe' v13_research\smooth_data.py --train 64 --val 16 --test 16
& 'C:\Users\Admin\Anaconda3\envs\invsr_gpu\python.exe' v13_research\oracle_probe.py
& 'C:\Users\Admin\Anaconda3\envs\invsr_gpu\python.exe' v13_research\train_corner_pilot.py
```

Python Anaconda mặc định đang là Torch CPU. Môi trường `invsr_gpu` có Torch 2.5.1 / CUDA 12.1 và nhận RTX 3050 6 GB.

Kế hoạch train đầy đủ và các ngưỡng QC đề xuất nằm trong `full_training_proposal.json`. Đây là đề xuất, không phải kết quả đã đạt.

## Tài liệu đối chiếu

- [Joint Implicit Neural Representation for High-fidelity and Compact Vector Fonts, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Chen_Joint_Implicit_Neural_Representation_for_High-fidelity_and_Compact_Vector_Fonts_ICCV_2023_paper.pdf): SDF và corner field là hai nguồn thông tin riêng trong vector hóa font.
- [fontTools BasePen](https://fonttools.readthedocs.io/en/latest/pens/basePen.html): đọc các đoạn line/quadratic/cubic từ outline font, làm cơ sở cho nhãn tiếp tuyến gốc.
- [VectorArk, CVPR 2026](https://vectorark.github.io/): biểu diễn có độ bo rõ ràng và mô phỏng suy giảm raster; dùng để tham khảo hướng biểu diễn, không thay pipeline này bằng VLM lớn.
- [DiffVG](https://cseweb.ucsd.edu/~tzli/diffvg/): có thể bổ sung tối ưu Bézier theo raster dưới ràng buộc hình học; chưa được cài hoặc tích hợp trong thử nghiệm này.
