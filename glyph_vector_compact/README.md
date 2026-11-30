# Model và SVG ít điểm neo — phiên bản v3

Đã fine-tune model và thay bước tạo đường Bézier để giảm điểm neo dư thừa.
Kết quả và giới hạn thực tế nằm trong `REFINEMENT_REPORT.md`.

## Hai phần được cải tiến

1. **Huấn luyện tiếp CNN:** bắt đầu từ checkpoint v2 epoch 9, dùng trường khoảng
   cách tính trực tiếp từ các đường Bézier gốc. Loss so khớp khoảng cách, gradient
   và đạo hàm bậc hai của sai số đường biên. Đã chạy thêm 5 epoch; chọn epoch bổ
   sung 1 theo điều kiện validation. Các epoch sau không qua điều kiện giữ IoU.
2. **Khớp đường vector:** nhận diện góc, dùng lệnh L cho đoạn thẳng, khớp cubic
   có Newton reparameterization và tối ưu tay nắm chung ở những chỗ nối mượt.
   Mỗi ảnh có kiểm tra độ lệch so với đường biên do mạng dự đoán; nếu cần, bộ
   xuất tự dùng nhiều điểm hơn hoặc quay về cách fit cũ để giữ hình.

**Model vẫn dự đoán đường biên, không trực tiếp giải mã các điểm neo của font.**
Phần giảm điểm chủ yếu do bộ khớp Bézier mới. Có thể có nhiều cách đặt điểm khác
nhau cho cùng một hình; số điểm và tọa độ không bảo đảm giống bản Expand gốc.

Một bước lọc chỉ lấp lỗ âm bị cô lập đúng 1 ô trên lưới model 128 × 128, tương
đương chi tiết rất nhỏ ở ảnh 256. Lỗ lớn và dấu chấm bên ngoài không bị bước này
xóa. Các giới hạn về ảnh ký tự đơn, nền sáng và font ngoài dữ liệu vẫn áp dụng.

## Chạy model

Cần Python và các thư viện trong `requirements.txt`; CairoSVG cần Cairo runtime
hệ thống. Model chạy CPU, không yêu cầu GPU.

```bash
python -m pip install -r requirements.txt
python infer.py b.tif --output b_compact.svg
```

Lệnh tạo SVG, PNG xem trước, trường dự đoán `.field.npy` và JSON thông tin lần
chạy. Mặc định dùng `run_v3/best.pt` và `run_v3/export_config.json`.
Nếu ảnh đã theo canvas 256 × 256 của bộ dữ liệu, thêm `--already-framed`.

SVG chỉ có path màu đen, nền trong suốt, không nhúng ảnh và không cần font.
Ảnh PNG xem trước được render trên nền trắng. Đơn vị tọa độ mặc định là canvas
256 × 256, không phải kích thước trang gốc của TIFF.

## Xem các file quan trọng

- `run_v3/best.pt`: checkpoint fine-tune được chọn; `last.pt` là checkpoint cuối.
- `parent_v2.pt`: checkpoint trước khi fine-tune, giữ để đối chiếu và tái lập.
- `run_v3/training_summary.json`, `history.jsonl`: số liệu train thực tế.
- `run_v3/export_calibration.json`: lựa chọn cấu hình dựa trên validation.
- `run_v3/evaluation/test_metrics.json`: so sánh cũ/mới trên 1.176 ảnh test.
- `run_v3/evaluation/per_sample_metrics.csv`: số liệu từng ảnh.
- `run_v3/evaluation/predictions/`: SVG và PNG mới của toàn bộ tập test.
- `demo_b/b_model_v3_compact.svg`: chữ b bạn cung cấp, chạy qua model mới.
- `demo_b/anchor_comparison.png`: ảnh đánh dấu các điểm neo cũ/mới.
- `demo_b/anchor_count_audit.json`: đếm điểm trực tiếp từ path SVG.
- `demo_b/b_model_v3_original_page.svg` và PDF: giữ vị trí chữ trên trang TIFF.

"Điểm neo" trong báo cáo là các đầu/cuối đoạn trên contour kín, bỏ điểm đóng
trùng và không tính các tay nắm điều khiển Bézier. Hình đánh dấu điểm dùng chính
SVG đã xuất, không phải hình minh họa do AI sinh.

## Huấn luyện lại

Cần bộ dữ liệu `glyph_vector_dataset_qc.zip` đã gửi trước đó. Cache huấn luyện
không đóng gói trong ZIP này vì có dung lượng lớn. Có thể dựng lại bằng
`data.prepare_cache`, rồi dựng target liên tục từ SVG bằng `geometric_targets.py`:

```python
from pathlib import Path
from data import prepare_cache
from geometric_targets import prepare

dataset = Path("/duong/dan/glyph_vector_dataset")
run = Path("run_new")
prepare_cache(dataset, run)
prepare(dataset, run / "cache", run / "targets")
```

Sau đó:

```bash
python refine_train.py --cache run_new/cache --targets run_new/targets --parent parent_v2.pt --run run_new --epochs 10 --lr 0.0003
```

Seed là 43; pipeline dùng các manifest đã lọc QC như v2: 4.677 ảnh train,
1.166 ảnh validation, 1.176 ảnh test. Ảnh chữ b của bạn không được thêm vào train.

Calibration dùng validation; evaluation so với PNG/CSV của gói v2
`glyph_vector_model_trained.zip` đã gửi trước đó. Chỉ định thư mục `run_v2` của
gói đó bằng `--parent-run`, thư mục cache đã tạo bằng `--cache`, và bộ dữ liệu
bằng `--data`:

```bash
python calibrate_export.py --run run_new --cache run_new/cache --parent-run /duong/dan/model_cu/run_v2 --data /duong/dan/glyph_vector_dataset
python evaluate_compact.py --run run_new --cache run_new/cache --parent-run /duong/dan/model_cu/run_v2 --data /duong/dan/glyph_vector_dataset
```

Suy luận bằng `infer.py` chỉ cần các file trong gói v3 này.

## Kiểm tra

```bash
python test_compact.py
```

Bao gồm đường tròn ít điểm, giữ lỗ, góc L/đoạn thẳng, lọc lỗ một ô và kiểm tra
checkpoint thực sự thay đổi trọng số, khớp lần forward đã lưu của chữ b.

Các mốc chất lượng là xấp xỉ hình học; IoU không phải tỷ lệ khôi phục đúng điểm
neo gốc. Tham số tolerance của bộ fit cũng không phải một bảo đảm về sai số so
với font gốc sau mọi bước xử lý. Xem số đo thực tế trong báo cáo.
