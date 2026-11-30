# Dữ liệu cặp ảnh – vector ký tự, phiên bản 1

Bộ dữ liệu được tạo từ **12 họ font khác nhau**, mỗi font dùng một kiểu chữ thường
(Regular/Book). Đây là dữ liệu chuẩn bị trước khi huấn luyện; chưa có model được train.

Đã có QC mở rộng: xem `QC_REPORT.md`, `metadata/qc_report.json` và
`metadata/near_similarity_report.json`. Các danh sách lọc tùy chọn nằm ở
`metadata/qc_filtered/<split>/manifest.jsonl`; chúng vẫn dùng đường dẫn tính từ
thư mục gốc bộ dữ liệu. Dữ liệu và manifest gốc được giữ nguyên.

## Số lượng

| Thành phần | Số lượng |
|---|---:|
| Họ font | 12 |
| Ký tự mỗi font | 196 |
| Vector SVG | 2.352 |
| Nhãn tọa độ JSON | 2.352 |
| Ảnh PNG | 7.056 |
| Kích thước mỗi ảnh | 256 × 256 pixel |

196 ký tự gồm A–Z, a–z, 0–9 và toàn bộ nguyên âm tiếng Việt với các dấu thanh,
cùng đ/Đ. Mỗi file chứa **một ký tự**, không phải một từ hay một dòng văn bản.
Không bao gồm khoảng trắng, dấu câu, chữ viết tay hoặc ảnh chụp thực tế.
Danh sách đầy đủ nằm trong `metadata/characters.json`.

## Cấu trúc thư mục

```text
glyph_vector_dataset/
  README.md
  config.json
  requirements.txt
  preview_fonts.png
  preview_variants.png
  train/
    images/<font_id>/U006E__clean_256.png
    images/<font_id>/U006E__smooth_128.png
    images/<font_id>/U006E__pixelated_64.png
    vectors/<font_id>/U006E.svg
    labels/<font_id>/U006E.json
    manifest.csv
    manifest.jsonl
  val/                   # cấu trúc tương tự train
  test/                  # cấu trúc tương tự train
  metadata/
    characters.json
    fonts.json
    stats.json
    validation_report.json
    manifest.csv         # toàn bộ dữ liệu
    manifest.jsonl
  sources/
    fonts/               # font gốc TTF/OTF, không sửa đổi
    licenses/            # thông báo bản quyền và giấy phép đi kèm font
  tools/
    generate_dataset.py
    validate_dataset.py
```

Tên file dùng mã Unicode để tránh lỗi chữ hoa/thường hoặc tên có dấu khi giải nén
trên Windows. Ví dụ `U006E` là chữ `n`; `U1EAF` là chữ `ắ`.

## Font và cách chia dữ liệu

| Tập | Font | SVG / nhãn | PNG |
|---|---|---:|---:|
| train | DejaVu Sans, DejaVu Serif, Liberation Sans, Liberation Serif, Noto Sans, Noto Mono, Latin Modern Roman, Latin Modern Sans | 1.568 | 4.704 |
| val | Liberation Mono, Open Sans | 392 | 1.176 |
| test | Noto Serif, Latin Modern Mono | 392 | 1.176 |

Chia theo **họ font**, không chia ngẫu nhiên từng ảnh. Cả ba phiên bản ảnh của cùng
một vector luôn ở cùng tập. Val/test dùng font không xuất hiện trong train, phù hợp
đánh giá khả năng dựng vector cho font chưa gặp. Các chữ giống nhau về hình học
vẫn có thể xuất hiện giữa những font khác nhau; cách chia này không tuyên bố mọi
đường nét trong các tập đều khác nhau.

Nếu mục tiêu sau này là phân loại ID của 12 font cố định, cần tạo một cách chia
khác có đủ 12 lớp trong train. Không dùng trực tiếp cách chia hiện tại cho bài toán
phân loại font với tập nhãn đóng.

## Cách tạo vector và ảnh

1. Đọc outline trực tiếp từ TTF/OTF bằng FontTools; không trace từ ảnh.
2. Bung glyph ghép thành đường nét thực, giữ đường thẳng và đường cong bậc hai/bậc ba.
3. Co giãn đồng đều và đặt giữa canvas SVG 256 × 256, có lề tối thiểu 24 đơn vị
   theo bounding box hình học. Trục x hướng phải, trục y hướng xuống.
4. Ghi SVG bằng `<path>` thật, không chứa `<text>`, không nhúng ảnh raster và
   không cần cài font để mở SVG.
5. Render SVG bằng CairoSVG để sinh ảnh đen trên nền trắng, grayscale 8 bit (`L`).

Các tọa độ lệnh được làm tròn đến 6 chữ số thập phân. Việc chuẩn hóa thay đổi vị trí,
kích thước và hệ trục; nó giữ hình dáng đường nét trong giới hạn làm tròn, không
giữ cách tổ chức điểm/contour của font theo từng byte. Font gốc được kèm nguyên vẹn
trong `sources/fonts/`, cùng SHA-256 trong `metadata/fonts.json`.

Mỗi ký tự được chuẩn hóa kích thước riêng theo bounding box. Do đó bộ này dành cho
ảnh ký tự đơn; không dùng vị trí tương đối của các ảnh để suy ra baseline, kerning
hoặc bố cục một dòng chữ. Nhãn vẫn lưu advance width, units per em, baseline và
ma trận biến đổi để tra lại thông tin gốc.

## Ba phiên bản PNG cho mỗi SVG

| `variant` | Cách sinh ảnh | Kích thước PNG lưu |
|---|---|---|
| `clean_256` | Render SVG trực tiếp ở 256 × 256, có khử răng cưa | 256 × 256 |
| `smooth_128` | Render ở 128 × 128, phóng lên bằng bilinear | 256 × 256 |
| `pixelated_64` | Render ở 64 × 64, phóng lên bằng nearest neighbor | 256 × 256 |

Ba ảnh dùng **cùng một SVG đích**. Đây là biến đổi cách raster hóa, không xoay hay
làm biến dạng glyph. Không coi ba ảnh đó là ba vector độc lập.

## Đọc dữ liệu trước khi train

Mỗi dòng manifest là một cặp ảnh–vector. `image`, `vector`, `label` là đường dẫn
**tính từ thư mục gốc `glyph_vector_dataset/`**, kể cả khi manifest nằm trong train.
Manifest còn ghi ký tự, font, split, phiên bản ảnh, số lệnh vector và checksum.
JSONL dùng UTF-8; CSV dùng UTF-8 có BOM để thuận tiện mở bằng Excel.

```python
from pathlib import Path
import json
from PIL import Image

root = Path("glyph_vector_dataset")
with (root / "train/manifest.jsonl").open(encoding="utf-8") as manifest:
    for line in manifest:
        item = json.loads(line)
        image = Image.open(root / item["image"]).convert("L")
        label = json.loads((root / item["label"]).read_text(encoding="utf-8"))
        target_commands = label["commands"]
        # Đưa image và target_commands vào Dataset/DataLoader của model bạn chọn.
```

Trong nhãn JSON:

- `commands`: chuỗi lệnh đích trong hệ tọa độ SVG 256 × 256.
- `path_d`: cùng chuỗi lệnh ở dạng thuộc tính `d` của SVG.
- `original_font_units_commands`: đường nét bung glyph ghép, trong hệ tọa độ font.
- `font_to_svg_matrix`: `[a, b, c, d, e, f]`, với `x' = a*x + c*y + e`,
  `y' = b*x + d*y + f`.
- `original_bbox_font_units`, `advance_width_font_units`, `units_per_em`:
  thông tin hình học gốc.

Mỗi phần tử `commands` có dạng `{"op": "Q", "values": [cx, cy, x, y]}`.
Các lệnh là tọa độ tuyệt đối, gồm:

| Lệnh | Số giá trị | Ý nghĩa |
|---|---:|---|
| M | 2 | Di chuyển đến x, y |
| L | 2 | Đường thẳng đến x, y |
| Q | 4 | Một điểm điều khiển và một điểm kết thúc |
| C | 6 | Hai điểm điều khiển và một điểm kết thúc |
| Z | 0 | Đóng contour |

Giữ nguyên thứ tự contour và quy tắc tô `nonzero`, kể cả contour lỗ và dấu tiếng Việt.
Số lệnh mỗi glyph khác nhau; pipeline train cần padding/mask và token kết thúc chuỗi.
Có thể chia tọa độ cho 256 để chuẩn hóa đầu vào model. Không clamp điểm điều khiển
theo bounding box đường biên: điểm điều khiển Bézier có thể nằm ngoài đường biên.

## Tạo lại và kiểm tra

Chạy trong môi trường Python có thư viện Cairo hệ thống (trên Debian/Ubuntu:
`libcairo2`). Máy Windows cũng cần một Cairo runtime phù hợp với CairoSVG.

```bash
python -m pip install -r glyph_vector_dataset/requirements.txt
python glyph_vector_dataset/tools/generate_dataset.py
python glyph_vector_dataset/tools/validate_dataset.py
python glyph_vector_dataset/tools/qc_dataset.py
```

Generator dùng font đã đóng gói, không tải thêm font và không bắt đầu huấn luyện.
Chạy lại sẽ ghi đè các file dữ liệu tương ứng trong thư mục gốc đã chọn.
Có thể chỉ định thư mục gốc bằng `--root /duong/dan/glyph_vector_dataset`;
thư mục đó cần có `config.json` và `sources/` trước khi chạy.

Validator kiểm tra mọi ảnh/nhãn/SVG và checksum, kích thước, ảnh không trống hoặc
bị cắt, cặp ký tự, số lượng lệnh, tính khớp ảnh render với nhãn, và việc tách font
giữa các tập. Validator cũng đối chiếu mọi ảnh sạch với outline font được xuất
bằng một SVG pen độc lập. Sai số cho phép ở bước đối chiếu độc lập là 2/255 mức xám
do làm tròn tọa độ và raster hóa; kết quả thực tế nằm trong `metadata/validation_report.json`.

## Phạm vi sử dụng

Đây là bộ dữ liệu khởi đầu để kiểm tra pipeline ảnh → vector, chưa phải bộ dữ liệu
đủ lớn để khẳng định model tổng quát tốt. Trước khi train model lớn, nên mở rộng
thêm font, ảnh thực tế và điều kiện raster hóa. Học từ pixel vẫn không bảo đảm
khôi phục duy nhất cách đặt điểm neo của một vector bất kỳ ngoài bộ dữ liệu.

Các giấy phép font nằm trong `sources/licenses/`; metadata từng font chỉ đến đúng
file thông báo tương ứng. Các font gốc được phân phối nguyên trạng cùng thông báo.
