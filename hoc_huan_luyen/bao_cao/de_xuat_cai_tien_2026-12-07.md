# Đề xuất cách cải thiện tốt nhất (07/12/2026, sau khi đọc tài liệu)

Người dùng: "bạn tự đọc tài liệu và tự đề xuất cách tốt nhất cho tui".
Danh sách nguồn: `bao_cao/phuong_phap_the_gioi_2026-12-07.md`.

## Đã đọc gì, rút ra gì

**Potrace** (Selinger 2003). Claude tự đọc toàn văn, mục 2.2–2.4. Đây là phần khớp nhất với lỗi đang còn.
- **Đa giác tối ưu (2.2.4):** chọn đa giác ít cạnh nhất ôm sát đường biên; cùng số cạnh thì chọn cái lệch ít nhất. Một
  cạnh thẳng vì vậy luôn là **một** đoạn, không bị tách đôi như cạnh chữ F (hai đoạn gãy 6,4°).
- **Đặt đỉnh (2.3.1):** mỗi đỉnh đặt tại **giao điểm của hai đường thẳng khớp tốt nhất** của hai cạnh kề, giữ trong ô
  một pixel quanh điểm gốc. Một góc vì vậy là **một** đỉnh, không bị tách thành hai chỗ gãy như góc trong chữ F
  (13,6° + 76,4°).
- **Góc hay cong (2.3.3):**
  - Đường cong luôn nối tại trung điểm cạnh đa giác và tiếp xúc với cạnh đó, nên liền tiếp tuyến (G1) ngay từ cách
    dựng; không cần bước vá.
  - Góc được quyết bằng một số α tính từ hình học. Theo bài: góc được ưu tiên khi hai cạnh gặp nhau ở góc gắt, **và cả
    khi hai cạnh dài gặp nhau ở góc nhỏ**. Vì vậy cạnh thẳng dài của chữ in giữ được góc gọn, còn chỗ cong ngắn thì
    được bo.
- **Gộp đường cong (2.4):** gộp các đoạn cong liền nhau cùng chiều cong, tổng đổi hướng dưới 179°, thành một đoạn giữ
  nguyên diện tích, với dung sai 0,2 px.

**Levien 2021/2023** (qua báo cáo đọc trang):
- Khớp Bézier giữ cứng tiếp tuyến hai đầu, chỉ tìm độ dài hai tay nắm sao cho **diện tích** và **mô-men** bằng đường
  gốc. Ra một phương trình bậc bốn giải thẳng, có tới ba nghiệm tốt, chọn nghiệm lệch ít nhất. Giữ diện tích nghĩa là
  giữ lượng mực.
- Chặn tay nắm quá dài (hệ số δ trên khoảng 0,85) để tránh "bướu".
- Tác giả nói chưa thử trên dữ liệu nhiễu.

**WiSE-FT** (qua báo cáo đọc trang):
- Trộn **mọi** trọng số theo tỉ lệ α; bài khuyên α = 0,5 khi chưa biết gì.
- Điều kiện: hai model phải "đi chung một đoạn đường huấn luyện", tức là model mới được tinh chỉnh từ model cũ.
- Bài **chỉ thử phân loại ảnh** trên model lớn huấn luyện sẵn; không có bằng chứng cho bài toán như của mình.
- V14 được tinh chỉnh từ mốc v12 với tốc độ học nhỏ và neo chặt, nên đúng điều kiện. Model không có lớp chuẩn hóa (đã
  kiểm), nên trộn thẳng được. Phải **tự đo**.

**Multi-implicit fonts (NeurIPS 2021) và msdfgen** (qua báo cáo đọc trang):
- Model xuất 3 kênh khoảng cách, lấy trung vị. Góc là giao của hai đường cong con, nên giữ nhọn khi phóng to (train
  64×64, thử tới 1024).
- Họ **không** dùng nhãn 3 kênh toàn cục. Lý do họ nêu: cách tô màu cạnh của msdfgen không có dạng chuẩn, mạng khó
  học. Thay vào đó họ giám sát cục bộ quanh từng góc.
- Chỉ thử trên ảnh chữ sạch; không thử ảnh mờ, ảnh scan hay nét mảnh; không có số đo riêng cho góc.
- Với dự án này (ảnh thật, mờ, AI phóng to) đây vẫn là **cược nghiên cứu**, chưa có bằng chứng.

## Kết luận: làm theo thứ tự này

Nguyên tắc: sửa đúng chỗ đã đo được là có lỗi. Tối 07/12:
- chữ R và phần lớn điểm khựng là lỗi **dựng đường cong** (BH-021);
- hai lỗi chữ F cũng thuộc loại đó;
- corner head bắn thừa là lỗi **model**, nhưng chỉnh số đo không đổi được SVG (BH-019);
- cổng chấm không thấy độ trơn (BH-020).

### Bước 1. Đo đúng cái người dùng thấy (rẻ, làm trước)
- Thêm số đo **nhảy độ cong (G2)** ở điểm neo vào `chay_ca_khoa.py`, cạnh số đo gãy tiếp tuyến hiện có.
- Người dùng gom **10–20 ảnh thật** đủ loại (in rõ, mờ, AI phóng to, chữ trắng trên nền đen, chữ script, logo bao bì).
  Với mỗi ảnh, chỉ ra vài chỗ phải nhọn và vài chỗ phải bo.
- Từ đó, mọi thay đổi sau (hậu xử lý hay train) đều được chấm trên ảnh thật, không chỉ trên ảnh tổng hợp.

### Bước 2. Dựng đường kiểu Potrace cho phần thẳng và góc (sửa chữ F, lợi cho mọi model)
- **Trên đường biên dưới pixel của SDF**, tìm đa giác ít cạnh nhất, với điều kiện "thẳng" là độ lệch ≤ dung sai.
- Đặt mỗi đỉnh tại giao điểm hai đường khớp tốt nhất.
- Quyết góc hay cong theo kiểu α của Potrace, **cộng thêm xác suất góc của model** làm tín hiệu phụ. Hiện góc chỉ dựa
  vào model và ngưỡng góc cục bộ.
- Đoạn cong: nối tại trung điểm cạnh, tiếp xúc với cạnh, nên G1 từ cách dựng. Độ dài tay nắm chọn theo diện tích và
  mô-men (Levien) thay vì bình phương tối thiểu tự do (lỗi gốc ở `generate()`).
- Nếu bước này làm đúng thì có thể **bỏ bước vá làm trơn**.
- **Giá:** viết lại phần khớp trong `compact_curves_v13` (vài ngày công). Giữ bản cũ sau một công tắc như đã làm với
  làm trơn, rồi đo bằng ca khóa và SVG 8 tập.

### Bước 3. Trộn trọng số mốc với V14 (WiSE-FT), đang đo
Không phải train lại. Nếu một tỉ lệ trộn qua cổng mà mượt bằng mốc thì có một ứng viên tốt hơn ngay. Kết quả ghi ở mục
cuối.

### Bước 4. V15, chỉ sau bước 1–3
- **Dữ liệu:** làm xấu ảnh hai lượt kiểu Real-ESRGAN (mờ, thu phóng, nhiễu, nén, viền gợn) thay cho một lượt ở v11.
- **Corner head:**
  - dùng focal loss kiểu CornerNet thay cho BCE có trọng số;
  - thêm bước hiệu chỉnh độ tự tin, chọn theo số đỉnh so với mốc (BH-019);
  - tốt hơn nữa, cho model dự đoán **vị trí đỉnh góc** để bước 2 đặt góc đúng chỗ (ý của Neural Dual Contouring).
- **Giữ cái cũ trên ảnh thật:** chưng cất từ mốc trên ảnh thật không nhãn (Learning without Forgetting), song song với
  neo L2-SP.
- **Cổng chấm:** cổng cũ cộng số đo G2 và khựng trên ảnh thật (bước 1).

### Bước 5. Cược nghiên cứu: nhiều kênh khoảng cách (MSDF/multi-implicit)
Chỉ làm nếu sau bước 4 góc vẫn là lỗi chính. Làm thí điểm nhỏ trước, vì tài liệu chưa cho thấy cách này chạy được trên
ảnh nhiễu.

**Không làm:** LoRA (model nhỏ, lỗi không nằm ở cách cập nhật); model ngôn ngữ lớn sinh SVG (quá nặng, không nhắm tới
độ chính xác in ấn).

## Kết quả thử trộn trọng số (bước 3, đo xong 20:40)

**Cách làm:**
- Trộn mọi trọng số θ = (1−α)·θ_mốc + α·θ_v14b-ep8, với α = 0,25 / 0,5 / 0,75 (`v14_multi/run_v14_tron/moc_v14b8_a*.pt`).
- Thêm một bản GeoPrim + v14b-ep8, α = 0,5.
- Đo cổng 12 tập, SVG 50 nhãn × 8 tập, và ca khóa. Tất cả với hậu xử lý mặc định hiện tại (có làm trơn).
- Số liệu: `bao_cao/hoi_quy_2026-12-07_tron_trong_so.json`, `svg_2026-12-07_tron_trong_so.json`, `ca_khoa_2026-12-07_tron_trong_so.json`.

| | mốc v12 | GeoPrim (mặc định) | V14b ep8 | trộn 25% | **trộn 50%** | trộn 75% | GeoPrim+V14 50% |
|---|---|---|---|---|---|---|---|
| Cổng (không tập nào giảm thật) | — | — | trượt (ảnh mờ, góc) | đạt | **đạt** | đạt | trượt (v8 góc −0,014; ảnh mờ) |
| Corner F1 ảnh mờ | 0 | — | −0,010 | −0,0007 | −0,0029 | −0,0054 | −0,0096 |
| Corner F1 negfonts_r2 / cyrpack_r2 | 0 | — | +0,080 / +0,057 | +0,019 / +0,022 | +0,038 / +0,039 | +0,060 / +0,051 | +0,131 / +0,071 |
| SVG: tập kém hơn mốc thật | — | ảnh mờ (IoU −0,013), v8 p99 | knockout p99 | không | **không** | không | không |
| SVG: tập tốt hơn mốc thật | — | cyrpack, negfonts | v8, cyrpack, embassy, negfonts | cyrpack | **v9, cyrpack, embassy, knockout, negfonts** | v8, cyrpack, embassy, negfonts | cyrpack, negfonts |
| Khựng FR / THETYS / script | 11 / 12 / 64 | 16 / 11 / 65 | 18 / 15 / 80 | 11 / 12 / 54 | **16 / 12 / 54** | 14 / 16 / 72 | 16 / 7 / 62 |
| Chữ F | 2 lỗi | 2 lỗi | 3 lỗi | 2 lỗi | **2 lỗi** | 2 lỗi | 2 lỗi |
| Chữ R, nắp thùng, mũi tên | đạt | đạt | đạt | đạt | đạt | đạt | đạt |

**Đọc kết quả:**
- **Trộn với mốc ở mọi tỉ lệ đều qua cổng**, trong khi V14 nguyên bản thì trượt. Tỉ lệ càng cao thì càng lấy được nhiều
  phần lợi của V14 ở bộ chữ mới, và càng tụt nhẹ góc ở bộ cũ.
- Trên chữ script, bản trộn 25% và 50% khựng **ít hơn cả hai đầu** (54, so với 64 của mốc và 80 của V14). Trộn làm
  corner head bớt "nhạy" và thân bớt chia vụn đường biên (số đoạn 1438, so với 1620 của V14).
- **Trộn GeoPrim với V14 thì trượt cổng.** GeoPrim và V14 không cùng một gốc tinh chỉnh (GeoPrim đi theo chuỗi
  negfonts), đúng điều kiện bài WiSE-FT nêu: hai model phải chung một đoạn đường huấn luyện.
- Xem bằng mắt chỗ khựng khác nhau giữa GeoPrim và trộn 50% trên chữ script (`_tam_thu_r2/khung_moi_sdasdascx_m50.png`):
  - bản trộn bỏ 23 chỗ khựng của GeoPrim, sinh 13 chỗ mới;
  - phần lớn chỗ mới chỉ gãy nhẹ 8–10° trên nét xiên;
  - có 2 chỗ bản trộn khớp ảnh gốc hơn: chỗ hai nét chéo nhau, và khấc nhọn nhỏ ở mép dưới.

**Ứng viên đề nghị: trộn 50% (`v14_multi/run_v14_tron/moc_v14b8_a50.pt`)** để thay GeoPrim làm mặc định. So với GeoPrim:
- ảnh mờ hết kém (SVG IoU −0,0003, so với −0,013);
- SVG tốt hơn mốc thật ở 5/8 tập;
- ảnh thật: FR ngang (16), THETYS gần ngang (12 so với 11), chữ script ít khựng hơn (54 so với 65);
- chữ F ngang.

Nếu người dùng thiên về độ mượt trên ảnh in rõ hơn là phần lợi ở chữ mới, chọn **trộn 25%**: khựng 11 / 12 / 54, gần
như mốc, phần lợi ở bộ chữ mới ít hơn.

Đổi mặc định là quyết định của người dùng, sau khi xem ảnh (SKILL mục B.5).

**Thứ tự còn lại** giữ như trên: bước 1 (đo độ cong + ảnh thật), bước 2 (dựng đường kiểu Potrace cho chữ F), rồi V15.
Bản trộn không sửa được chữ F, vì lỗi đó nằm ở khâu dựng đường.
