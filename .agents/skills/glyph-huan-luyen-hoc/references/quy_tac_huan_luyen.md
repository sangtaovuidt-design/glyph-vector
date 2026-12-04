# Quy tắc huấn luyện glyph (kèm lý do)

Mỗi quy tắc ghi số bài học sinh ra nó. Khi một quy tắc tỏ ra sai hoặc thừa, sửa ở đây và ghi bài học mới. Đừng âm thầm bỏ qua.

## Mục lục
1. Dữ liệu và chia train/val/test
2. Dữ liệu ôn lại (replay)
3. Mốc neo và tối ưu hóa
4. Cổng và chọn epoch
5. Đo lường
6. Báo cáo và lưu vết

## 1. Dữ liệu và chia train/val/test

- **Chia theo nhóm thiết kế, không chia theo file** (BH-001).
  - Cùng họ font (đọc từ bảng name) là cùng nhóm. Các bản sao khác hãng (Swiss 721 / UTM Swiss, Swiss 721 / UTM Helve…) cũng là cùng nhóm.
  - Lý do: Montserrat-Medium ở val trong khi Montserrat-Bold ở train thì val không còn đo được khả năng gặp font lạ.
- **Một sổ font chung cho mọi bộ dữ liệu** (BH-001, BH-008). Mỗi nhóm thiết kế thuộc đúng một phần.
  - Danh sách viết cứng trong từng `prepare_*.py` là nguyên nhân gốc của 23 nhóm xung đột.
  - Cho tới khi có sổ chung, mọi script phải được khai báo trong `cau_hinh.json` để `kiem_ro_ri_font.py` thấy.
- **"Chưa train" tính theo toàn bộ tổ tiên của checkpoint** (BH-008, BH-010). Font nằm trong train của bất kỳ bước nào trước đó đều không còn là font lạ.
  - Đánh dấu mức độ: nguồn đang dùng (`chinh`), thử nghiệm (`thu_nghiem`), chỉ qua tổ tiên xa (`to_tien`).
- **Thiếu font phải báo lỗi, không âm thầm bỏ qua** (BH-006). Nếu không, một máy khác hay một lần cập nhật Windows sẽ đổi bộ dữ liệu mà không ai biết.
- **Lưu thông tin từng mẫu:** font, nhóm thiết kế, chiều cao, kiểu làm nhiễu. Có thông tin này thì đo được theo font, và kiểm rò rỉ trực tiếp trên dữ liệu.

## 2. Dữ liệu ôn lại (replay)

- **Mọi tập trong bộ kiểm hồi quy phải có mặt trong replay**, trừ khi có lý do ghi rõ (BH-002).
  - Bỏ v11 khỏi replay sau bước cyrpack làm mất 0.0057 IoU và 0.037 corner F1 trên ảnh mờ.
  - Bỏ v8 sau bước v12 làm mất 0.023 corner F1 trên v8.
- **Bốc lại phần replay mỗi epoch** (seed khác mỗi epoch). Hiện `CompositeMmapDataset` chọn tập con một lần cho cả lượt chạy, nên mỗi lượt chỉ ôn đúng một phần nhỏ dữ liệu cũ.
- **Ưu tiên một lần train gộp** từ một mốc tốt hơn là nối thêm từng bước chuyên biệt (BH-003). Mỗi bước nối thêm là một lần trôi mà cổng tương đối không thấy.

## 3. Mốc neo và tối ưu hóa

- **Mốc neo L2-SP cố định cho cả loạt**, là cùng checkpoint với `moc_so_sanh` (BH-003).
- **Neo cả corner head**, hoặc hạ learning rate của nó (BH-004).
  - Corner head không được neo mà có LR cao nhất (1.6e-4), và corner F1 là chỉ số bị quên nặng nhất.
- **Không dùng weight decay trên tham số đã neo.** Weight decay kéo về 0, L2-SP kéo về mốc, hai lực ngược nhau.
- **Lưu `last.pt` mỗi epoch và có `--resume`.** Laptop RTX 3050 chạy dài có thể nóng hoặc bị ngắt.
- **Trước khi mở khóa train SDF**, chứng minh lỗi nằm ở SDF bằng phép thử oracle (xem `chan_doan_lam_sai.md`). Lý do: train SDF dễ đánh đổi góc bo lấy góc nhọn.

## 4. Cổng và chọn epoch

- **So với mốc cố định trên mọi tập** (`kiem_hoi_quy.py`), không so với checkpoint ngay trước (BH-002, BH-003).
- **Ngưỡng dựa trên độ dao động thật**: khoảng tin cậy bootstrap theo nhãn. Không đặt một con số tùy ý như −0.0018.
  - Kết luận "giảm thật" cần cả hai điều: vượt sàn, và khoảng tin cậy nằm hẳn dưới 0.
- **Kiểm theo nhóm.** Nhóm nhỏ dễ quên (mã vạch, vòng mảnh, khung/chấm mảnh, chữ mờ) báo động sớm hơn trung bình toàn tập.
- **Chênh lệch giữa các epoch nằm trong khoảng dao động** thì chọn epoch gần mốc hơn (sớm hơn), hoặc epoch có số SVG tốt hơn. Đừng chọn theo chữ số thập phân thứ 5 (BH-005).
- **Test không bao giờ dùng để chọn.** Quy trình cũ đã làm đúng điều này (`test_used_for_selection: False`), cần giữ.

## 5. Đo lường

- **Gộp theo nhãn trước khi tính thống kê** (BH-007). Mỗi nhãn có 1–3 ảnh gần giống nhau, không phải mẫu độc lập.
- **So hai checkpoint trên cùng thiết bị và cùng chế độ số học** (BH-011). GPU AMP và CPU fp32 lệch khoảng 0.001 ở corner F1.
- **Điểm pixel không đủ** (BH-005, BH-009). Phải có thêm số trên SVG cuối:
  - số ảnh fallback;
  - lỗi tay nắm Bézier;
  - topology;
  - p99 sai lệch biên;
  - đo cục bộ ở ca khóa: độ gãy tiếp tuyến tại điểm nối, độ thẳng cạnh, góc bo còn hay mất.
- **Ảnh thật của người dùng** (ca trong `ca_lam_sai.jsonl`) là ca khóa. Chạy lại ở mỗi lần đổi model hay hậu xử lý.

## 6. Báo cáo và lưu vết

- **Mỗi `training_summary.json` ghi thêm:**
  - sha256 checkpoint mốc;
  - phiên bản sổ font;
  - dấu vân tay các cache đã dùng;
  - đường dẫn báo cáo `kiem_hoi_quy.py`.
- **Commit script, cấu hình, sổ bài học và báo cáo** sau mỗi bước. Không commit cache và checkpoint (đã có trong `.gitignore`).
- **Kết luận chưa đo thì nói "chưa đo".** Kết luận sai trước đó thì sửa công khai và ghi bài học.
