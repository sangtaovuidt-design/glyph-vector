# Sổ font chung: bản đề xuất ngày 07/12/2026, cần người dùng duyệt

Bản đề xuất này để người dùng xem và quyết. Trước khi các mục ở phần 3 được quyết, chưa sửa script sinh dữ liệu và chưa sinh lại dữ liệu.

## 1. Kiểm hồi quy GeoPrim (model mặc định hiện tại)

`hoi_quy_2026-12-07_geoprim.json` so `run_v13_geoprim/best.pt` với mốc `run_v12/best.pt`. Số tính theo nhãn, chạy trên GPU.

| Tập | mask IoU | thin-gap | corner F1 |
|---|---|---|---|
| v11_blur (ảnh mờ) | −0.0068 **giảm thật** | −0.0192 **giảm thật** | −0.0219 **giảm thật** |
| v8 | ổn định | ổn định | −0.0160 **giảm thật** |
| v9 | ổn định | ổn định | ổn định |
| v12, cyrpack, embassy, knockout, negfonts | tăng | tăng | tăng (negfonts 0.594 → 0.777) |

- GeoPrim **không đạt cổng**: ảnh mờ còn tệ hơn negfonts ở mask và thin-gap; corner hồi lại được một phần.
- Các nhóm giảm nhiều nhất trên ảnh mờ: bao bì Latin, vòng mảnh, chữ Việt, mã vạch.
- Một số mức tăng có thể nhờ font trùng giữa train và val/test (xem phần 2).

## 2. Sổ font chung

| File | Ai sửa | Nội dung |
|---|---|---|
| `hoc_huan_luyen/so_font.json` | người dùng | 116 nhóm thiết kế: 56 train, 29 val, 30 test, 1 không dùng |
| `hoc_huan_luyen/so_font_tep.json` | tự sinh | 677 file font kèm sha256, họ font, hệ chữ (Latin/Việt/Kirin/Hán/Ả Rập) |
| `hoc_huan_luyen/font_kho/` | tự sinh | bản sao 662 file (692 MB). Không đưa lên git |

Quy tắc khi gán phần cho từng nhóm:
- Nhóm nằm trong manifest v8 (các cache v8/v9/v11/v12, không sinh lại) giữ nguyên phần cũ. Ví dụ: Bodoni và UTM Centur ở val; Georgia và Century ở test; Times ở train.
- Nhóm trong manifest v7 giữ phần của v7. Vì vậy Alex Brush và Allura chuyển về val; Parisienne và Tangerine về train.
- Các nhóm khác chọn phía đang được dùng nhiều nhất, rồi thay font ở phía còn lại.
- Font mới chỉ lấy từ font đã cài trên máy, đánh dấu `"moi": true`.

Kiểm rò rỉ theo sổ (`ro_ri_font_2026-12-07.json`):
- **19 nhóm xung đột nặng.** So với cách kiểm cũ, có thêm:
  - Monotype Corsiva (train) trùng .VnMonotype corsiva (test). Hai font giống hệt nhau, chỉ khác tên.
  - Clarendon Lt BT (test) cùng siêu họ Clarendon (train).
  - Swis721 BlkCn BT (test) cùng siêu họ Swiss 721 (train).
- **67 chỗ script đặt font khác phần của sổ.** Đây là việc của thứ 3:

  | Script | Số chỗ | Gồm |
  |---|---|---|
  | negfonts | 29 | train 10, val 11, test 8 |
  | cyrpack | 18 | |
  | embassy | 13 | |
  | knockout | 5 | |
  | v13_research | 2 | |

- **8 font negfonts bị `_pick_existing` lọc âm thầm** vì sai đường dẫn. Trong đó Fredoka là test của v8 và Cormorant là val của v8: nếu có file thì đã rò rỉ.

## 3. Cần người dùng quyết

Xem hai bảng mẫu:
- `so_font_mau_chu_2026-12-07.png`: các cặp nghi trùng và các font mới.
- `so_font_mau_nhom_ngo_2026-12-07.png`: mỗi nhóm còn ngờ một dòng.

1. **Siêu họ Century.** UTM Centur (val v8), Century (test v8), Century751 BT (train), Century725 Cn BT (test) và CentSchbkCyrill BT trông rất gần nhau trên bảng mẫu.
   - Claude đề nghị gộp tất cả, và chuyển Century751 khỏi train.
   - Khi đó train của loại serif tương phản chỉ còn Playfair, nên cần tải thêm font (mục 6).
   - Cache v8 vốn đã có UTM Centur ở val và Century ở test. Đây là trùng nhẹ (giữa val và test), không sửa được nếu không sinh lại cache v8.
2. **Arial với Helvetica (Swiss 721).** Claude để hai nhóm riêng vì nét R, G, a, t khác nhau. Gộp hay tách?
3. **Siêu họ Swiss 721.** Claude gộp mọi độ rộng: Cn, BlkCn, WGL4, UTM Swiss, UTM Helve, HelvetIns, Helvetica Neue. Cả nhóm đặt ở train vì đây là font chính của nhãn bao bì.
   - Hệ quả: val của knockout mất cả 4 font cũ; đề xuất thay bằng Oswald, Humanist 777 Cn và News Gothic Cn.
4. **Các cặp Claude đề nghị gộp.**
   - Chắc chắn: Monotype Corsiva với .VnMonotype corsiva.
   - Nghiêng về gộp:
     - Century Gothic với .VnAvant;
     - UTM Copperplate với Engravers Gothic;
     - Palatino với Book Antiqua;
     - Times với Dutch 801 (chưa vẽ được bảng mẫu);
     - Verdana với Tahoma và MS Reference Sans Serif;
     - Nunito với Nunito Sans;
     - UTM Scriptina với HL Scriptina.
5. **Còn ngờ:**
   - News 701 (Ionic, đề xuất cho test slab) có quá gần Clarendon không?
   - UTM Avo dựng theo font gốc nào?
   - Noto Serif SC (train) và Noto Serif TC (test) trong cache v8 là cùng thiết kế. Hiện chỉ ghi chú.
6. **Tải font OFL miễn phí từ Google Fonts** để bù các loại còn thiếu. Cần người dùng đồng ý trước khi tải.
   - Serif tương phản: Abril Fatface, Prata, DM Serif Display.
   - Slab: Arvo, Zilla Slab, Bitter.

## 4. Sau khi người dùng duyệt

- Sửa `so_font.json`, đổi `trang_thai` thành "ĐÃ DUYỆT".
- Chạy:
  ```
  python .claude/skills/glyph-huan-luyen-hoc/scripts/so_font.py cap-nhat
  python .claude/skills/glyph-huan-luyen-hoc/scripts/so_font.py chep
  ```
- Thứ 3: sửa 4 `prepare_*.py` và `v13_research/smooth_data.py` để lấy font từ sổ. Chạy `kiem_ro_ri_font.py` cho tới khi báo 0 lỗi, rồi mới sinh lại dữ liệu.
