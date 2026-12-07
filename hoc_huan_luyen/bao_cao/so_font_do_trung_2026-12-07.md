# Sổ font: đo chồng hình các cặp chờ duyệt (07/12/2026, phiên phụ)

Bổ sung cho `so_font_de_xuat_2026-12-07.md`. Bảng mẫu cũ vẽ cả dòng ở cỡ nhỏ, nên một số đề xuất gộp/tách trong đó không đứng vững khi đo kỹ (BH-017).

## Cách đo

Lệnh: `python hoc_huan_luyen/cong_cu/so_sanh_font.py --moc --cap A B ...`. Lệnh in số, vẽ bảng chồng hình và ghi file JSON.

- Mỗi chữ A–Z, a–z, 0–9 được vẽ cùng chiều cao chữ hoa (90 px) và cùng chân chữ. Công cụ dò độ dời tốt nhất trong ±5 px.
- **Tỷ lệ chữ lệch** là phần trăm chữ không trùng được trong dung sai 2 px (khoảng 2% chiều cao chữ hoa). Kết luận dựa vào số này.
- **Cặp mốc** để hiệu chỉnh thang:

  | Loại mốc | Cặp | Tỷ lệ chữ lệch |
  |---|---|---|
  | Cùng thiết kế | Times / Dutch801 | 2% |
  | Cùng thiết kế | Palatino / Book Antiqua | 0% |
  | Khác thiết kế | Arial / Verdana | 11% |
  | Khác thiết kế | Times / Georgia | 18% |

- **Ngưỡng:** từ 3% trở xuống là cùng thiết kế; từ 10% trở lên là khác. Ở giữa thì xem bằng mắt.
- **Giới hạn:** mới có 4 cặp mốc nên ngưỡng còn thô. Không so được hai font khác độ rộng (ví dụ Century725 Cn với Century).
- **File:** `so_font_do_trung_2026-12-07.json` (số), `so_font_chong_hinh_2026-12-07.png` (từng chữ chồng hình: đỏ là font đầu, xanh là font sau, đen là phần trùng), `so_font_so_sanh_2026-12-07.png` (từng font một dòng chữ lớn).

## Kết quả và khác biệt so với đề xuất cũ

| Cặp | Chữ lệch | Kết luận đo | Đề xuất cũ | Ảnh hưởng tới phần |
|---|---|---|---|---|
| Century / UTM Centur | 0% | cùng | gộp | Century ở test, UTM Centur ở val (cache v8, trùng nhẹ val↔test) |
| Century / .VnCentury Schoolbook | 0% | cùng | (chưa có trong sổ) | nên thêm vào nhóm Century |
| Century / CentSchbkCyrill BT | 0% | cùng | gộp | nên thêm vào nhóm Century |
| **Century / Century751** | 10–13% | **khác** (giáp ngưỡng) | gộp, đưa 751 khỏi train | **751 có thể ở lại train** |
| **Arial / Swiss721 (Helvetica)** | 0% | **cùng** | tách | cả hai ở train, gộp không đổi phần nào |
| Swiss721 / UTM Helve | 0% | cùng | gộp | |
| Clarendon Bold / News701 Bold | 18% | khác | còn ngờ | News701 dùng được cho test slab |
| Clarendon Bold / News706 Bold | 23% | khác | còn ngờ | như trên |
| **UTM Avo / .VnAvant** | 0% | **cùng: UTM Avo là Avant Garde** | chưa rõ gốc | đều ở test |
| **Century Gothic / .VnAvant** | 10% | **khác** (R, K, M, Q) | gộp | đều ở test, tách không đổi phần |
| UTM Avo / Century Gothic | 8% | ngờ | | |
| Verdana / Tahoma | 2% | cùng | gộp | đều ở train |
| **UTM Copperplate / Engravers Gothic** | 24% | **khác** (G, Q, M) | gộp | đều ở test; tách thì test slab có thêm 1 nhóm |
| Monotype Corsiva / .VnMonotype corsiva | 0% | cùng | gộp | sổ để train; script đang đặt bản .Vn ở test, phải sửa ở thứ 3 |
| Nunito / Nunito Sans | 18% | khác | gộp | đều ở train, giữ gộp cũng không hại |

Ghi chú thêm:
- **Không có file:** News701 bản Roman không có trên máy. News701 chỉ có Bold và Italic; News706 chỉ có Bold.
- **Đính chính (07/12, tối):** bản trước ghi "HL Scriptina không có file trên máy" là sai. File `hlscriptibk2.TTF` có trên máy, thuộc nhóm scriptina (train). Claude đã tra theo tên file chứ không theo tên họ trong font. Không ảnh hưởng gì, vì cả UTM Scriptina và HL Scriptina đều ở train.
- **File trùng:** các file `tt0319m_.ttf`, `tt0320m_.ttf`, `tt0868m_.ttf`… là bản sao trùng sha256 với file có tên đầy đủ.
- **Lỗi bảng mẫu cũ:** `so_font.py mau` chọn file mẫu theo tên ngắn nhất, nên trúng `tt0319m_.ttf`, tức bản nghiêng. Vì vậy News701 hiện ra chữ nghiêng.

## Số nhóm còn thiếu ở val/test (`so_font.py dem`, sổ hiện tại)

| Loại | Phần | Hiện có | Sau khi duyệt theo đo |
|---|---|---|---|
| serif tương phản | val | 2 (bodoni, utm_centur) | 1 nếu gộp UTM Centur vào nhóm Century ở test |
| slab | val | 2 (schadow, bevan) | 2 |
| slab | test | 2 (news_ionic, copperplate) | 3 nếu tách Engravers Gothic (nếu chị vẫn coi nó là slab) |
| tròn, CJK, Ả Rập | val/test | 0–2 | chưa đụng tới trong kế hoạch tuần này |

6 font OFL đã đề xuất (Abril Fatface, Prata, DM Serif Display, Arvo, Zilla Slab, Bitter) vẫn cần để bù serif tương phản ở val và slab ở val.

Tải về rồi thì phải đo chồng hình từng font mới với các font cùng loại đang ở train, rồi mới xếp phần. Ví dụ Arvo là slab hình học, có thể gần GeoSlab703 (Memphis).

## Quyết định của người dùng (07/12/2026, chiều)

Trước khi hỏi, Claude giải thích mục đích bằng lời thường. Người dùng chọn như sau:

| Câu hỏi | Chọn |
|---|---|
| Century751 | **Khác mặt chữ Century Schoolbook, giữ ở train** |
| Arial = Helvetica | đồng ý: gộp vào nhóm swiss721 (train) |
| UTM Avo = Avant Garde | đồng ý: nhóm mới `avant_garde` gồm .VnAvant và UTM Avo (test); `century_gothic` để riêng (test) |
| Copperplate khác Engravers | đồng ý: tách nhóm mới `engravers_gothic` (test) |
| News701 khác Clarendon | đồng ý: `news_ionic` dùng làm test slab |
| Tải font OFL | **tải đủ 6 font** |
| Train lại gộp từ `run_v12/best.pt` (neo L2-SP cố định, neo cả corner head, ôn đủ 8 tập, không LoRA, không train tiếp từ GeoPrim; GeoPrim vẫn là mặc định tới khi bản mới qua cổng và người dùng xem ca khóa) | **đồng ý** |

Áp vào `hoc_huan_luyen/so_font.json`, nay là phiên bản `2026-12-07c`, trạng thái ĐÃ DUYỆT, 122 nhóm. Mục `lich_su` của sổ ghi lại từng thay đổi. Một chi tiết riêng cho nhóm Century:
- UTM Centur (val trong cache v8) và Century (test) cùng mặt chữ nhưng vẫn để hai nhóm, vì cache v8 không sinh lại. Hai nhóm được nối với nhau bằng `cung_thiet_ke_voi`.
- `utm_centur` có cờ `khong_dung_cho_du_lieu_moi: true`. Script sinh dữ liệu mới phải bỏ nhóm này, để chỗ trùng giữa val và test không lan sang dữ liệu mới.
- Không bản nào của mặt chữ Century Schoolbook nằm ở train.

## Font OFL đã tải và cách xếp phần

Nguồn: `github.com/google/fonts` (thư mục `ofl/`). Có 20 file .ttf và giấy phép OFL.txt của từng họ, tổng 3,8 MB, nằm ở `hoc_huan_luyen/font_ofl/` (đã thêm vào `.gitignore`).
- Kích thước khớp từng byte với số API GitHub báo, và mọi file mở được bằng fontTools.
- Bitter là font biến thiên, mặc định Thin, nên đã tách bản tĩnh w400/w700 vào `font_ofl/bitter/instanced/`.
- Mọi file đã có sha256 trong `so_font_tep.json` (717 file) và bản sao trong `font_kho` (702 file, 697 MB).

Đo chồng hình (`font_ofl_do_trung_2026-12-07.json`) với font cùng loại, rồi xếp:

| Nhóm | Loại | Phần | Tiếng Việt | Lý do |
|---|---|---|---|---|
| prata | serif tương phản | train | có | gần Century751 (train) 5%, mức ngờ, nên đặt cùng phần |
| bitter | slab | train | có | gần Roboto Slab (train) 6%, mức ngờ, nên đặt cùng phần |
| abril_fatface | serif tương phản | val | không | khác Playfair 23%, khác Bodoni 21% |
| dm_serif_display | serif tương phản | val | không | khác Playfair 42%, Century751 66% |
| arvo | slab | val | không | khác GeoSlab703 13–16%, Roboto Slab 16% |
| zilla_slab | slab | test | không | khác Roboto Slab 19%, GeoSlab703 24%, Arvo 19% |

So Arvo/Bitter với UTM Rockwell được 71–100% chữ lệch. Số này chủ yếu do UTM Rockwell là bản đậm 900, không có ý nghĩa về thiết kế.

**Số nhóm sau khi thêm** (`so_font.py dem`):

| Loại | train | val | test |
|---|---|---|---|
| serif tương phản | 3 | 4 | 4 |
| slab | 6 | 3 | 4 |

Val của serif tương phản tính cả utm_centur. Dữ liệu mới không dùng nhóm này, nên với dữ liệu mới val thực tế là 3.

Lưu ý: ba font serif tương phản và slab ở val/test không có tiếng Việt. Chữ Việt kiểu này ở val chỉ còn Bodoni (.VnBodoni).

Kiểm rò rỉ sau khi duyệt (`ro_ri_font_2026-12-07b.json`):
- Số liệu vẫn như sáng: 19 nhóm xung đột nặng, 67 lech_so, 8 bi_loc. Điều này đúng như dự kiến, vì các quyết định duyệt không đổi phần của font nào mà script đang dùng.
- 67 chỗ lệch là việc sửa 5 script ngày thứ 3. Trong đó UTM Centur đang ở train của embassy và negfonts, phải bỏ hẳn.

## Việc phiên chính cần làm (phiên phụ không ghi được `.claude/`)

1. **Chép công cụ vào skill:** chép `hoc_huan_luyen/cong_cu/so_sanh_font.py` vào `.claude/skills/glyph-huan-luyen-hoc/scripts/` và cả bản sao `.agents/`. Sau đó thêm lệnh `so-sanh` vào `so_font.py`, hoặc nhắc đến công cụ trong `SKILL.md` mục A.2.
2. **Sửa `so_font.py mau`:** chọn file đại diện theo thuộc tính đọc trong file (đứng, độ đậm gần 400), giống hàm `chon_dai_dien` của công cụ mới. Ghi tên file đã dùng lên bảng.
3. **Cho `so_font.py dem` hiểu cờ `khong_dung_cho_du_lieu_moi`:** không đếm nhóm có cờ này ở val/test của dữ liệu mới. Nếu bộ kiểm rò rỉ có thêm luật, thì script mới dùng nhóm có cờ này phải bị tính là lỗi.
4. **Cập nhật tiến độ** trong `references/ke_hoach_2026-12.md`, mục Thứ 2: đánh dấu "Người dùng duyệt" và "Đếm font" là xong, ghi các quyết định ở trên, ghi việc người dùng đã đồng ý train gộp từ v12.
