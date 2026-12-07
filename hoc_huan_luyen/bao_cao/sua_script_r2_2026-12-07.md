# Việc thứ 3: sửa 5 script sinh dữ liệu theo sổ font (07/12/2026, tối)

Làm sớm một ngày so với kế hoạch, sau khi người dùng đã duyệt sổ font (phiên bản `2026-12-07c`).

## Kết quả kiểm rò rỉ

| | Sáng 07/12 (`ro_ri_font_2026-12-07.json`) | Sau khi sửa (`ro_ri_font_2026-12-07c.json`) |
|---|---|---|
| Nhóm xung đột nặng | 19 | **0** |
| Script đặt font khác phần của sổ (`lech_so`) | 67 | **0** |
| Font chưa có trong sổ (`chua_xep`) | 0 | 0 |
| Font bị lọc âm thầm (`bi_loc`) | 8 | **0** |
| Font khai báo mà thiếu file | | 0 |

`kiem_ro_ri_font.py` thoát mã 0.

## Cách làm

**Mô-đun chung** `hoc_huan_luyen/cong_cu/font_tu_so.py`:
- Mỗi script chỉ khai báo **một** danh sách font, có loại mẫu đi kèm (ví dụ `neg_serif`). Hàm `chia_font` tra sổ và quyết font nào vào train, val hay test.
- **Dừng ngay** khi:
  - sổ chưa duyệt;
  - font không có trong sổ, hoặc không có bản sao trong kho;
  - sha256 khác sổ;
  - font thuộc nhóm `khong_dung` hoặc có cờ `khong_dung_cho_du_lieu_moi` (UTM Centur);
  - hai font trong một cặp đậm/thường (cyrpack) nằm ở hai nhóm khác nhau;
  - một loại mẫu có ít hơn 3 nhóm ở val hoặc test (smooth_data: 2).
- Đọc font từ bản sao trong `hoc_huan_luyen/font_kho`.
  - Ngoại lệ: kho chỉ giữ một bản cho các file cùng nội dung, có khi giữ bản tên mã số kiểu `tt0049m_.ttf`. Khi đó mô-đun dùng file gốc đúng tên; sha256 vẫn được kiểm nên nội dung y hệt.
  - Cách sửa tận gốc: `so_font.py chep` giữ một bản cho mỗi tên file. Việc này ở thư mục `.claude`, phải do phiên chính làm.
- Tiến trình con của multiprocessing không phải băm lại sha256.

**Mỗi script** (`v12_multi/prepare_{negative_fonts,knockout_badge,embassy_script,cyrpack}_data.py`, `v13_research/smooth_data.py`):
- Bỏ `_pick_existing` / `_resolve_fonts` lọc âm thầm.
- Thư mục ra mặc định là bản `_r2`. Script từ chối ghi đè thư mục đã có `prep_summary.json`.
- Thêm `--out`, và `--thu N` để chạy thử N đích mỗi phần.
- Ghi `{split}_meta.jsonl`: mỗi đích (theo thứ tự trong `{split}_yw.npy`) một dòng, gồm font, nhóm, loại mẫu, chữ, chiều cao, bố cục, kiểu làm nhiễu và seed.
- `prep_summary.json` thêm mục `so_font`: phiên bản sổ, và danh sách font từng phần kèm nhóm, sha256, đường dẫn gốc.
- `cau_hinh.json`: biến font của embassy đổi thành `EMBASSY_{TRAIN,VAL,TEST}_FONTS`.

## Phát hiện khi sửa

- **8 font negfonts bị lọc âm thầm:** đường dẫn `V8_FONTS / 'fredoka_…'` thiếu thư mục `instanced/`. Vì vậy Fredoka (test v8) và Cormorant (val v8) chưa từng được dùng. Nay đã sửa, và hai font này theo sổ vào test và val.
- **Nhiều font "val/test" cũ thật ra là font đã học,** nay theo sổ về train:
  - knockout: swissc, swisscb, UTM HelveBold, Montserrat-Medium (val cũ); Swis721 BlkCn (test cũ);
  - embassy: Clarendon Roman, GeoSlab703 Medium, UTM EdwardianB, segoescb (val cũ); .VnMonotype corsiva, Century751 Roman, Clarendon Lt (test cũ);
  - cyrpack: các cặp Montserrat, Artifakt, Segoe ở val/test cũ.
- **Ngược lại, một số font từng ở train nay về val/test:** Bodoni và AlexBrush/Allura về val; Georgia, Century Gothic, Calibri, UTM Copperplate về test.
- **Century725 Cn** trong negfonts đổi loại mẫu từ `neg_sans_cond` sang `neg_serif`, vì nó là serif hẹp.
- **Đính chính:** `hlscriptibk2.TTF` (HL Scriptina) có trên máy. Báo cáo chiều ghi sai là không có (BH-017).

## Số nhóm theo phần × loại mẫu (số nhóm / số mục)

| Script | Loại mẫu | train | val | test |
|---|---|---|---|---|
| negfonts | sans hẹp | 9/25 | 8/12 | 6/10 |
| | serif | 5/11 | 5/9 | 6/9 |
| | slab | 6/14 | 3/5 | 4/7 |
| | script | 13/16 | 4/4 | 4/4 |
| knockout | (một loại) | 7/19 | 6/8 | 7/7 |
| embassy | chữ viết tay | 9/13 | 4/4 | 4/4 |
| | serif tương phản | 3/5 | 3/6 | 3/3 |
| | slab hiển thị | 6/10 | 3/3 | 4/6 |
| cyrpack | cặp đậm/thường (có chữ Kirin) | 23 cặp | 4 cặp / 4 nhóm | 6 cặp / 5 nhóm |

## Chạy thử và QC

- **Chạy thử:** `--thu 8–16 --workers 2`, ra `D:/glyph_vector/_tam_thu_r2/` (xoá được). Cả 5 script đều chạy hết và ghi meta đúng số đích.
- **Ảnh QC:** lệnh `python hoc_huan_luyen/cong_cu/qc_cache_r2.py <cache>` vẽ mẫu của cả train, val và test, kèm tên font và nhóm. Lệnh `--qc-only` có sẵn chỉ vẽ train.
