# Thống kê thiệt hại qua chuỗi train (bàn giao, 07/12/2026)

Ghi nhớ để bàn giao: model mất gì qua từng bước train, đo thế nào, vì sao mất, và việc tiếp theo.

- Số liệu gốc: `hoc_huan_luyen/bao_cao/hoi_quy_chuoi_2026-12-07.json`. Mọi bảng dưới đây sinh tự động từ file đó, không chép tay.
- Mốc so sánh: `v12_multi/run_v12/best.pt` (sha256 bắt đầu bằng `65317f97`).

## 1. Tóm tắt

1. **Model đang mặc định (GeoPrim) không đạt cổng.** So với mốc v12:
   - Trên ảnh mờ: mask IoU 90.92 → 90.24, nét mảnh 83.56 → 81.64, góc 67.51 → 65.33.
   - Góc trên font sạch v8: 75.03 → 73.43.
   - Cả bốn mức giảm đều là giảm thật.
2. **Ảnh mờ bắt đầu hỏng từ bước embassy.** Cyrpack còn giữ nguyên. Từ embassy trở đi, ảnh mờ giảm thật ở cả ba chỉ số, và không bước nào sau đó kéo lại được về mốc.
   - Mask và nét mảnh tệ nhất ở GeoPrim (−0.68 và −1.92).
   - Góc tệ nhất ở negfonts (−3.69). GeoPrim hồi được một phần (−2.19).
3. **Góc trên v8 giảm thật từ bước knockout** (−2.02 điểm), sau đó không hồi lại được về mốc.
4. **Các tập chuyên biệt tăng mạnh.** Góc của GeoPrim so với v12: negfonts +18.35, cyrpack +8.37, knockout +8.15, embassy +5.42. Phần tăng này **bị thổi phồng** vì các tập đó có font trùng giữa train và val/test. Phải đo lại trên dữ liệu sạch.
5. **Cái giá đổi lấy:** khả năng mới được thêm vào bằng cách hy sinh dần khả năng cũ, vì mỗi bước bỏ bớt tập cũ khỏi phần được đo và ôn lại.

## 2. Chuỗi train và các checkpoint

| Bước | File checkpoint | sha256 (16 ký tự) | Epoch được lưu | Ngày | Tập được đo khi train (lưu trong checkpoint) |
|---|---|---|---:|---|---|
| v10 | `v10_multi/run_v10/best.pt` | `caef3564ef76d17a` | 6 | 01/12 09:24 | v8, v9 |
| v11 mờ | `v11_multi/run_v11_blur/blur_specialist.pt` | `455e444e9c293009` | 6 | 01/12 23:24 | v8, v9, v11 |
| **v12 (mốc)** | `v12_multi/run_v12/best.pt` | `65317f97ea6931ae` | 6 | 02/12 07:55 | v8, v9, v11, v12 |
| cyrpack | `v12_multi/run_v12_cyrpack/best.pt` | `7a5eba7472d09fb6` | 3 | 02/12 10:15 | v9, v11, v12, cyrpack (**bỏ v8**) |
| embassy | `v12_multi/run_v12_embassy/best.pt` | `a978a77f991188bd` | 5 | 02/12 17:14 | v9, v12, embassy (**bỏ v11**) |
| knockout | `v12_multi/run_v12_knockout/best.pt` | `b4cc4819d46caa6f` | 5 | 04/12 20:01 | v9, v12, embassy, knockout |
| negfonts | `v12_multi/run_v12_negfonts/best.pt` | `3fbf205124d630b9` | 4 | 04/12 20:56 | v9, v12, embassy, knockout, negfonts |
| **geoprim** (mặc định) | `v13_multi/run_v13_geoprim/best.pt` | `2cbe0c052cd8a1c9` | 5 | 04/12 23:26 | v9, v12, embassy, knockout, negfonts, geoprim |

- **Mỗi bước train tiếp từ bước liền trước.** Riêng v12 train từ `blur_specialist.pt` của v11.
- **Thứ tự này lấy từ script train**, vì các `training_summary.json` không ghi checkpoint xuất phát (BH-015). Chỉ summary của GeoPrim có ghi `init_checkpoint`.
- **Không dùng `v11_multi/run_v11_blur/best.pt`.** File đó được lưu ở epoch 0, trọng số trùng hệt v10 (xem mục 8).

## 3. Cách đo

- **Lệnh** (chạy bằng env `invsr_gpu`, khoảng 1 phút mỗi checkpoint trên RTX 3050):
  ```
  C:/Users/Admin/anaconda3/envs/invsr_gpu/python.exe .claude/skills/glyph-huan-luyen-hoc/scripts/kiem_hoi_quy.py \
    --checkpoint v10=v10_multi/run_v10/best.pt \
    --checkpoint v11_blur=v11_multi/run_v11_blur/blur_specialist.pt \
    --checkpoint cyrpack=v12_multi/run_v12_cyrpack/best.pt \
    --checkpoint embassy=v12_multi/run_v12_embassy/best.pt \
    --checkpoint knockout=v12_multi/run_v12_knockout/best.pt \
    --checkpoint negfonts=v12_multi/run_v12_negfonts/best.pt \
    --checkpoint geoprim=v13_multi/run_v13_geoprim/best.pt \
    --json hoc_huan_luyen/bao_cao/hoi_quy_chuoi_2026-12-07.json
  ```
- **Dữ liệu:** phần val của 8 cache, đo toàn bộ, không lấy mẫu con. Số nhãn mỗi tập: v8 1068, v9 500, v11_blur 611, v12 547, cyrpack 300, embassy 300, knockout 260, negfonts 300.
- **Tính theo nhãn:** gộp các ảnh cùng nhãn rồi mới lấy trung bình. Vì vậy số có thể lệch `history.jsonl` (vốn tính theo ảnh) ở các tập mà số ảnh mỗi nhãn không đều, như v8 (BH-007).
- **Thiết bị:** GPU với AMP. Đo trên CPU, corner F1 lệch khoảng 0.001 (BH-011), nên không so lẫn số GPU với số CPU.
- **Kết luận "giảm thật"** khi đủ cả hai điều kiện:
  - mức giảm vượt sàn: mask 0.15 điểm, nét mảnh 0.3 điểm, góc 1.0 điểm;
  - khoảng tin cậy 95% (bootstrap cặp đôi 1000 lần) nằm hẳn dưới 0.
- **Đơn vị** trong mọi bảng là điểm phần trăm. Ví dụ −0.68 nghĩa là IoU tụt 0.0068.

## 4. Thiệt hại chính (kèm khoảng tin cậy)

Chỉ liệt kê ảnh mờ (cả ba chỉ số) và góc trên v8, qua các bước sau mốc.

| Bước | Tập | Chỉ số | v12 (mốc) | Model | Chênh | CI95 | Kết luận |
|---|---|---|---:|---:|---:|---|---|
| cyrpack | v11_blur | Mask IoU | 90.92 | 90.93 | +0.01 | [−0.03; +0.04] | ổn định |
| cyrpack | v11_blur | Nét mảnh | 83.56 | 83.59 | +0.04 | [−0.02; +0.09] | ổn định |
| cyrpack | v11_blur | Góc | 67.51 | 66.66 | −0.85 | [−1.28; −0.48] | ổn định |
| cyrpack | v8 | Góc | 75.03 | 74.07 | −0.96 | [−1.31; −0.64] | ổn định |
| embassy | v11_blur | Mask IoU | 90.92 | 90.49 | −0.43 | [−0.53; −0.33] | giảm thật |
| embassy | v11_blur | Nét mảnh | 83.56 | 82.32 | −1.24 | [−1.50; −0.98] | giảm thật |
| embassy | v11_blur | Góc | 67.51 | 65.91 | −1.60 | [−2.17; −1.06] | giảm thật |
| embassy | v8 | Góc | 75.03 | 74.10 | −0.92 | [−1.41; −0.48] | ổn định |
| knockout | v11_blur | Mask IoU | 90.92 | 90.31 | −0.61 | [−0.73; −0.50] | giảm thật |
| knockout | v11_blur | Nét mảnh | 83.56 | 81.69 | −1.87 | [−2.24; −1.53] | giảm thật |
| knockout | v11_blur | Góc | 67.51 | 64.62 | −2.89 | [−3.61; −2.21] | giảm thật |
| knockout | v8 | Góc | 75.03 | 73.00 | −2.02 | [−2.63; −1.40] | giảm thật |
| negfonts | v11_blur | Mask IoU | 90.92 | 90.35 | −0.57 | [−0.68; −0.48] | giảm thật |
| negfonts | v11_blur | Nét mảnh | 83.56 | 81.76 | −1.80 | [−2.13; −1.49] | giảm thật |
| negfonts | v11_blur | Góc | 67.51 | 63.82 | −3.69 | [−4.36; −3.00] | giảm thật |
| negfonts | v8 | Góc | 75.03 | 72.76 | −2.26 | [−2.93; −1.59] | giảm thật |
| geoprim | v11_blur | Mask IoU | 90.92 | 90.24 | −0.68 | [−0.80; −0.56] | giảm thật |
| geoprim | v11_blur | Nét mảnh | 83.56 | 81.64 | −1.92 | [−2.29; −1.57] | giảm thật |
| geoprim | v11_blur | Góc | 67.51 | 65.33 | −2.19 | [−2.86; −1.54] | giảm thật |
| geoprim | v8 | Góc | 75.03 | 73.43 | −1.60 | [−2.31; −0.93] | giảm thật |

Một số dòng cyrpack và embassy có khoảng tin cậy nằm dưới 0 nhưng vẫn ghi "ổn định", vì mức giảm chưa vượt sàn 1.0 điểm của chỉ số góc. Đó là dấu hiệu sớm: những chỗ này sau đó đều thành giảm thật.

## 5. Toàn bộ số liệu

Cách đọc bảng:
- Cột "v12 (mốc)" là giá trị tuyệt đối (%). Các cột còn lại là chênh so với mốc.
- **Đậm ▼** là giảm thật, ▲ là tăng thật, `?` là có thể giảm, không ký hiệu là ổn định.
- Cột v10 và v11 mờ là các bản **trước** mốc. Số âm ở hai cột này nghĩa là "lúc đó chưa học tới", không phải thiệt hại.

### Mask IoU

| Tập | v10 | v11 mờ | v12 (mốc) | cyrpack | embassy | knockout | negfonts | geoprim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v8 (font sạch) | +0.18 ▲ | −0.11 | 98.44 | −0.05 | +0.00 | +0.02 | −0.01 | −0.02 |
| v9 | +0.12 | −0.05 | 98.85 | −0.04 | −0.01 | +0.01 | +0.01 | +0.03 |
| v11_blur (ảnh mờ) | **−2.71** ▼ | **−0.18** ▼ | 90.92 | +0.01 | **−0.43** ▼ | **−0.61** ▼ | **−0.57** ▼ | **−0.68** ▼ |
| v12 | +0.01 | **−0.20** ▼ | 96.63 | +0.08 | +0.12 | +0.16 ▲ | +0.18 ▲ | +0.20 ▲ |
| cyrpack | −0.04 | **−0.54** ▼ | 91.50 | +0.58 ▲ | +0.67 ▲ | +0.78 ▲ | +0.79 ▲ | +0.78 ▲ |
| embassy | +0.03 | **−0.23** ▼ | 95.55 | +0.18 ▲ | +0.27 ▲ | +0.30 ▲ | +0.31 ▲ | +0.32 ▲ |
| knockout | +0.06 | −0.09 | 99.00 | +0.01 | +0.03 | +0.07 | +0.09 | +0.11 |
| negfonts | +0.09 | −0.07 | 98.85 | +0.07 | +0.10 | +0.14 | +0.23 ▲ | +0.25 ▲ |

### Nét mảnh (thin-gap IoU)

| Tập | v10 | v11 mờ | v12 (mốc) | cyrpack | embassy | knockout | negfonts | geoprim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v8 (font sạch) | +0.80 ▲ | **−0.38** ▼ | 93.43 | −0.26 | −0.04 | +0.03 | −0.16 | −0.28 |
| v9 | +0.59 ▲ | −0.18 | 94.54 | **−0.37** ▼ | −0.15 | +0.00 | −0.06 | −0.08 |
| v11_blur (ảnh mờ) | **−4.79** ▼ | −0.27 | 83.56 | +0.04 | **−1.24** ▼ | **−1.87** ▼ | **−1.80** ▼ | **−1.92** ▼ |
| v12 | −0.06 | **−0.55** ▼ | 91.91 | +0.17 | +0.29 | +0.39 ▲ | +0.39 ▲ | +0.38 ▲ |
| cyrpack | +0.01 | **−0.51** ▼ | 91.46 | +0.59 ▲ | +0.70 ▲ | +0.80 ▲ | +0.80 ▲ | +0.79 ▲ |
| embassy | +0.03 | **−0.49** ▼ | 91.25 | +0.30 | +0.48 ▲ | +0.51 ▲ | +0.46 ▲ | +0.43 ▲ |
| knockout | +0.59 ▲ | **−0.72** ▼ | 91.82 | +0.05 | +0.28 | +0.63 ▲ | +0.89 ▲ | +1.15 ▲ |
| negfonts | +1.10 ▲ | **−0.96** ▼ | 87.29 | +0.82 ▲ | +1.22 ▲ | +1.64 ▲ | +2.63 ▲ | +2.91 ▲ |

### Góc (corner F1)

| Tập | v10 | v11 mờ | v12 (mốc) | cyrpack | embassy | knockout | negfonts | geoprim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v8 (font sạch) | +0.43 | −0.89 | 75.03 | −0.96 | −0.92 | **−2.02** ▼ | **−2.26** ▼ | **−1.60** ▼ |
| v9 | **−1.62** ▼ | −0.94 | 75.29 | −0.81 | +0.11 | −0.43 | −0.77 | +0.03 |
| v11_blur (ảnh mờ) | **−16.85** ▼ | −0.52 | 67.51 | −0.85 | **−1.60** ▼ | **−2.89** ▼ | **−3.69** ▼ | **−2.19** ▼ |
| v12 | **−1.71** ▼ | −0.92 | 74.69 | +0.21 | +0.65 | +0.47 | +0.10 | +0.78 |
| cyrpack | **−3.10** ▼ | −0.53 | 79.63 | +8.15 ▲ | +8.56 ▲ | +9.09 ▲ | +7.93 ▲ | +8.37 ▲ |
| embassy | **−2.52** ▼ | −0.98 | 70.81 | +1.08 ▲ | +4.28 ▲ | +3.76 ▲ | +4.31 ▲ | +5.42 ▲ |
| knockout | +1.27 ▲ | +0.04 | 83.48 | +3.16 ▲ | +3.48 ▲ | +5.82 ▲ | +6.55 ▲ | +8.15 ▲ |
| negfonts | +0.50 | −0.08 | 59.38 | +3.58 ▲ | +5.06 ▲ | +7.29 ▲ | +16.41 ▲ | +18.35 ▲ |

## 6. Thiệt hại theo nhóm ảnh trong tập ảnh mờ (mask IoU, điểm)

Chỉ liệt kê các nhóm tụt quá sàn nhóm (0.4 điểm). Dấu "—" nghĩa là ở bước đó nhóm chưa tụt quá sàn. Theo tên nhóm, chỗ mất nhiều nhất là chữ Latin trên bao bì, chữ Việt, mã vạch, vòng và khung mảnh. Chưa đo theo loại hình nào khác.

| Nhóm ảnh trong tập ảnh mờ | Số nhãn | embassy | knockout | negfonts | geoprim |
|---|---:|---:|---:|---:|---:|
| v11_blur_packaging_latin | 92 | −0.58 | −0.79 | −0.64 | −0.99 |
| v11_tech_thin_ring_fork_icon | 30 | −1.21 | −1.20 | −0.95 | −0.96 |
| v11_blur_latin_vi | 150 | −0.47 | −0.71 | −0.71 | −0.93 |
| v11_tech_barcode_bars | 30 | −0.55 | −0.94 | −1.03 | −0.88 |
| v11_blur_arabic | 50 | −0.41 | −0.63 | −0.63 | −0.67 |
| v11_tech_thin_frames_dots | 30 | −0.51 | −0.74 | −0.74 | −0.67 |
| v11_blur_sharp | 99 | — | −0.46 | −0.44 | −0.45 |
| v11_tech_raindrop_umbrella | 30 | — | −0.46 | — | — |

## 7. Nguyên nhân

| Nguyên nhân | Bằng chứng | Bài học |
|---|---|---|
| Tập ảnh mờ (v11) bị bỏ khỏi phần được đo và phần ôn lại, bắt đầu từ bước embassy | Checkpoint embassy không còn `val_v11_metrics`. Ảnh mờ giảm thật đúng từ bước này, còn cyrpack (bước cuối còn ôn v11) thì vẫn ổn | BH-002 |
| v8 bị bỏ khỏi phần được đo từ bước cyrpack; corner head không được neo L2-SP mà lại có learning rate cao nhất | Góc trên v8 giảm dần (−0.96, −0.92, rồi −2.02 giảm thật ở knockout) trong khi mask và nét mảnh của v8 vẫn ổn | BH-004 |
| Mốc neo trôi theo từng bước (mỗi bước neo vào bước liền trước, không neo cố định vào v12) | Thiệt hại cộng dồn qua các bước, không bước nào kéo được về mốc | BH-003 |
| Font trùng giữa train và val/test ở các bộ chuyên biệt | 19 nhóm font xung đột nặng, 67 chỗ lệch sổ font (`ro_ri_font_2026-12-07.json`) | BH-001, BH-013 |
| Chọn model chỉ bằng điểm pixel, điểm pixel đã gần bão hòa | Bước negfonts chỉ đưa vector IoU của test từ 0.9858 lên 0.9865; hậu xử lý V13 cắt lỗi tay nắm khoảng 20 lần | BH-005, BH-009 |

## 8. Bẫy đo đã gặp

**best.pt của lượt v11 chính là v10.**
- `v11_multi/run_v11_blur/best.pt` được lưu ở epoch 0, trọng số trùng v10. Lần đo đầu cho ra số giống hệt v10 ở cả 24 ô.
- **Nguyên nhân:** lượt v11 chọn bản tốt nhất chỉ dựa trên v8/v9, không chấm trên tập ảnh mờ là mục tiêu của chính lượt đó.
- **Bản chuyên ảnh mờ thật** là `blur_specialist.pt` (epoch 6).
- **Đã chặn:** `kiem_hoi_quy.py` giờ cảnh báo khi hai checkpoint có trọng số y hệt nhau, hoặc khi checkpoint được lưu ở epoch 0 (BH-015).

## 9. Lưu ý khi đọc số

- **Phần tăng ở các tập chuyên biệt không đáng tin** cho tới khi sinh lại dữ liệu sạch theo sổ font chung (`hoc_huan_luyen/so_font.json`, đang chờ duyệt).
- **Đây là số pixel** (SDF và corner map), chưa phải số trên SVG cuối: fallback, lỗi tay nắm, topology. Lỗi người dùng thấy trên SVG còn phụ thuộc hậu xử lý (CA-001).
- **Bản thân mốc v12 cũng đã đánh đổi.** v10 bám nét mảnh tốt hơn v12 trên font sạch (v8 +0.80, v9 +0.59), nhưng rất kém trên ảnh mờ và kém v12 ở góc trên vài tập.

## 10. Việc tiếp theo và đích cần đạt

Theo `.claude/skills/glyph-huan-luyen-hoc/references/ke_hoach_2026-12.md`:

1. **Duyệt sổ font**, rồi sửa các `prepare_*.py` và sinh lại 4 bộ dữ liệu sạch (`_r2`).
2. **Train lại một lượt gộp từ `run_v12/best.pt`:**
   - ôn lại đủ 8 tập, bốc lại mẫu mỗi epoch;
   - L2-SP neo cố định vào v12, neo cả corner head;
   - chọn best trên mọi tập kèm cổng không-giảm.
   Không train tiếp từ GeoPrim, và không dùng LoRA (model chỉ có 0.43 triệu tham số).
3. **Đích:** không tập nào giảm thật so với v12. Cụ thể:
   - ảnh mờ: mask ≥ 90.92, nét mảnh ≥ 83.56, góc ≥ 67.51;
   - v8: góc ≥ 75.03.
   Sau đó nghiệm thu thêm bằng số trên SVG cuối và các ca khóa.
4. **Chỉ đổi checkpoint mặc định** (infer_v13, MCP, README) khi người dùng đồng ý.

## 11. File liên quan

- `hoc_huan_luyen/bao_cao/hoi_quy_chuoi_2026-12-07.json`: số liệu gốc của file này.
- `hoc_huan_luyen/bao_cao/hoi_quy_2026-12-07_geoprim.json`, `hoi_quy_2026-12-05.json`: các lần đo trước.
- `hoc_huan_luyen/bao_cao/ro_ri_font_2026-12-07.json`, `so_font_de_xuat_2026-12-07.md`: rò rỉ font và sổ font đề xuất.
- `hoc_huan_luyen/so_bai_hoc.jsonl`: các bài học được nhắc tới (BH-001 tới BH-015).
- `hoc_huan_luyen/cau_hinh.json`: mốc so sánh (kèm sha256), các tập kiểm, ngưỡng sàn.
