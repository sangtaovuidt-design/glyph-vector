---
name: glyph-huan-luyen-hoc
description: "Cải thiện và giữ kỷ luật cho quy trình huấn luyện model vector hóa glyph trong D:\\glyph_vector (V10–V13+), đồng thời luôn học từ quy trình, dữ liệu và các lần làm sai. Kiểm rò rỉ font giữa train/val/test theo họ và nhóm thiết kế, chạy bộ kiểm tra hồi quy so với mốc cố định có khoảng tin cậy, chẩn đoán kết quả SVG sai (gãy góc, mất bo, cạnh lượn sóng, mất nét mảnh) trước khi sửa, và ghi sổ bài học, sổ ca làm sai. Dùng skill này mỗi khi: sắp sinh dữ liệu mới hay sửa prepare_*.py; sắp train hay fine-tune (train_*_gpu.py); vừa train xong và cần biết model mới có tốt hơn không, có nên đổi checkpoint mặc định của infer/MCP không; người dùng chê một kết quả vector hóa hay gửi ảnh bị sai; người dùng hỏi phương pháp huấn luyện có ổn không, nhắc tới rò rỉ dữ liệu, quên (forgetting), replay, gate, L2-SP, val/test; hoặc nói 'rút kinh nghiệm', 'bài học', 'học từ lỗi', 'sổ bài học'. Kể cả khi người dùng chỉ nói 'train tiếp bản mới' hay 'sao chữ R bị gãy' mà không nhắc tên skill."
---

# Huấn luyện glyph có học từ lỗi

Người dùng (05/12/2026): *"tạo skill làm cải thiện về cái này và luôn có tinh thần học hỏi từ quy trình và dữ liệu hoặc là bài làm sai"*.

Skill này ra đời sau khi phân tích chuỗi V12 (v12 → cyrpack → embassy → knockout → negfonts) và thấy ba lỗi lớn:
- model quên dần khả năng xử lý ảnh mờ;
- font trùng giữa train và val/test;
- điểm pixel đã bão hòa trong khi chỗ nghẽn thật nằm ở hậu xử lý.

Không lỗi nào là do code chạy sai. Cả ba đến từ quy trình: không ai kiểm đúng chỗ. Vì thế skill có hai nửa:
1. **Công cụ kiểm tra** để những lỗi đó không lặp lại.
2. **Vòng học**: mọi lần phát hiện điều gì mới (lỗi của người, của script, hay của chính Claude) đều được ghi lại, có bằng chứng, rồi biến thành một phép kiểm tra.

## Vòng học (làm ở MỌI việc liên quan huấn luyện hay chất lượng vector)

**Đầu việc:** đọc sổ trước khi làm, để không giẫm lại lỗi cũ.
```
python .claude/skills/glyph-huan-luyen-hoc/scripts/so_bai_hoc.py tom-tat
```
Lệnh in các bài học còn mở hoặc mới có lệnh kiểm, và các ca làm sai chưa xong. Nếu việc sắp làm đụng tới bài học nào, nói rõ với người dùng là đang áp dụng bài học đó.

**Trong lúc làm:** khi một con số hay kết quả làm bạn bất ngờ, dừng lại hỏi "vì sao". Ví dụ: số không khớp lịch sử train, một tập tăng điểm bất thường, một font "chưa train" mà model làm quá tốt. Bất ngờ thường là bài học, hoặc là lỗi đo. Lỗi đo phải được sửa trước khi kết luận.

**Cuối việc:** ghi lại những gì học được.
- Ghi bài học mới bằng `so_bai_hoc.py them`. Mỗi bài cần đủ: chuyện gì xảy ra, bằng chứng (số đo, file, lệnh tái hiện), nguyên nhân, quy tắc rút ra, và cách chặn.
- **Ghi cả lỗi của chính Claude**, ví dụ BH-010: kết luận rò rỉ trước khi đọc kỹ cache dùng nguồn nào. Sổ chỉ có giá trị khi nó trung thực.
- Nếu một bài học cũ được củng cố hoặc bị bác bỏ, dùng `cap-nhat --them-bang-chung`. Không xoá bài cũ; bài sai thì chuyển trạng thái `bo` và ghi lý do.
- Bài học có cách chặn bằng lệnh hay cổng thì đặt `co_kiem`. Khi lệnh đó đã thành bước bắt buộc trong quy trình thì đặt `da_chan`.
- **Bài học chỉ là lời khuyên chưa đủ.** Bài nào để `mo` quá lâu thì ưu tiên biến thành một phép kiểm tra tự động. Ví dụ: thêm luật vào `kiem_ro_ri_font.py`, thêm tập vào bộ kiểm hồi quy, hoặc thêm một ca khóa.
- Báo người dùng một dòng, ví dụ: *"Sổ bài học thêm BH-012 (…), hiện 12 bài, 3 còn mở."*

Sổ nằm trong dự án (`hoc_huan_luyen/so_bai_hoc.jsonl`, `hoc_huan_luyen/ca_lam_sai.jsonl`) để giữ được qua các phiên. Nên commit sổ cùng code.

## Môi trường

- **Script có torch:** dùng `python_gpu` trong `hoc_huan_luyen/cau_hinh.json`, hiện là `C:/Users/Admin/anaconda3/envs/invsr_gpu/python.exe` (torch CUDA, RTX 3050 6 GB, có cairosvg và fontTools).
- **Python mặc định:** chỉ có torch CPU. Chạy được nhưng chậm, và đo corner F1 lệch khoảng 0.001 so với GPU (BH-011).
- **`kiem_ro_ri_font.py` và `so_bai_hoc.py`:** chạy được bằng Python nào cũng được. Thiếu fontTools thì kiểm rò rỉ chỉ so được theo tên file.
- **Cấu hình chung** nằm ở `hoc_huan_luyen/cau_hinh.json`: nguồn font, nhóm thiết kế, mốc so sánh, các tập kiểm hồi quy, ngưỡng. Khi thêm một bộ dữ liệu hay một script sinh dữ liệu, cập nhật file này trước.

## A. Trước khi sinh dữ liệu hoặc train

1. **Đọc sổ** (`tom-tat`).
2. **Kiểm rò rỉ font:**
   ```
   python .claude/skills/glyph-huan-luyen-hoc/scripts/kiem_ro_ri_font.py --json hoc_huan_luyen/bao_cao/ro_ri_font.json
   ```
   - Script nạp mọi manifest và mọi `prepare_*.py` khai báo trong cấu hình. Thư viện vẽ bị thay bằng stub, nên không sinh ảnh nào.
   - Nó so theo ba mức: cùng file, cùng họ font (đọc bảng name trong file font), cùng nhóm thiết kế (lấy từ sổ font chung, rồi tới `nhom_thiet_ke` trong cấu hình).
   - Mức `nang`: cả hai phía đều là nguồn đang dùng hoặc đang thử nghiệm.
   - Mức `nhe`: một phía chỉ là nguồn tổ tiên (cache v7), hoặc chỉ trùng giữa val và test.
   - Có sổ font chung thì kiểm thêm ba loại lỗi (BH-013):
     - `lech_so`: script đặt font vào phần khác với phần của nhóm trong sổ.
     - `chua_xep`: script dùng font chưa có trong sổ.
     - `bi_loc`: font có tên trong mã nguồn nhưng bị `_pick_existing` / `_resolve_fonts` lọc âm thầm.
   - Còn lỗi `nang` hoặc `bi_loc` (mã thoát 1) thì **không sinh dữ liệu và không tin số val/test của bộ đó**. Sửa script cho khớp sổ, rồi chạy lại.
   - Script mới cần thêm vào mục `nguon_font` của cấu hình. Nếu không, nó nằm ngoài tầm kiểm.
   - **Sổ font chung** gồm hai file:
     - `hoc_huan_luyen/so_font.json`: người dùng sửa. Mỗi nhóm thiết kế thuộc đúng một phần, gộp cả bản Việt hóa (.Vn, UTM, VNI) và bản sao khác hãng (Bitstream BT).
     - `hoc_huan_luyen/so_font_tep.json`: tự sinh, chứa từng file kèm sha256.

     Các lệnh của `scripts/so_font.py`:
     - `cap-nhat`: sinh lại `so_font_tep.json` sau khi sửa sổ.
     - `dem`: số nhóm theo loại × phần. Val và test cần ít nhất 3 nhóm mỗi loại.
     - `tra <tên>`: tra một font thuộc nhóm nào, phần nào.
     - `chep`: chép font vào `hoc_huan_luyen/font_kho` (không đưa lên git).
   - **Thêm hay xếp loại một nhóm font thì phải xem mặt chữ trước** (BH-014). Chạy `so_font.py mau --moi` hoặc `--ngo` để vẽ bảng mẫu. Tên font Việt hóa hay tên Bitstream thường không nói đúng thiết kế gốc. Ca còn ngờ thì hỏi người dùng.
3. **Kiểm độ phủ của dữ liệu ôn lại (replay).** Mọi tập trong `bo_kiem_hoi_quy` đều phải còn trong replay của lần train sắp tới, hoặc có lý do rõ ràng để bỏ. Đây là gốc của chuyện quên ảnh mờ (BH-002).
4. **Kiểm cấu hình train** theo `references/quy_tac_huan_luyen.md`:
   - mốc neo L2-SP cố định;
   - corner head có được neo không;
   - weight decay trên tham số đã neo;
   - learning rate;
   - replay có bốc lại mỗi epoch không;
   - có chạy tiếp được khi bị ngắt không.

## B. Sau khi train, hoặc khi phải chọn giữa các checkpoint

1. **Chạy bộ kiểm hồi quy** so với mốc cố định:
   ```
   <python_gpu> .claude/skills/glyph-huan-luyen-hoc/scripts/kiem_hoi_quy.py --checkpoint moi=<đường dẫn best.pt> --json hoc_huan_luyen/bao_cao/hoi_quy_<ngày>.json
   ```
   - Trên GPU mất khoảng 1 phút mỗi checkpoint cho 8 tập.
   - Kết quả được lưu đệm theo sha256 checkpoint, dấu vân tay cache và thiết bị, nên mốc chỉ tính một lần.
   - Chỉ số được tính theo nhãn (gộp các ảnh cùng nhãn), rồi bootstrap cặp đôi để có khoảng tin cậy 95% của độ chênh.
   - Số theo nhãn có thể lệch số trong `history.jsonl` (theo ảnh) khi số ảnh mỗi nhãn không đều, như ở v8. Đó không phải lỗi; nói rõ với người dùng đang dùng cách nào (BH-007).
2. **Đọc kết luận:**
   - `GIAM_THAT`: vượt sàn và khoảng tin cậy nằm hẳn dưới 0. Không đạt cổng.
   - `co_the_giam`: vượt sàn nhưng chưa chắc. Cần thêm dữ liệu đánh giá hoặc xem theo nhóm.
   - "nhóm giảm": nhóm nào tụt quá `san_theo_nhom`. Đây thường là dấu hiệu quên sớm nhất.
3. **Đo trên SVG cuối, không chỉ điểm pixel** (BH-005, BH-009):
   - Chạy `v13_multi/evaluate_v13.py --checkpoint <ckpt>` (luôn truyền checkpoint rõ ràng; mặc định đổi theo từng lần train, từ tối 04/12/2026 là `run_v13_geoprim/best.pt`) trên các tập test liên quan.
   - So số ảnh phải fallback, lỗi tay nắm Bézier, topology và p99 với checkpoint đang dùng, trên **cùng một bộ hậu xử lý**.
4. **Chạy lại các ca khóa** trong `ca_lam_sai.jsonl` (`ca-xem`). Có ca nào tốt lên hay xấu đi thì ghi vào ca đó bằng `ca-cap-nhat --ghi-chu`.
5. **Chỉ đề nghị đổi checkpoint mặc định** (infer, MCP server, skill glyph-vector, README) khi đủ cả ba:
   - không tập nào `GIAM_THAT`;
   - số trên SVG cuối không kém đi;
   - người dùng đã xem các ca khóa bằng mắt và đồng ý.

   Đổi mặc định là quyết định của người dùng, không phải của Claude.
6. **Ghi kết quả vào sổ**, kể cả khi không có gì mới. Khi đó một dòng `cap-nhat --them-bang-chung` vào bài học liên quan là đủ.

## C. Khi người dùng báo một kết quả làm sai

Người dùng làm in ấn và bao bì, nhìn ra lỗi trên SVG nhanh hơn mọi chỉ số. Lời chê của họ là dữ liệu quý nhất.

1. **Ghi ca ngay**, trước khi sửa, bằng chính lời người dùng:
   ```
   python .claude/skills/glyph-huan-luyen-hoc/scripts/so_bai_hoc.py ca-them --anh "<ảnh nguồn>" --loi "<lỗi, theo lời người dùng>" --mong-muon "<đúng ra phải thế nào>" --phien-ban "<model + checkpoint + bộ hậu xử lý>" --ket-qua <svg/png sai>
   ```
2. **Chẩn đoán trước, sửa sau**, theo `references/chan_doan_lam_sai.md`:
   - Tái hiện đúng lệnh và đúng checkpoint.
   - Xác định loại lỗi: gãy góc giả, mất bo, cạnh lượn, mất nét mảnh, sai topology, sai cực tính.
   - Tách lỗi nằm ở đâu: ảnh vào bị thu nhỏ, SDF, corner head, hay hậu xử lý.

   Đừng vội train thêm. Ca CA-001 cho thấy tắt bắt góc thì sửa được chữ R nhưng làm hỏng chữ F.
3. **Ghi chẩn đoán vào ca** (`ca-cap-nhat --chan-doan`). Ghi bài học nếu có điều gì mới (`them --loai lam_sai`), và nối hai bên bằng `--bai-hoc` / `--lien-quan`.
4. **Sửa đúng tầng có lỗi.** Sau khi sửa, chạy lại ca đó và mọi ca khóa khác (một bản sửa có thể làm hỏng ca khác), rồi chạy bộ kiểm hồi quy nếu đụng tới model.
5. **Chỉ đặt `da_sua` khi người dùng xác nhận.** Tự thấy đẹp hơn chưa đủ.

## D. Khi người dùng hỏi "phương pháp có gì không ổn"

Làm theo thứ tự, mỗi kết luận phải kèm số đo:
1. Đọc sổ. Có thể câu trả lời đã có ở đó và chỉ cần cập nhật bằng chứng mới.
2. Chạy `kiem_ro_ri_font.py`.
3. Chạy `kiem_hoi_quy.py` cho checkpoint đang dùng so với mốc.
4. Đọc các `train_*_gpu.py` mới nhất, đối chiếu với `references/quy_tac_huan_luyen.md`.
5. So kết quả SVG trước và sau bước train gần nhất.

Kết luận nào chỉ dựa trên đọc code mà chưa đo thì nói rõ là "chưa đo". Kết luận sai trong lần trước thì sửa công khai và ghi bài học.

## Tài liệu kèm theo

- `references/quy_tac_huan_luyen.md`: các quy tắc về dữ liệu, replay, mốc neo, cổng, chọn epoch, báo cáo, kèm lý do. Đọc trước khi viết hoặc sửa script train hay sinh dữ liệu.
- `references/chan_doan_lam_sai.md`: cách tách lỗi SDF, corner và hậu xử lý; các công cụ có sẵn (`v13_research/diagnose_fr.py`, `oracle_probe.py`, `outputs/Gemini_m8w7_qc/qc_corners.py`). Đọc khi xử lý một ca làm sai.
- `references/ke_hoach_2026-12.md`: kế hoạch sửa chi tiết đã thống nhất cho tuần 07–11/12/2026 (sổ font chung, sinh lại dữ liệu, train lại gộp, nghiệm thu). Đọc khi bắt đầu làm kế hoạch đó, và đánh dấu tiến độ vào đó.
- `scripts/kiem_ro_ri_font.py`, `scripts/so_font.py`, `scripts/kiem_hoi_quy.py`, `scripts/so_bai_hoc.py`: chạy với `--help` để xem đủ tham số.
- `kiem_hoi_quy.py` dừng nếu sha256 của checkpoint mốc khác giá trị ghi trong `cau_hinh.json` (`moc_so_sanh.sha256`). Đây là cách chặn mốc trôi (BH-003).
