# Các phương pháp khoa học liên quan và cách áp dụng cho dự án (07/12/2026)

Người dùng hỏi: "tìm các phương pháp khoa học trên thế giới để cải thiện train hoặc các vấn đề liên quan".

Mỗi mục dưới đây gồm:
- vấn đề đã gặp trong dự án;
- phương pháp đã công bố, kèm nguồn;
- cách áp dụng, cái giá phải trả, và mức tin cậy.

Nhận định "hợp hay không" là của Claude, dựa trên số đo đã có tối 07/12/2026. Chưa phương pháp nào ở đây được thử
trong dự án, trừ những chỗ ghi "đã làm". Nguồn là bài báo hay trang dự án; một số chi tiết chỉ đọc từ tóm tắt, chưa
đọc toàn văn.

## Ba vấn đề đang có (từ `bao_cao/v14_2026-12-07.md` và `bao_cao/noi_tron_2026-12-07.md`)

1. **Góc:**
   - corner head "nhạy" quá, bắn thừa khoảng 10% điểm góc;
   - góc vuông của chữ F bị tách thành hai chỗ gãy;
   - khấc nhọn nhỏ trong chữ script không được nhận ra.
2. **Đường cong không trơn:**
   - hàm khớp Bézier bỏ qua tiếp tuyến, sinh điểm khựng; đã chặn bằng bước làm trơn;
   - cạnh thẳng bị gãy nhẹ: nối thẳng–thẳng 6,4° ở chữ F.
3. **Học cái mới thì kém cái cũ, và ảnh tổng hợp khác ảnh thật:**
   - V14 tốt hơn ở ảnh mờ và bộ chữ mới, nhưng khựng hơn trên ảnh thật;
   - cổng chấm chỉ nhìn điểm ảnh, không nhìn độ trơn.

---

## A. Góc nhọn và góc bo

### A1. Trường khoảng cách nhiều kênh (multi-channel SDF, MSDF): nguồn của ý tưởng "corner head"
- **Nguồn:**
  - Chlumský, Sloup, Šimeček, *Improved Corners with Multi-Channel Signed Distance Fields*, Computer Graphics Forum 2018 ([bài](https://diglib.eg.org/handle/10.1111/cgf13265), [công cụ msdfgen](https://github.com/Chlumsky/msdfgen)).
  - Reddy và cộng sự, *A Multi-Implicit Neural Representation for Fonts*, NeurIPS 2021 ([arXiv 2106.06866](https://arxiv.org/abs/2106.06866), [trang dự án](https://geometry.cs.ucl.ac.uk/projects/2021/multi_implicit_fonts)).
- **Ý chính:**
  - Một bản đồ khoảng cách duy nhất (như SDF của mình) luôn làm tròn góc khi phóng to.
  - Dùng 3 bản đồ khoảng cách, mỗi bản lo một nhóm cạnh, rồi lấy trung vị. Khi đó góc là chỗ hai cạnh cắt nhau, nên giữ
    nhọn ở mọi độ phóng.
  - Bài NeurIPS 2021 dạy mạng nơ-ron xuất thẳng dạng nhiều kênh cho font. Họ báo góc vẫn giữ được khi lấy mẫu ở độ
    phân giải cao hơn lúc train.
- **Áp dụng cho mình:**
  - Dữ liệu train được vẽ từ file font, nên có sẵn đường bao vector chính xác. Có thể sinh nhãn MSDF đúng bằng `msdfgen`.
  - Model xuất 3 kênh thay vì "SDF + bản đồ xác suất góc". Góc không còn là một quyết định riêng dễ bắn thừa hay bắn sót
    (BH-019), mà tự sinh ra từ hình học.
- **Giá:** lớn. Phải đổi đầu ra model, sinh lại nhãn, viết lại phần đọc góc ở hậu xử lý.
- **Rủi ro:**
  - Với ảnh mờ hay ảnh scan, 3 kênh có thể nhiễu.
  - Phải tô màu cạnh hợp lý, tức là chia cạnh vào kênh.
- **Mức:** hướng nghiên cứu cho V15/V16. Nên thử thí điểm nhỏ trước.

### A2. Dual contouring học được (Neural Dual Contouring)
- **Nguồn:** Chen, Tagliasacchi, Funkhouser, Zhang, *Neural Dual Contouring*, ACM TOG / SIGGRAPH 2022 ([arXiv 2202.01999](https://arxiv.org/abs/2202.01999)).
- **Ý chính:** dual contouring đặt một đỉnh trong mỗi ô lưới, nên giữ được góc tốt hơn marching cubes. Thay công thức
  tay để đặt đỉnh bằng mạng nơ-ron học vị trí đỉnh. Họ báo giữ chi tiết sắc tốt hơn và nhanh hơn các cách học trước đó.
- **Áp dụng:**
  - Hậu xử lý của mình đã có "Poisson dual contouring" để dựng lại góc (`unround_corner_points_poisson_v13`).
  - Có thể cho model dự đoán thẳng vị trí đỉnh góc (độ lệch dưới pixel) thay vì chỉ xác suất góc. Khi đó bước dựng góc
    không phải đoán. Đây cũng là cách chữa "góc F bị tách đôi": một góc phải ra đúng một đỉnh.
- **Giá:** vừa đến lớn (thêm một đầu ra, sinh nhãn vị trí góc từ font).
- **Mức:** đáng cân nhắc cùng lúc với A1.

### A3. Hàm mất mát cho bản đồ điểm (CornerNet) và hiệu chỉnh độ tự tin (temperature scaling)
- **Nguồn:**
  - Law và Deng, *CornerNet*, ECCV 2018 ([arXiv 1808.01244](https://arxiv.org/abs/1808.01244)).
  - Guo và cộng sự, *On Calibration of Modern Neural Networks*, ICML 2017 ([arXiv 1706.04599](https://arxiv.org/abs/1706.04599)).
- **Ý chính:**
  - CornerNet học bản đồ góc bằng một biến thể focal loss. Điểm gần góc thật bị phạt nhẹ theo hình chuông Gauss, và
    những điểm dễ đoán được giảm trọng số. Cách này cân lại tỉ lệ rất lệch giữa điểm góc và điểm không phải góc.
  - Guo 2017: mạng hiện đại thường quá tự tin. Chia logit cho một số T (chọn trên tập val) là cách hiệu chỉnh đơn giản
    mà hiệu quả nhất họ thử.
- **Áp dụng:**
  - Corner head hiện học bằng BCE có trọng số cộng một số hạng đỉnh (`train_v12_gpu.py` dòng 124–126), không phải focal
    loss. Hiện tượng bắn thừa (BH-019) đúng là loại vấn đề focal loss và hiệu chỉnh nhắm tới.
  - Mình đã làm một bản hiệu chỉnh thô: cộng −0,5 vào logit. Temperature scaling là cách chuẩn hơn: chọn cả T lẫn độ
    lệch trên val theo log-likelihood.
- **Giá:**
  - hiệu chỉnh: vài phút, không train;
  - đổi sang focal loss: một lượt train.
- **Lưu ý:** chỉnh số trên bản đồ góc chưa chắc đổi được SVG trên ảnh thật (BH-019: hiệu chỉnh xong mà ca khóa y hệt).
  Luôn đo lại ca khóa.

---

## B. Đường cong trơn và cạnh thẳng

### B1. Thuật toán khớp Bézier gốc của Schneider (1990)
- **Nguồn:** Philip J. Schneider, *An Algorithm for Automatically Fitting Digitized Curves*, Graphics Gems, Academic Press 1990, tr. 612–626 ([mã gốc](https://github.com/erich666/GraphicsGems)).
- **Ý chính:**
  - Khớp từng đoạn cubic với hướng tiếp tuyến cố định ở hai đầu.
  - Khớp không đạt thì cắt đôi tại điểm sai nhất và dùng chung một tiếp tuyến ở chỗ cắt. Vì vậy đường liền tiếp tuyến
    ngay từ cách dựng.
- **Áp dụng:**
  - Hàm `compact_curves_v12.generate()` của mình lệch khỏi Schneider ở đúng chỗ này. Nó thử bình phương tối thiểu tự do
    trước, bỏ qua tiếp tuyến, và đó là gốc của điểm khựng (BH-021).
  - Bước làm trơn hiện tại vá lỗi sau khi dựng. Sửa tận gốc là dùng lại đúng nhánh có ràng buộc tiếp tuyến của Schneider.
- **Giá:** nhỏ về mã, nhưng số đoạn và số điểm neo của mọi kết quả sẽ đổi, nên phải đo lại toàn bộ.
- **Mức:** nên làm. Có thể thay bước làm trơn bằng cách sửa tận gốc.

### B2. Khớp Bézier giữ tiếp tuyến theo diện tích và mô-men (Raph Levien)
- **Nguồn:**
  - Raph Levien, *Fitting cubic Bézier curves*, 2021 ([blog](https://raphlinus.github.io/curves/2021/03/11/bezier-fitting.html)).
  - Raph Levien, *Simplifying Bézier paths*, 2023 ([blog](https://raphlinus.github.io/curves/2023/04/18/bezpath-simplify.html)).
  - Thảo luận với người làm font trên [TypeDrawers](https://typedrawers.com/discussion/comment/51587).
- **Ý chính:**
  - Giữ đúng tiếp tuyến ở hai đầu (G1), chỉ chọn độ dài hai tay nắm.
  - Chọn sao cho diện tích và mô-men dưới đường cong bằng đường gốc.
  - Có công thức tìm cả ba nghiệm (đường cong hình chữ C có ba nghiệm gần giống nhau), tránh kẹt ở nghiệm xấu.
  - Ra ít đoạn hơn mà vẫn sát hình.
  - Tác giả là người viết thư viện đồ họa và từng làm luận án về đường cong cho thiết kế chữ ([luận án](https://levien.com/phd/thesis.pdf)).
- **Áp dụng:** thay hàm tính độ dài tay nắm trong bước khớp và bước làm trơn (`noi_tron_v13._khop_tay_nam`). Lợi:
  - ít điểm neo hơn;
  - giữ G1;
  - đường cong "đầy" giống cách người vẽ font đặt tay nắm.
- **Giá:** vừa.
- **Mức:** nên thử sau B1.

### B3. Potrace: tìm đa giác tối ưu rồi mới làm trơn, có một ngưỡng góc duy nhất
- **Nguồn:** Peter Selinger, *Potrace: a polygon-based tracing algorithm*, 2003 ([trang dự án](https://potrace.sourceforge.net/)).
- **Ý chính:** Potrace làm ba bước:
  1. dò biên;
  2. tìm đa giác ít cạnh nhất ôm sát biên;
  3. đổi đa giác thành đường cong trơn.

  Mỗi đỉnh đa giác là góc hay chỗ cong được quyết bằng một tham số `alphamax`.
- **Áp dụng:**
  - Lỗi "cạnh thẳng chữ F gãy 6,4°" là hai đoạn thẳng gần thẳng hàng không được gộp. Bước "đa giác ít cạnh nhất" của
    Potrace chính là để gộp những cạnh như vậy.
  - Có thể học cách Potrace gộp các đoạn thẳng nối tiếp thành một cạnh trước khi dựng góc. Không cần dùng Potrace (giấy
    phép GPL).
- **Giá:** vừa.
- **Mức:** nên làm cho chữ F.

### B4. Độ trơn bậc hai (G2) và "lược cong" của người vẽ font
- **Nguồn:** Yanone, *Speed Punk*, plugin hiện lược độ cong cho Glyphs/RoboFont, mã nguồn mở từ 2020 ([trang](https://yanone.de/software/speedpunk), [tin Glyphs](https://glyphsapp.com/news/speedpunk-plug-in-now-opensource)).
- **Ý chính:**
  - Liền tiếp tuyến (G1) chưa đủ mượt với mắt người làm chữ. Họ xem độ cong có liền không (G2) bằng "lược cong" vẽ
    trên đường bao.
  - Độ cong nhảy bậc ở điểm neo là chỗ mắt thấy "khựng" dù tiếp tuyến đã liền.
- **Áp dụng:**
  - Ca khóa hiện chỉ đo gãy tiếp tuyến (G1). Nên thêm số đo "nhảy độ cong" ở điểm neo (G2) vào `chay_ca_khoa.py`.
  - Cho số này vào bộ nghiệm thu (BH-020), để cổng chấm thấy được cái người dùng thấy.
- **Giá:** nhỏ.
- **Mức:** nên làm trước khi train lại.

---

## C. Học thêm mà không làm hỏng cái cũ

### C1. Trộn trọng số model cũ và mới (WiSE-FT)
- **Nguồn:** Wortsman và cộng sự, *Robust fine-tuning of zero-shot models*, CVPR 2022 ([arXiv 2109.01903](https://arxiv.org/abs/2109.01903)).
- **Ý chính:**
  - Sau khi tinh chỉnh, lấy trung bình có trọng số giữa model gốc và model mới: θ = (1−α)·θ_cũ + α·θ_mới.
  - Họ báo cách này lấy lại phần lớn độ bền mà tinh chỉnh làm mất, đồng thời giữ phần lợi.
  - Không tốn thêm lần train nào, không chậm khi dùng.
- **Áp dụng:**
  - V14 được train tiếp từ mốc v12, cùng kiến trúc, nên trộn trọng số là hợp lệ.
  - Thử α = 0,25 / 0,5 / 0,75 giữa mốc và V14 (hoặc GeoPrim và V14). Đo cổng, SVG và ca khóa có làm trơn.
  - Kỳ vọng: một model ở giữa, giữ độ mượt của mốc trên ảnh thật mà vẫn có một phần lợi của V14 ở ảnh mờ và chữ mới.
- **Giá:** rất nhỏ (vài phút tạo file, khoảng 15 phút đo).
- **Mức:** **nên thử đầu tiên.** Rẻ nhất trong danh sách và đánh đúng vào thế giằng co hiện tại.

### C2. "Súp model": trung bình nhiều lần tinh chỉnh
- **Nguồn:** Wortsman và cộng sự, *Model soups*, ICML 2022 ([arXiv 2203.05482](https://arxiv.org/abs/2203.05482)).
- **Ý chính:** trung bình trọng số của nhiều model tinh chỉnh từ cùng một gốc. Bản "tham lam" chỉ thêm một model vào
  súp nếu điểm val tăng. Kết quả thường hơn model tốt nhất đơn lẻ, mà vẫn chỉ là một model.
- **Áp dụng:** đã có sẵn nhiều epoch và hai lượt V14 (`run_v14/ep_*.pt`, `run_v14b/ep_*.pt`) cùng gốc mốc v12. Có thể
  thử súp tham lam, chọn trên val sạch và ca khóa.
- **Giá:** nhỏ.
- **Mức:** thử cùng lúc với C1.

### C3. Chưng cất từ model cũ (Learning without Forgetting) và phạt theo độ quan trọng (EWC)
- **Nguồn:**
  - Li và Hoiem, *Learning without Forgetting*, ECCV 2016 ([arXiv 1606.09282](https://arxiv.org/abs/1606.09282)).
  - Kirkpatrick và cộng sự, *Overcoming catastrophic forgetting in neural networks*, PNAS 2017 (EWC).
- **Ý chính:**
  - LwF: khi học cái mới, bắt model mới cho ra kết quả giống model cũ trên ảnh đầu vào, không cần nhãn.
  - EWC: giữ chặt những trọng số quan trọng với việc cũ, thả lỏng những trọng số ít quan trọng. Neo L2-SP hiện tại giữ
    đều mọi trọng số.
- **Áp dụng:**
  - LwF hợp đặc biệt với ảnh thật của người dùng, vốn **không có nhãn**. Có thể bắt model mới giữ bản đồ khoảng cách của
    mốc ở những chỗ trơn trên ảnh thật, trong khi vẫn học bộ chữ mới. Đây là cách đưa "ảnh thật" vào train mà không cần
    vẽ nhãn tay.
  - EWC thay neo L2-SP đều bằng neo có trọng số.
- **Giá:** vừa (một lượt train, thêm vài chục ảnh thật).
- **Mức:** cho V15, sau khi có thêm ảnh thật.

---

## D. Khoảng cách giữa ảnh tổng hợp và ảnh thật

### D1. Mô hình làm xấu ảnh nhiều bậc (Real-ESRGAN)
- **Nguồn:** Wang, Xie, Dong, Shan, *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data*, ICCV Workshops 2021 ([arXiv 2107.10833](https://arxiv.org/abs/2107.10833)).
- **Ý chính:**
  - Ảnh thật bị làm xấu qua nhiều khâu liên tiếp (chụp, nén, phóng, in lại…).
  - Bài này tạo dữ liệu train bằng cách làm xấu hai lượt nối tiếp: mờ, đổi cỡ, nhiễu, nén JPEG, thêm lọc sinc để giả
    viền gợn. Như vậy ảnh tổng hợp sát ảnh thật hơn hẳn một lượt.
- **Áp dụng:**
  - Bộ ảnh mờ v11 (`v11_multi/prepare_v11_blur_data.py`) hiện làm xấu một lượt: hoặc thu nhỏ rồi nén JPEG rồi phóng,
    hoặc bóng giấy cộng nhiễu cộng JPEG.
  - Dùng chuỗi hai bậc và thêm viền gợn sẽ sát với ảnh AI phóng to và ảnh scan mà người dùng hay đưa vào.
- **Giá:** vừa (sinh lại dữ liệu, một lượt train).
- **Mức:** cho V15.

---

## E. Hướng lớn hơn (đọc để biết; chưa hợp lúc này)

### E1. Model ngôn ngữ lớn sinh mã SVG
- **Nguồn:**
  - StarVector, CVPR 2025 ([arXiv 2312.11556](https://arxiv.org/abs/2312.11556)).
  - OmniSVG, 2025 ([arXiv 2504.06263](https://arxiv.org/abs/2504.06263)).
- **Ý chính:** viết ra mã SVG từ ảnh hoặc chữ, dùng model rất lớn.
- **Vì sao chưa hợp:**
  - Mạnh ở hình đơn giản và icon. Không nhắm tới đường bao chính xác cỡ dưới pixel cho in ấn.
  - Model hàng tỉ thông số, không chạy được nhẹ trên RTX 3050.

### E2. Sinh font vector và tối ưu bằng kết xuất khả vi
- **Nguồn:**
  - DualVector, CVPR 2023 ([arXiv 2305.10462](https://arxiv.org/abs/2305.10462)).
  - VecFontSDF, CVPR 2023 ([arXiv 2303.12675](https://arxiv.org/abs/2303.12675)).
  - VecFusion, CVPR 2024 ([arXiv 2312.10540](https://arxiv.org/abs/2312.10540)).
  - LIVE (Layer-wise Image Vectorization), CVPR 2022.
- **Ý chính:**
  - Dạy model ra thẳng đường bao vector, hoặc chỉnh điểm điều khiển cho ảnh kết xuất khớp ảnh gốc.
  - DualVector có bước tinh chỉnh đường bao cho khớp ảnh.
- **Áp dụng xa:** một bước tinh chỉnh sau cùng, chỉnh điểm neo và tay nắm để ảnh kết xuất khớp ảnh gốc, kèm điều kiện
  độ cong trơn. Chậm, phức tạp; để sau.

### E3. LoRA
Đã trả lời người dùng: model chỉ khoảng 432 nghìn thông số, train trọn đã rẻ (khoảng 13 phút một epoch). Các lỗi còn
lại không nằm ở cách cập nhật model, nên chưa nên dùng.

---

## Thứ tự đề nghị

| # | Việc | Nhóm | Giá | Vì sao trước |
|---|---|---|---|---|
| 1 | Trộn trọng số mốc/GeoPrim với V14 (WiSE-FT) và súp model | C1, C2 | vài phút + 15 phút đo | Không phải train; đánh thẳng vào thế giằng co "V14 tốt ở ảnh mờ nhưng khựng ở ảnh thật" |
| 2 | Thêm số đo nhảy độ cong (G2) vào ca khóa; gom 10–20 ảnh thật | B4 | nhỏ | Để cổng chấm thấy được cái người dùng thấy (BH-020) |
| 3 | Sửa khâu khớp đường tận gốc (Schneider / Levien) và gộp cạnh thẳng kiểu Potrace (chữ F) | B1, B2, B3 | vừa | Lợi cho mọi model; lỗi chữ F nằm ở đây |
| 4 | Hiệu chỉnh độ tự tin corner head (temperature scaling); thử focal loss kiểu CornerNet | A3 | nhỏ / một lượt train | Đúng vào lỗi bắn thừa (BH-019) |
| 5 | V15: dữ liệu làm xấu hai bậc + chưng cất trên ảnh thật không nhãn | D1, C3 | vừa | Thu hẹp khoảng cách ảnh tổng hợp và ảnh thật |
| 6 | Thí điểm đầu ra nhiều kênh (MSDF) hoặc dự đoán vị trí đỉnh góc | A1, A2 | lớn | Có thể giải tận gốc chuyện góc, nhưng là cược nghiên cứu |
