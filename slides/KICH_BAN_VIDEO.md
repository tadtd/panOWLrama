# Kịch bản video thuyết trình: panOWLrama (Nhóm 12)

Video dài khoảng **20 phút** (đề yêu cầu 20–30 phút). Slide là `slides/main.pdf`, 36 trang.

Ba người nói **nối tiếp nhau, mỗi người một đoạn liền mạch**: mỗi người nói xong phần của mình mới chuyển cho người sau, không quay lại. Cả video chỉ có **hai lần đổi người**: ở slide 12 và slide 18.

| Thứ tự | Thành viên | MSSV | Đoạn trình bày | Slide | Thời lượng |
|---|---|---|---|---|---|
| 1 | **Tống Thanh Phúc** | 23120158 | Mở đầu, bài toán, dữ liệu, phương pháp 6 bước | 1–11 | ≈ 4:30 |
| 2 | **Đàm Tiến Đạt** | 23120118 | Demo trên Colab, V0, V1 | 12–17 + Colab | ≈ 7:45 |
| 3 | **Đỗ Tiến Đạt** | 23120119 | V2, V3, so sánh, kết quả, bài học, kết thúc | 18–36 | ≈ 8:30 |

Hai bạn cùng tên Đạt, nên lúc bắt đầu đoạn của mình hãy nói rõ họ ("mình là Đàm Tiến Đạt", "mình là Đỗ Tiến Đạt").

---

## 1. Tổng quan thời lượng

Mỗi phần của đề đều có thời lượng tối thiểu (4 + 6 + 6 + 4 = 20 phút), nên kịch bản bám sát mức tối thiểu đó. **Đừng cắt thêm** phần nào xuống dưới mốc của đề.

| Phần (yêu cầu của đề) | Thời lượng | Slide | Người nói |
|---|---|---|---|
| **1. Bài toán và hướng tiếp cận** (4–6 phút) | 4:30 | 1–11 | PHÚC |
| **2. Demo chạy code trực tiếp** (6–9 phút) | 6:00 | 12–13 + Colab | ĐÀM |
| **3. Kết quả hiệu năng và phân tích** (6–9 phút) | 6:00 | 14–27 | ĐÀM (14–17) → ĐỖ (18–27) |
| **4. Tối ưu chính và bài học** (4–6 phút) | 4:00 | 28–36 | ĐỖ |
| **Tổng** | **≈ 20:45** | | |

> Mọi con số trong lời thoại đều lấy từ output của `notebooks/PanOWLrama_Final.ipynb` (Tesla T4, Colab). Khi demo trực tiếp, **hãy đọc số trên màn hình**, đừng đọc thuộc số trong kịch bản. Xung nhịp T4 thay đổi nên số chạy lại sẽ lệch vài phần trăm; đó là chuyện bình thường.

---

## 2. Chuẩn bị trước khi quay

**Môi trường demo (ĐÀM chuẩn bị):**
1. Mở một phiên Colab **GPU T4** mới, upload `src.zip`, rồi chạy các cell 4.1–4.3 của notebook Final (giải nén, mount Drive, `make cuda`). **Build sẵn trước khi quay** để không phải chờ.
2. **Chạy sẵn** các lệnh chậm: cell 7.1 (Nsight Compute, tạo `results/final/profile/ncu_v1_warp.txt`) và các cell so sánh 6.3, 7.4, 8.4. Khi quay chỉ mở kết quả.
3. Tạo sẵn các cell demo bên dưới ở cuối notebook. Tăng cỡ chữ trình duyệt lên 125–150%.

**Ghi hình:**
- Mỗi người tự quay đoạn của mình (OBS hoặc Zoom), rồi ghép theo thứ tự PHÚC → ĐÀM → ĐỖ.
- Chỉ đổi người ở **slide 12** và **slide 18**. Câu chuyển giao ghi bằng chữ *nghiêng*; người nhận nói tiếp ngay.
- Slide 2 (mục lục) bấm được: bấm vào một mục sẽ nhảy tới phần đó.
- Sau khi đăng YouTube (chế độ **Unlisted**), dán link vào `README.md` dòng 14 và ô đầu tiên của notebook Final.

---

## 3. Kịch bản chi tiết

Quy ước: **[Slide n]** là slide cần chiếu, **🎬** là thao tác trên màn hình, đoạn trong ngoặc kép là lời thoại gợi ý (có thể nói theo cách tự nhiên của mình, nhưng giữ nguyên các con số).

---

### ĐOẠN 1 · PHÚC · Bài toán và hướng tiếp cận (0:00–4:30) · Slide 1–11

**[Slide 1]** (20 giây)
"Xin chào thầy cô và các bạn. Chúng em là nhóm 12, môn Lập trình song song, dưới sự hướng dẫn của thầy Phạm Trọng Nghĩa và thầy Nguyễn Thanh Tình. Đề tài của nhóm là **panOWLrama**: ghép hai ảnh thành ảnh toàn cảnh trên GPU. Mình là **Tống Thanh Phúc**, cùng hai bạn **Đàm Tiến Đạt** và **Đỗ Tiến Đạt**."

**[Slide 2 → 3]** (10 giây)
"Video gồm bốn phần: bài toán, demo, hiệu năng, và bài học. Mọi con số đều lấy từ notebook chạy trên Tesla T4."

**[Slide 4]** (30 giây)
"Đầu vào là hai ảnh chụp **tại cùng một chỗ**, chỉ **xoay** máy, chồng lấp khoảng 30 đến 50 phần trăm. Vì camera chỉ xoay, hai ảnh liên hệ với nhau qua một ma trận 3×3 gọi là **homography H**. Bài toán quy về: tìm các cặp điểm tương ứng, ước lượng H, rồi biến đổi ảnh B sang hệ toạ độ của A."

**[Slide 5]** (30 giây)
"Pipeline có 6 bước. Bước 1 đến 3 chạy riêng trên từng ảnh: tiền xử lý, keypoint, descriptor. Bước 4 đến 6 cần cả hai ảnh: so khớp, RANSAC, warp và trộn. Bước 1, 2 và 6 chạm mọi pixel nên tốn kém theo độ phân giải, còn bước 3 đến 5 chỉ xử lý tối đa 2000 keypoint mỗi ảnh."

**[Slide 6]** (25 giây)
"Nhóm tự chụp ba địa điểm: phòng làm việc, công viên và mái nhà, cộng một **cặp khó** chụp ban đêm để phân tích thất bại. Mỗi cặp có ba cỡ: small 1280×720, **medium 1920×1080 là benchmark chính**, và large 4K."

**[Slide 7]** (25 giây)
"Kết quả chính: ở large, V3 nhanh hơn bản tuần tự **142 lần**; ở medium V3 chỉ mất **6.13 ms**; và **12 trên 12** lượt chạy của mọi bản GPU khớp V0. Nhóm làm theo chu trình APOD: đo, tìm điểm nghẽn, thử một ý tưởng sau một công tắc, rồi đo lại."

**[Slide 8]** (25 giây)
"Bước 1 chuyển sang thang xám và làm mờ Gaussian, tách thành lượt ngang và dọc. Bước 2 dùng Harris, non-maximum suppression, và giữ **2000 điểm** tốt nhất. Cả hai là stencil trên từng pixel nên rất dễ song song."

**[Slide 9]** (25 giây)
"Bước 3 là descriptor kiểu ORB, 256 bit, với mẫu so sánh **xoay sẵn thành 30 bảng** để CPU và GPU cho kết quả giống hệt nhau. Bước 4 so khớp bằng khoảng cách Hamming, kèm ratio test viết bằng số nguyên và cross-check."

**[Slide 10]** (25 giây)
"Bước 5, RANSAC thử **1024 giả thuyết**, mỗi giả thuyết từ 4 match, tính bằng `double`. Dưới 12 inlier thì chương trình **báo thất bại** thay vì xuất ảnh sai. Bước 6 warp ngược với nội suy bilinear và trộn hai ảnh theo khoảng cách tới biên."

**[Slide 11]** (25 giây)
"Quyết định thiết kế quan trọng nhất: **mọi phiên bản phải tái tạo được V0**. Khi hoà luôn chọn chỉ số nhỏ nhất, số ngẫu nhiên có seed, và hàm hình học dùng chung giữa CPU và GPU. Nhờ đó nhóm kiểm tra được từng bước của mọi bản GPU so với V0."

*Chuyển giao (PHÚC → ĐÀM):* "Tiếp theo, bạn Đàm Tiến Đạt sẽ chạy chương trình trực tiếp trên Colab."

---

### ĐOẠN 2 · ĐÀM · Demo, V0 và V1 (4:30–12:15) · Slide 12–17 + Colab

**[Slide 12 → 13]** (15 giây)
"Mình là **Đàm Tiến Đạt**. Chương trình là một file `stitch` duy nhất, chọn phiên bản bằng cờ `--version`. Mình chuyển sang Colab."

🎬 **Cell 1: GPU** (20 giây)
```bash
!nvidia-smi --query-gpu=name,memory.total --format=csv
```
"Máy là Tesla T4. Mình đã build sẵn bằng `make cuda`, gồm cả bốn phiên bản và bộ test."

🎬 **Cell 2: V0 và V3 trên cùng một cặp ảnh, medium** (1:15)
```bash
A=dataset/processed/medium/site1_indoor_A.png
B=dataset/processed/medium/site1_indoor_B.png
!./stitch $A $B /tmp/v0.png --version 0 --runs 5
!./stitch $A $B /tmp/v3.png --version 3 --runs 5
```
"Mỗi dòng CSV là một lượt đo, gồm thời gian từng bước và end-to-end. V0 mất khoảng *[đọc số]* ms, V3 chỉ khoảng *[đọc số]* ms, tức nhanh hơn hơn 100 lần. Hai cột cuối là thời gian copy lên và xuống GPU, đề yêu cầu báo riêng. Thời gian không tính đọc và ghi ảnh."

🎬 **Cell 3: xem panorama** (20 giây)
```python
from PIL import Image; Image.open('/tmp/v3.png')
```
"Đây là ảnh panorama V3 vừa tạo."

🎬 **Cell 4: bên trong pipeline** (1:00)
```bash
!./stitch $A $B /tmp/dbg.png --version 3 --runs 1 --no-csv --debug --dump-dir /tmp/dbg_v3
Image.open('/tmp/dbg_v3/matches.png')
```
"`--debug` ghi ra kết quả từng bước để so với V0; lượt này không dùng làm benchmark. Trên ảnh match, xanh là inlier của RANSAC, đỏ là outlier. Outlier tập trung ở những chi tiết lặp lại như thanh rèm; ratio test không loại hết, nhưng RANSAC loại được."

🎬 **Cell 5: so với V0** (mở kết quả cell 6.3, 7.4, 8.4 đã chạy sẵn) (1:00)
"Notebook so mọi phiên bản với V0 trên 4 cặp ảnh × 3 độ phân giải, tức 12 lượt. V1 khớp tuyệt đối. V2 tính warp bằng float nên lệch tối đa 6 pixel mỗi ảnh. Nhóm đo mức lệch bằng **PSNR**, chỉ số độ giống nhau giữa hai ảnh, càng cao càng giống: ngưỡng 48 dB tương đương cả ảnh lệch 1 mức xám, còn V2 đạt từ **70.6 dB** trở lên. V3 giống V2 từng byte."

🎬 **Cell 6: hai ảnh không liên quan** (40 giây)
```bash
!./stitch dataset/processed/medium/site1_indoor_A.png dataset/processed/medium/site2_outdoor_B.png /tmp/bad.png --version 3 --runs 1 --no-csv
```
"Ghép ảnh trong phòng với ảnh công viên: chỉ có 4 inlier, ít hơn 12, nên chương trình **báo `stitching failed`** chứ không xuất ảnh sai."

🎬 **Cell 7: Nsight Compute trên `warp_kernel` của V1** (mở kết quả đã chạy sẵn) (1:00)
```bash
!grep -E 'Compute \(SM\) Throughput|DRAM Throughput|FP64' results/final/profile/ncu_v1_warp.txt | head
```
"Cuối cùng là profiling. Ở V1, `warp_kernel` là kernel lâu nhất. Nsight Compute cho thấy compute throughput khoảng 85%, DRAM chỉ 1.66%, và bận nhất là **FP64**: kernel bị chặn bởi phép tính `double`, vì T4 chạy FP64 chậm hơn FP32 tới 32 lần. Giờ mình quay lại slide để xem hiệu năng."

**[Slide 14 → 15]** (35 giây)
"V0 chạy đơn luồng với `-O3`. Ở medium mất **758.6 ms**, nhiều nhất là keypoints, warp và match. Ảnh càng lớn thì các bước theo pixel càng nặng, mà đó lại là phần GPU làm tốt nhất."

**[Slide 16]** (30 giây)
"V1 đưa cả 6 bước lên GPU theo cách đơn giản nhất: mỗi pixel, mỗi keypoint hay mỗi giả thuyết là một luồng, chỉ dùng global memory. Nhờ khoá sort và `atomicMax` được thiết kế cẩn thận, V1 vẫn khớp V0 tuyệt đối dù dùng atomic."

**[Slide 17]** (40 giây)
"V1 nhanh hơn V0 từ **29 đến 37 lần**. Profile ở large cho thấy hai điểm nghẽn: warp chiếm 41% thời gian và bị chặn bởi FP64 như vừa thấy; còn RANSAC có bước refit chạy trên **một luồng**. Copy cũng chiếm khoảng một phần ba, để dành cho V3."

*Chuyển giao (ĐÀM → ĐỖ):* "Từ hai điểm nghẽn này, bạn Đỗ Tiến Đạt sẽ trình bày V2 và V3."

---

### ĐOẠN 3 · ĐỖ · V2, V3, kết quả và bài học (12:15–20:45) · Slide 18–36

**[Slide 18]** (40 giây)
"Mình là **Đỗ Tiến Đạt**. V2 viết lại những kernel đã đo được là nóng. `warp_f32` chuyển warp sang float, nhanh hơn **19 đến 22 lần**. RANSAC dùng một warp cho mỗi giả thuyết và đưa refit về host, nhanh hơn 4 đến 7.6 lần. Descriptor và matching cũng nhanh hơn khoảng 5 lần và 2 lần. Còn tile shared memory cho các stencil thì **không nhanh hơn**, nên bị bỏ."

**[Slide 19]** (30 giây)
"Ba đoạn mã chính: `warp_f32` chọn float hay double qua template; `ransac_warp` dùng `__shfl_down_sync` để cộng số inlier; `describe_warp` dùng `__ballot_sync` để gom 32 phép so thành một từ 32 bit."

**[Slide 20]** (20 giây)
"V2 nhanh hơn V1 khoảng **2.2 lần**, nhanh hơn V0 từ **66 đến 80 lần**, và 12 trên 12 lượt đạt mọi ngưỡng."

**[Slide 21]** (25 giây)
"Tile không giúp vì stencil của V1 đã trúng **L1 cache**. Và quan trọng nhất: sau V2, **copy chiếm 49 đến 69%** thời gian. Không kernel nào sửa được điều này."

**[Slide 22]** (25 giây)
"Nsight Systems cho thấy copy lên chỉ đạt **4.5 GB/s** vì ảnh nằm trong bộ nhớ pageable, và mọi thứ chạy tuần tự trên một stream."

**[Slide 23]** (40 giây)
"V3 giữ nguyên kernel, chỉ đổi cách điều phối. `pinned` đăng ký bộ nhớ ảnh để DMA copy trực tiếp. `streams` chạy ảnh A và B trên hai stream song song. `ransac_split` tách bước giải và bước chấm điểm của RANSAC. Lưu ý `streams` cần `pinned`, vì copy từ bộ nhớ pageable là đồng bộ, không chồng lấp được."

**[Slide 24]** (25 giây)
"Timeline thật: V2 ở trên chạy nối tiếp, mất 35.7 ms. V3 ở dưới chạy hai stream, copy đạt **12 GB/s**, tổng chỉ còn **18.8 ms**."

**[Slide 25]** (25 giây)
"V3 nhanh hơn V2 khoảng **1.77 lần**, nhanh hơn V0 **119 đến 142 lần**, và giống V2 từng byte. Các ý tưởng như CUB chỉ hứa tối đa 5%, nhỏ hơn nhiễu đo, nên bị bỏ."

**[Slide 26]** (25 giây)
"Tổng kết ở medium: V0 758.6 ms, V1 23.1, V2 10.8, V3 **6.13 ms**. Speedup tăng theo độ phân giải vì ảnh càng lớn, GPU càng có nhiều việc song song."

**[Slide 27]** (20 giây)
"Ở V3, phần lớn nhất vẫn là copy, khoảng 11 ms ở large, tiếp theo là keypoint với kernel Harris."

**[Slide 28 → 29]** (20 giây)
"Sang kết quả. Đây là panorama 4K của V3: cả ba cặp chuẩn đều ghép đúng hình học, đường nối được làm mờ."

**[Slide 30]** (10 giây)
"Đây là keypoint và match bên trong pipeline, như đã thấy trong demo."

**[Slide 31]** (50 giây)
"Ca thất bại thứ nhất là ảnh đêm. Ảnh có nhiễu, nhiều mảng tường trơn và một bóng đèn chỉ xuất hiện trong ảnh B. Dù vậy **hình học vẫn đúng**: có 295 match và 267 inlier, nên RANSAC vẫn tìm được H nhất quán. Cái hỏng là **màu**: ảnh A ngả xanh, ảnh B ngả cam do cân bằng trắng thay đổi giữa hai lần chụp. Feathering chỉ trộn hai ảnh, không bù sáng và màu, nên đường chuyển lộ rõ. Muốn sửa cần gain compensation hoặc multi-band blending."

**[Slide 32]** (10 giây)
"Ca thứ hai là hai ảnh không liên quan: chương trình báo thất bại, như đã demo."

**[Slide 33]** (1:20)
"Ba tối ưu đóng góp nhiều nhất: `warp_f32`, làm warp nhanh khoảng 20 lần; `pinned` cùng `streams`, giảm thời gian từ 35.7 xuống 18.8 ms; và chuỗi tối ưu RANSAC, từ 9.85 ms ở V1 xuống 0.71 ms ở V3.
Nhóm rút ra năm bài học. Một, **đo trước khi tối ưu**: kế hoạch ban đầu ưu tiên các stencil, nhưng profile cho thấy nút thắt thật là warp FP64 và copy. Hai, **định luật Amdahl**: khi kernel đã nhanh thì phần còn lại là copy, phải sửa ở mức pipeline. Ba, **tái tạo từng bit** là một lựa chọn thiết kế, và chính nó cho phép kiểm tra từng bước so với V0. Bốn, xung nhịp T4 dao động, nên nhóm đo **xen kẽ** các phiên bản trong cùng phiên. Năm, **ý tưởng thất bại cũng là kết quả**: tile, CUB đều đúng, đều đã được đo, và nhóm giải thích được vì sao chúng không nhanh hơn."

**[Slide 34]** (40 giây)
"Về hạn chế: nhóm chỉ đo trên một GPU là T4 với PCIe 3.0; feathering không bù màu; homography không xử lý được thị sai; và chương trình chỉ ghép hai ảnh. Hướng tiếp theo là cho bước copy panorama xuống chồng lên bước warp, xử lý nhiều cặp ảnh nối tiếp để tăng thông lượng, và thêm gain compensation cùng multi-band blending cho các cảnh như ảnh đêm."

**[Slide 35]** (20 giây)
"Tài liệu tham khảo có trong notebook. Nhóm dùng Codex và Claude Code để hỗ trợ; mọi đề xuất đều được nhóm review, test và so với V0."

**[Slide 36]** (10 giây)
"Phần trình bày của nhóm 12 đến đây là hết. Cảm ơn thầy cô và các bạn đã theo dõi!"

---

## 4. Chuẩn bị cho vấn đáp

Khi có câu hỏi, **phần code của ai thì người đó trả lời**, không phụ thuộc ai đã nói đoạn đó trong video. Một số câu có thể gặp:

| Người | Phần code phụ trách | Câu hỏi có thể gặp | Ý chính để trả lời |
|---|---|---|---|
| ĐÀM | Tiền xử lý, keypoint, profiling | Vì sao tile và halo không nhanh hơn? | Stencil 7 tap của V1 đã trúng L1; tile tốn thêm phần halo và `__syncthreads`. Đã đo bằng công tắc `harris_tiled`, `nms_tiled`. |
| ĐÀM | | Vì sao keypoint dùng atomic mà vẫn ra đúng thứ tự V0? | Khoá 64 bit = (~score bits, chỉ số pixel), sort xong thì có thứ tự bất kể thứ tự append. |
| PHÚC | Descriptor, matching, dataset | Vì sao ratio test viết bằng số nguyên? | `4·d1 < 3·d2` tương đương `d1/d2 < 0.75`, nhưng không phụ thuộc cách làm tròn, nên CPU và GPU cho kết quả giống nhau. |
| PHÚC | | `__ballot_sync` hoạt động thế nào trong `describe_warp`? | Mỗi lane đánh giá một phép so, ballot gom 32 bit thành một từ, tổng cộng 8 từ = 256 bit. |
| ĐỖ | RANSAC, warp + blend, pipeline, V3 | Vì sao `warp_f32` được phép lệch V0? | Toạ độ canvas nhỏ hơn 7680 px, float đủ chính xác hơn nhiều so với một mức xám. Đã đo: tối đa 6 pixel lệch, PSNR từ 70.6 dB. Là ngoại lệ duy nhất và đã được thống nhất. |
| ĐỖ | | Vì sao `streams` cần `pinned`? | `cudaMemcpyAsync` từ bộ nhớ pageable thực chất là đồng bộ, nên không thể chồng lấp với kernel hay stream khác. |
| ĐỖ | | V3 đo thời gian từng bước thế nào khi có hai stream? | Mỗi stage ghi một cặp event trên stream mà nó chạy; bước 1–3 tính bằng A + B. Lợi ích được thể hiện ở end-to-end và timeline nsys. |
| Cả nhóm | | PSNR và dB là gì? | PSNR = 10·log₁₀(255² / MSE), đo độ giống nhau giữa hai ảnh, càng cao càng giống; giống hệt thì ∞. Tăng 10 dB = sai số giảm 10 lần. 48 dB ≈ mọi pixel lệch 1 mức xám. |
| Cả nhóm | | Vì sao V3/V2 chỉ khoảng 1.77 lần? | Amdahl: ở large, timeline V3 còn khoảng 11.5 ms kernel và 8.5 ms copy, chỉ chồng lên nhau khoảng 2 ms. Copy không thể nhanh hơn băng thông PCIe 3.0. |
