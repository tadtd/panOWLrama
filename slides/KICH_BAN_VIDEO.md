# Kịch bản video thuyết trình: panOWLrama (Nhóm 12)

Video dài khoảng **27 phút** (đề yêu cầu 20–30 phút). Slide là `slides/main.pdf`, 36 trang. Mỗi slide có thẻ tên người nói ở góc phải trên.

| Viết tắt | Thành viên | MSSV | Phần phụ trách |
|---|---|---|---|
| **ĐỖ** | Đỗ Tiến Đạt | 23120119 | RANSAC, warp + blend, khung pipeline, V3 (`pinned`, `streams`, `ransac_split`) |
| **ĐÀM** | Đàm Tiến Đạt | 23120118 | Tiền xử lý, keypoint, profiling (Nsight) |
| **PHÚC** | Tống Thanh Phúc | 23120158 | Descriptor, matching, dataset, bộ sưu tập kết quả |

Hai bạn cùng tên Đạt. Lúc giới thiệu, hãy nói rõ họ ("mình là Đỗ Tiến Đạt" hoặc "mình là Đàm Tiến Đạt") để người xem phân biệt được.

---

## 1. Tổng quan thời lượng

| Phần (yêu cầu của đề) | Thời lượng | Slide | Người nói |
|---|---|---|---|
| **1. Bài toán và hướng tiếp cận** (4–6 phút) | 5:30 | 1–11 | ĐỖ → PHÚC → ĐỖ → ĐÀM → PHÚC → ĐỖ |
| **2. Demo chạy code trực tiếp** (6–9 phút) | 8:00 | 12–13 + Colab | ĐỖ → ĐÀM → PHÚC |
| **3. Kết quả hiệu năng và phân tích** (6–9 phút) | 8:30 | 14–27 | ĐÀM → ĐỖ/PHÚC/ĐÀM → ĐÀM → ĐỖ → PHÚC |
| **4. Tối ưu chính và bài học** (4–6 phút) | 5:00 | 28–36 | PHÚC → ĐÀM → ĐỖ → cả nhóm |
| **Tổng** | **≈ 27:00** | | ĐỖ ≈ 10 phút, ĐÀM ≈ 8.5 phút, PHÚC ≈ 8.5 phút |

> Mọi con số trong lời thoại đều lấy từ output của `notebooks/PanOWLrama_Final.ipynb` (Tesla T4, Colab). Khi demo trực tiếp, **hãy đọc số trên màn hình**, đừng đọc thuộc số trong kịch bản. Xung nhịp T4 thay đổi nên số chạy lại sẽ lệch vài phần trăm. Đó là chuyện bình thường, và nên nói điều này ra trong video.

---

## 2. Chuẩn bị trước khi quay

**Môi trường demo (ĐỖ chuẩn bị, cả nhóm dùng chung):**
1. Mở một phiên Colab **GPU T4** mới, upload `src.zip`, rồi chạy các cell 4.1–4.3 của notebook Final (giải nén, mount Drive, build bằng `make cuda`). Kiểm tra `nvidia-smi` in ra `Tesla T4`.
2. **Chạy sẵn trước** các lệnh chậm: cell 7.1 của notebook (tạo `results/final/profile/ncu_v1_warp.txt` bằng Nsight Compute, mất 1–2 phút) và cell 8.1 (`nsys`). Khi quay chỉ mở file kết quả, không chờ chạy.
3. Tạo sẵn một cell "demo" ở cuối notebook để gõ lệnh. Tăng cỡ chữ của trình duyệt lên 125–150% cho dễ đọc khi quay.

**Ghi hình:**
- Mỗi người tự quay phần của mình (OBS hoặc Zoom ghi màn hình, có webcam góc nhỏ nếu được), rồi ghép lại. Nếu quay chung qua Zoom, người đang nói chia sẻ màn hình.
- Chuyển người nói đúng tại các slide chuyển phần (2, 12, 14, 28). Câu chuyển giao được ghi bên dưới bằng chữ *nghiêng*.
- Sau khi đăng YouTube (chế độ **Unlisted**), dán link vào `README.md` dòng 14 và vào ô đầu tiên của notebook Final, thay cho `_link to be added_`.

---

## 3. Kịch bản chi tiết

Quy ước: **[Slide n]** là slide cần chiếu, **🎬** là thao tác trên màn hình, đoạn trong ngoặc kép là lời thoại gợi ý (có thể nói lại theo cách tự nhiên của mình, nhưng giữ nguyên các con số).

### PHẦN 1: BÀI TOÁN VÀ HƯỚNG TIẾP CẬN (≈ 5:30)

#### 1.1 · ĐỖ · Mở đầu (0:00–0:45) · [Slide 1 → 3]
**[Slide 1]**
"Xin chào thầy cô và các bạn. Chúng em là nhóm 12, môn Lập trình song song CSC14120. Đề tài của nhóm là **panOWLrama**: ghép hai ảnh thành một ảnh toàn cảnh, chạy trên GPU. Mình là **Đỗ Tiến Đạt**. Nhóm còn có bạn **Đàm Tiến Đạt** và bạn **Tống Thanh Phúc**. Mỗi bạn phụ trách hai bước của pipeline, xuyên suốt từ V0 đến V3, nên ai viết bước nào thì sẽ trình bày bước đó."

**[Slide 2 → 3]**
"Video gồm bốn phần: bài toán và hướng tiếp cận, demo trực tiếp trên Colab, kết quả hiệu năng và cuối cùng là các tối ưu chính cùng bài học. Mọi con số trong video đều lấy từ output của notebook, chạy trên GPU Tesla T4 trong cùng một phiên Colab."

#### 1.2 · ĐỖ · Bài toán và pipeline (0:45–2:15) · [Slide 4 → 5]
**[Slide 4]**
"Đầu vào là hai ảnh A và B, chụp **tại cùng một chỗ**, người chụp chỉ **xoay** máy và hai ảnh chồng lấp khoảng 30 đến 50 phần trăm. Đầu ra là một ảnh rộng hơn, khớp ở vùng chồng lấp và không lộ đường nối, như ảnh bên phải.
Vì camera chỉ xoay, mỗi điểm của B và điểm tương ứng trong A liên hệ với nhau qua một ma trận 3×3 gọi là **homography H**. H có 8 bậc tự do nên về lý thuyết chỉ cần 4 cặp điểm. Vậy bài toán quy về việc tự động tìm các cặp điểm tương ứng, ước lượng H, rồi biến đổi B sang hệ toạ độ của A."

**[Slide 5]**
"Pipeline có 6 bước. Bước 1 đến 3 chạy riêng trên từng ảnh: tiền xử lý, tìm keypoint và tính descriptor. Bước 4 đến 6 cần cả hai ảnh: so khớp, RANSAC để ước lượng H, rồi warp và trộn ảnh.
Có hai điểm sẽ quan trọng cho phần tối ưu. Thứ nhất, bước 1–3 độc lập theo ảnh, nên ở V3 bọn em chạy A và B trên hai CUDA stream. Thứ hai, bước 1, 2 và 6 chạm vào mọi pixel nên chi phí tăng theo độ phân giải, còn bước 3 đến 5 chỉ xử lý tối đa 2000 keypoint mỗi ảnh."

*Chuyển giao:* "Bộ dữ liệu do bạn Phúc chụp và chuẩn hoá, mời Phúc."

#### 1.3 · PHÚC · Dữ liệu (2:15–2:55) · [Slide 6]
"Mình là **Tống Thanh Phúc**. Nhóm tự chụp bằng iPhone 11 ở ba địa điểm: một phòng làm việc trong nhà, một công viên ven sông và cảnh mái nhà nhìn từ tầng cao. Cặp thứ tư là **cặp khó**, chụp lối vào một toà nhà ban đêm. Ảnh đêm có nhiễu, nhiều mảng tường trơn, có một bóng đèn chỉ xuất hiện trong ảnh B và cân bằng trắng thay đổi giữa hai lần chụp. Cặp này dùng để phân tích ca thất bại.
Khi chụp, bọn mình **xoay tại chỗ, không bước ngang**, vì bước ngang tạo ra thị sai mà homography không sửa được. Mỗi cặp được cắt về tỉ lệ 16:9 rồi resize ra ba cỡ: small 1280×720, **medium 1920×1080 là benchmark chính**, và large 3840×2160 để xem GPU mở rộng thế nào."

*Chuyển giao:* "Trước khi đi vào chi tiết, Đạt sẽ tóm tắt kết quả."

#### 1.4 · ĐỖ · Kết quả nổi bật (2:55–3:25) · [Slide 7]
"Kết quả chính có ba con số. Ở độ phân giải large, V3 nhanh hơn bản tuần tự **142 lần**, từ khoảng 2.8 giây xuống 19.7 mili giây. Ở medium, V3 mất **6.13 ms**, trong khi V0 mất 758.6 ms. Và ở mọi bản GPU, **12 trên 12** lượt chạy khớp với V0 ở mọi bước.
Cách làm theo chu trình APOD: đo để tìm điểm nghẽn, đưa ra **một** ý tưởng, đặt nó sau một công tắc `--opts`, đo lại, và chỉ giữ thay đổi nào nhanh hơn rõ so với nhiễu đo. V2 tối ưu kernel, V3 tối ưu cách điều phối pipeline."

*Chuyển giao:* "Phương pháp của từng bước sẽ do người viết bước đó trình bày. Mời bạn Đàm Tiến Đạt với bước 1 và 2."

#### 1.5 · ĐÀM · Bước 1–2 (3:25–4:05) · [Slide 8]
"Mình là **Đàm Tiến Đạt**. Bước 1 chuyển ảnh sang thang xám rồi làm mờ bằng Gaussian 7 tap, σ = 1.2. Bộ lọc này **tách được** thành một lượt ngang và một lượt dọc, nên mỗi pixel chỉ tốn 14 phép nhân-cộng thay vì 49. Mục đích là khử nhiễu để không sinh ra góc giả.
Bước 2 dùng Harris: tính gradient Sobel, rồi R = det M − k·(trace M)² trên cửa sổ 5×5 với k = 0.04. Sau đó áp ngưỡng, dùng non-maximum suppression bán kính 4 để các điểm không chụm lại, và giữ **2000 điểm** tốt nhất.
Cả hai bước đều là **stencil trên từng pixel**, nên rất dễ song song. Chỗ khó là số điểm sống sót sau NMS không biết trước, nên trên GPU phải nén danh sách bằng atomic rồi sort."

*Chuyển giao:* "Có keypoint rồi, Phúc sẽ mô tả và so khớp chúng."

#### 1.6 · PHÚC · Bước 3–4 (4:05–4:45) · [Slide 9]
"Bước 3 là descriptor kiểu ORB. Mỗi keypoint có một hướng, tính từ trọng tâm cường độ trong bán kính 15 và làm tròn vào 30 bin. Descriptor gồm 256 phép so sánh cặp pixel theo một mẫu cố định, và mẫu này được **xoay sẵn thành 30 bảng**. Nhờ vậy không phải tính sin, cos cho từng keypoint, và mẫu trên CPU với GPU giống hệt nhau đến từng bit. Bọn mình không dùng SIFT vì hai ảnh chụp cùng chỗ, cùng zoom, nên không cần bất biến tỉ lệ.
Bước 4 so khớp brute-force bằng khoảng cách Hamming, tức là XOR rồi đếm bit. Sau đó áp **ratio test** của Lowe, viết bằng số nguyên là `4·d1 < 3·d2` để không phụ thuộc làm tròn số thực, và **cross-check** để chỉ giữ những cặp chọn nhau. Bài toán này giống phép nhân ma trận nên hợp với GPU."

*Chuyển giao:* "Hai bước cuối do Đỗ Tiến Đạt phụ trách."

#### 1.7 · ĐỖ · Bước 5–6 và tính tất định (4:45–5:30) · [Slide 10 → 11]
**[Slide 10]**
"RANSAC thử **1024 giả thuyết**. Mỗi giả thuyết lấy 4 match ngẫu nhiên từ một seed cố định, giải hệ 8×8 bằng `double`, rồi đếm inlier với ngưỡng 3 pixel. Giả thuyết tốt nhất sau đó được refit trên toàn bộ inlier. Nếu có dưới 12 inlier, chương trình **báo thất bại** thay vì xuất ra một ảnh sai.
Bước 6 warp ngược: mỗi pixel đầu ra lấy giá trị từ A, hoặc từ B qua H nghịch đảo với nội suy bilinear, và trộn hai ảnh theo khoảng cách tới biên để che đường nối."

**[Slide 11]**
"Một quyết định thiết kế quan trọng: **mọi phiên bản phải tái tạo được V0**. Khi hoà thì luôn chọn chỉ số nhỏ nhất, số ngẫu nhiên lấy từ PRNG có seed, và các hàm hình học dùng chung giữa CPU và GPU, biên dịch với `-fmad=false`. Nhờ đó bọn em kiểm tra được từng bước của mọi bản GPU so với V0: keypoint, descriptor, match, H và ảnh cuối. Ngoài ra còn có `synth_check`: tạo ảnh B từ A bằng một H đã biết, và sai số góc của V0 chỉ 0.1 đến 0.56 pixel."

---

### PHẦN 2: DEMO TRÊN COLAB (≈ 8:00)

#### 2.1 · ĐỖ · Build và chạy V0 so với V3 (5:30–8:30) · [Slide 12 → 13], sau đó chuyển sang Colab
**[Slide 13]** (khoảng 20 giây)
"Đề yêu cầu một chương trình duy nhất, chọn phiên bản bằng cờ `--version`. Bọn em sẽ build, chạy, rồi kiểm tra kết quả ngay trên Colab."

🎬 **Colab, cell 1: GPU và build**
```bash
!nvidia-smi --query-gpu=name,memory.total --format=csv
!make -j$(nproc) cuda 2>&1 | tail -n 3
```
"Máy là Tesla T4 với 15 GB bộ nhớ. `make cuda` build một file `stitch` chứa cả bốn phiên bản, và build luôn bộ test. Có thể thấy dòng `test_cuda passed`."

🎬 **Cell 2: chạy V0 trên cặp `site1_indoor`, medium**
```bash
A=dataset/processed/medium/site1_indoor_A.png
B=dataset/processed/medium/site1_indoor_B.png
!./stitch $A $B /tmp/v0.png --version 0 --runs 5
```
"V0 chạy 5 lượt đo sau một lượt warm-up. Mỗi dòng CSV là một lượt, gồm thời gian từng bước và end-to-end. Ở đây end-to-end khoảng *[đọc số trên màn hình]* ms, nhiều nhất là keypoints và warp."

🎬 **Cell 3: cùng cặp đó với V3, rồi xem ảnh**
```bash
!./stitch $A $B /tmp/v3.png --version 3 --runs 5
from PIL import Image; Image.open('/tmp/v3.png')
```
"V3 mất khoảng *[đọc số]* ms, tức nhanh hơn hơn 100 lần, và ảnh panorama ở đây là ảnh V3 vừa tạo. Hai cột cuối là `t_h2d` và `t_d2h`, thời gian copy lên và xuống GPU. Đề yêu cầu báo cáo riêng hai số này."

🎬 **Cell 4: công tắc tối ưu `--opts`**
```bash
!./stitch $A $B /tmp/v2.png --version 2 --opts none --runs 3   # kernels V1
!./stitch $A $B /tmp/v2.png --version 2 --runs 3               # V2 best
```
"Mỗi tối ưu nằm sau một công tắc. `--opts none` chạy lại kernel của V1 trên cùng bản build, còn mặc định là `best`. Nhờ vậy mỗi thay đổi được đo riêng, đúng yêu cầu 'mỗi phiên bản một ý tưởng chính'."

> Lưu ý khi đo: thời gian không tính đọc và ghi ảnh. GPU đo bằng CUDA event, V0 đo bằng `std::chrono`. Lượt chạy có `--debug` không bao giờ được dùng làm benchmark.

*Chuyển giao:* "Đạt Đàm sẽ cho xem bên trong pipeline và cách bọn em profiling."

#### 2.2 · ĐÀM · Dump trung gian và profiling (8:30–11:00) · Colab
🎬 **Cell 5: chạy debug và xem keypoint**
```bash
!./stitch $A $B /tmp/dbg.png --version 3 --runs 1 --no-csv --debug --dump-dir /tmp/dbg_v3
!ls /tmp/dbg_v3 && cat /tmp/dbg_v3/summary.txt
Image.open('/tmp/dbg_v3/keypoints_A.png')
```
"`--debug` ghi ra kết quả của từng bước: keypoint, descriptor, match, H và panorama, ở dạng nhị phân để so với V0. `summary.txt` cho biết số keypoint, số match và số inlier. Trên ảnh keypoint có thể thấy các điểm tập trung ở bàn và màn hình, nơi có nhiều texture, còn bức tường trơn bên phải gần như không có điểm nào."

🎬 **Cell 6: xếp hạng kernel của V1 ở large**
```bash
AL=dataset/processed/large/site1_indoor_A.png; BL=dataset/processed/large/site1_indoor_B.png
!./stitch $AL $BL /tmp/k.bmp --version 1 --runs 1 --no-csv --kernel-times /tmp/k1.csv
import pandas as pd; pd.read_csv('/tmp/k1.csv').sort_values('ms', ascending=False).head(5)
```
"`--kernel-times` đồng bộ sau mỗi kernel để xếp hạng chúng. Ở V1, `warp_kernel` chiếm hơn một nửa thời gian kernel, và đứng thứ hai là `refit_kernel`, chạy trên đúng một luồng."

🎬 **Cell 7: kết quả Nsight Compute (đã chạy sẵn)**
```bash
!grep -E 'Duration|Compute \(SM\) Throughput|DRAM Throughput|FP64' results/final/profile/ncu_v1_warp.txt | head
```
"Đây là Nsight Compute trên `warp_kernel`. Compute throughput khoảng 85%, trong khi DRAM chỉ 1.66%, và pipeline bận nhất là **FP64**. Kernel này bị chặn bởi phép tính `double`, vì T4 chạy FP64 chậm hơn FP32 tới 32 lần. Đây chính là bằng chứng dẫn tới tối ưu đầu tiên của V2."

*Chuyển giao:* "Cuối cùng, Phúc sẽ kiểm tra tính đúng đắn."

#### 2.3 · PHÚC · Kiểm tra với V0 và ca thất bại (11:00–13:30) · Colab
🎬 **Cell 8: ảnh match**
```python
Image.open('/tmp/dbg_v3/matches.png')
```
"Đây là các match sau ratio test và cross-check. Màu xanh là inlier của RANSAC, màu đỏ là outlier. Phần lớn outlier nằm ở vùng phía trên ảnh, nơi có những chi tiết giống nhau như thanh rèm. Ratio test không loại hết được chúng, nhưng RANSAC thì loại được."

🎬 **Cell 9: bảng so với V0** (chạy lại cell 6.3, 7.4 và 8.4 của notebook)
"Notebook so sánh dump của mỗi phiên bản với V0 trên 4 cặp ảnh nhân 3 độ phân giải, tức 12 lượt. V1 khớp tuyệt đối: 0 pixel lệch. V2 có `warp_f32` tính bằng float nên lệch vài pixel, nhiều nhất 6 pixel trên mỗi ảnh, với PSNR trên 70 dB, còn ngưỡng đặt ra là 48 dB. V3 giống V2 **từng byte**, vì V3 không đổi phép tính nào, chỉ đổi cách điều phối."

🎬 **Cell 10: hai ảnh không liên quan**
```bash
!./stitch dataset/processed/medium/site1_indoor_A.png dataset/processed/medium/site2_outdoor_B.png /tmp/bad.png --version 3 --runs 1 --no-csv
```
"Nếu ghép ảnh A trong phòng với ảnh B ngoài công viên, chỉ có 16 match ngẫu nhiên và giả thuyết tốt nhất có 4 inlier, ít hơn 12. Chương trình **báo `stitching failed`** chứ không xuất ra ảnh sai, và V0 cũng cho đúng kết quả đó."

*Chuyển giao:* "Đó là phần demo. Tiếp theo là kết quả hiệu năng, bắt đầu từ V0, do bạn Đàm Tiến Đạt trình bày."

---

### PHẦN 3: HIỆU NĂNG VÀ PHÂN TÍCH (≈ 8:30)

#### 3.1 · ĐÀM · V0 và V1 (13:30–16:15) · [Slide 14 → 17]
**[Slide 15]** (khoảng 50 giây)
"V0 chạy đơn luồng với `-O3`, mỗi cặp đo 5 lượt. Ở medium, end-to-end là **758.6 ms**, trong đó keypoints chiếm 35%, warp 31% và match 23%. Đi từ small lên large, số pixel tăng 9 lần, và các bước theo pixel như preprocess, keypoints, warp cũng tăng khoảng 10 lần. Ngược lại, describe, match và RANSAC gần như không đổi vì bị giới hạn ở 2000 keypoint. Vì vậy ảnh càng lớn thì phần việc theo pixel càng nặng, mà đó lại là phần GPU làm tốt nhất."

**[Slide 16]** (khoảng 45 giây)
"V1 đưa cả 6 bước lên GPU theo cách đơn giản nhất: mỗi pixel, mỗi keypoint hoặc mỗi giả thuyết là một luồng, chỉ dùng global memory. Với dữ liệu trung gian, ảnh chỉ đi lên một lần và panorama đi xuống một lần.
Có hai mẹo để vẫn khớp V0 dù dùng atomic. Khoá sort gồm điểm và chỉ số pixel, nên thứ tự cuối cùng luôn giống V0. Giả thuyết tốt nhất được chọn bằng một phép `atomicMax` trên số 64 bit, nên khi hoà thì chỉ số nhỏ thắng. Kết quả là 12 trên 12 lượt khớp V0, không lệch pixel nào."

**[Slide 17]** (khoảng 1 phút)
"V1 nhanh hơn V0 từ **29 đến 37 lần**. Profile ở large cho thấy hai điểm nghẽn. Một là warp: chiếm 41% thời gian và là kernel lâu nhất, 46.8 ms, và Nsight Compute vừa cho thấy nó bị chặn bởi FP64. Hai là RANSAC: chỉ có 1024 luồng, còn bước refit chạy trên **một luồng** và copy về host mỗi vòng. Copy hai chiều cũng chiếm khoảng một phần ba, nhưng đó là vấn đề của pipeline, bọn em để dành cho V3."

*Chuyển giao:* "Từ hai điểm nghẽn này, V2 viết lại các kernel nóng."

#### 3.2 · ĐỖ, PHÚC, ĐÀM · V2 (16:15–18:45) · [Slide 18 → 21]
**[Slide 18]**: mỗi người nói về dòng của mình
- **ĐỖ** (khoảng 30 giây): "V2 viết lại kernel ở những chỗ đã đo được là nóng. `warp_f32` chuyển toán warp sang float và đặt H nghịch đảo vào constant memory. Bọn em dự đoán nhanh hơn ít nhất 4 lần, thực tế được **19 đến 22 lần**. Với RANSAC, `ransac_warp` dùng một warp cho mỗi giả thuyết và cộng bằng shuffle, còn `refit_fast` đưa bước refit về host dùng đúng code của V0. RANSAC nhanh hơn 4 đến 7.6 lần."
- **PHÚC** (khoảng 20 giây): "Ở phần của mình, `describe_warp` dùng một warp cho mỗi keypoint, và `match_tiled` đặt descriptor vào shared memory, tính cả hai chiều trong một lượt. Hai bước này nhanh hơn khoảng 5 lần và 2 lần."
- **ĐÀM** (khoảng 20 giây): "Mình đã thử tile có halo trong shared memory cho các stencil Harris, NMS và blur, nhưng chúng **không nhanh hơn**. Ba dòng cuối của bảng là những ý tưởng bị bỏ. Lý do sẽ có ở slide phân tích."

**[Slide 19]** · PHÚC (khoảng 40 giây)
"Đây là ba đoạn mã chính. Trong `warp_f32`, cùng một kernel template sẽ chọn hàm float hoặc double. Trong `ransac_warp`, mỗi lane thử một match trong số 32, rồi `__shfl_down_sync` cộng số inlier lại trong 5 bước. Trong `describe_warp`, 32 lane làm 32 phép so cùng lúc, và `__ballot_sync` gom 32 kết quả thành một từ 32 bit của descriptor. Như vậy có gấp 32 lần số luồng so với V1, vốn chỉ có tối đa 2000 luồng mỗi ảnh."

**[Slide 20]** · ĐỖ (khoảng 30 giây)
"Tổng cộng V2 nhanh hơn V1 khoảng **2.2 lần** và nhanh hơn V0 từ **66 đến 80 lần**. 12 trên 12 lượt đạt mọi ngưỡng. Riêng `warp_f32` làm lệch vài pixel, nhiều nhất 6 pixel trên mỗi ảnh, với PSNR từ 70.6 dB trở lên. Bọn em chấp nhận đánh đổi này và đo nó bằng PSNR."

**[Slide 21]** · ĐÀM (khoảng 30 giây)
"Vì sao tile không giúp được? Các stencil của V1 vốn đã trúng **L1 cache**, nên tile có halo lại phải nạp nhiều hơn phần tiết kiệm được. Đây là ý tưởng thất bại nhưng bọn em vẫn giữ trong code, sau công tắc, để có thể đo lại. Còn một điểm quan trọng nữa: sau V2, **copy chiếm 49 đến 69%** thời gian, và không có kernel nào sửa được điều đó."

#### 3.3 · ĐÀM → ĐỖ · V3 (18:45–21:15) · [Slide 22 → 25]
**[Slide 22]** · ĐÀM (khoảng 40 giây)
"Nsight Systems trên V2 ở large: trong tổng 35.7 ms thì copy bận 23.4 ms. Tốc độ copy lên chỉ **4.5 GB/s**, vì ảnh nằm trong bộ nhớ pageable nên driver phải chép qua một buffer pinned trung gian. Mọi thứ chạy trên một stream, copy không chồng lên kernel nào. Đó là điểm nghẽn mà V3 nhắm tới."

*Chuyển giao:* "Đạt Đỗ sẽ trình bày cách V3 giải quyết."

**[Slide 23]** · ĐỖ (khoảng 50 giây)
"V3 giữ nguyên kernel của V2 và chỉ đổi cách điều phối. Ba công tắc được giữ lại. `pinned` đăng ký ảnh vào và ra bằng `cudaHostRegister`, để DMA đọc ghi trực tiếp. `streams` đặt ảnh A trên một stream và ảnh B trên stream khác, rồi nối lại bằng một event trước bước match. `ransac_split` cho mỗi luồng giải một giả thuyết, sau đó mỗi warp chấm điểm một giả thuyết, để không còn 31 lane ngồi chờ lane 0.
Có hai chi tiết quan trọng. Thứ nhất, **không có lệnh nào chạy trên default stream**, vì chỉ một lệnh ở đó cũng làm hai stream chạy tuần tự. Thứ hai, `streams` cần `pinned`, vì copy từ bộ nhớ pageable là đồng bộ nên không có gì để chồng lấp."

**[Slide 24]** · ĐỖ (khoảng 40 giây)
"Đây là timeline thật của Nsight Systems. Ở trên là V2: một stream, màu cam là copy, xanh là kernel, chạy nối tiếp nhau và mất 35.7 ms. Ở dưới là V3: hai stream chạy song song, copy lên đạt **12 GB/s**, có 2 ms copy chồng lên kernel, và tổng chỉ còn **18.8 ms**."

**[Slide 25]** · ĐỖ (khoảng 30 giây)
"Kết quả là V3 nhanh hơn V2 khoảng **1.77 lần** ở cả ba cỡ, và nhanh hơn V0 **119 đến 142 lần**. Copy nhanh hơn khoảng 2.1 đến 2.3 lần, thấp hơn một chút so với mức 2.5 lần dự đoán. RANSAC còn 0.6 đến 0.7 ms, đúng khoảng dự đoán. 12 trên 12 lượt giống V2 từng byte. Bốn công tắc bị bỏ, như CUB hay giảm số lần đồng bộ, chỉ hứa tối đa khoảng 5%, nhỏ hơn dao động giữa các lượt đo, nên không xác nhận được."

#### 3.4 · PHÚC · So sánh tổng thể (21:15–22:00) · [Slide 26 → 27]
**[Slide 26]**
"Tổng kết bốn phiên bản trên cùng GPU và trong cùng phiên đo. Ở medium: V0 758.6 ms, V1 23.1, V2 10.8, V3 **6.13 ms**. Speedup so với V0 tăng theo độ phân giải: 119, 124 và **142 lần**, vì ảnh càng lớn thì GPU càng có nhiều việc song song. So với phiên bản liền trước, V1 nhanh hơn khoảng 30 lần, V2 khoảng 2.2 lần và V3 khoảng 1.77 lần."

**[Slide 27]**
"Ở V3, phần lớn nhất vẫn là copy, 6 ms lên và 5.4 ms xuống ở large, tiếp theo là kernel Harris. Lưu ý là thời gian bước 1–3 của V3 bằng thời gian ảnh A cộng ảnh B trên hai stream, nên không cộng lại thành end-to-end được. Lợi ích của V3 nằm ở con số end-to-end và ở timeline."

---

### PHẦN 4: KẾT QUẢ, TỐI ƯU CHÍNH VÀ BÀI HỌC (≈ 5:00)

#### 4.1 · PHÚC · Kết quả ghép ảnh và ca thất bại (22:00–24:15) · [Slide 28 → 32]
**[Slide 29]** (khoảng 30 giây)
"Đây là panorama của V3 ở 4K cho cặp trong nhà và cặp mái nhà. Cặp công viên đã có ở slide đầu. Cả ba cặp chuẩn đều ghép đúng hình học, và đường nối được feathering làm mờ."

**[Slide 30]** (khoảng 20 giây)
"Bên trong pipeline: keypoint của A và B, và các match xanh và đỏ mà mình đã cho xem trong phần demo."

**[Slide 31]** (khoảng 50 giây)
"Ca thất bại thứ nhất là cặp ảnh đêm. Thú vị là **hình học vẫn đúng**: có 295 match và 267 inlier, nên RANSAC vẫn tìm được H nhất quán. Cái hỏng là **blending**: ảnh A ngả xanh, ảnh B ngả cam do cân bằng trắng thay đổi. Feathering chỉ trộn hai ảnh, không bù sáng và màu, nên chỗ chuyển màu nhìn thấy rõ. Muốn sửa thì cần gain compensation hoặc multi-band blending."

**[Slide 32]** (khoảng 20 giây)
"Ca thứ hai là hai ảnh không liên quan, như đã demo: chỉ có 4 inlier, nên chương trình báo thất bại thay vì xuất ảnh sai."

*Chuyển giao:* "Đạt Đàm sẽ tổng kết những gì bọn em học được."

#### 4.2 · ĐÀM · Tối ưu chính và bài học (24:15–25:30) · [Slide 33]
"Ba tối ưu đóng góp nhiều nhất là: `warp_f32`, làm warp nhanh khoảng 20 lần; `pinned` cùng `streams`, giảm span từ 35.7 xuống 18.8 ms; và chuỗi tối ưu RANSAC, từ 9.85 ms ở V1 xuống 0.71 ms ở V3.
Còn bài học thì có năm điều. Một, **đo trước khi tối ưu**. Kế hoạch giữa kỳ ưu tiên các stencil, nhưng profile lại cho thấy nút thắt thật là warp FP64 và copy. Hai, **định luật Amdahl**: sau V2, kernel chỉ còn chiếm phần nhỏ, nên muốn nhanh hơn thì phải sửa copy. Ba, **tái tạo từng bit** là một lựa chọn thiết kế, và chính nó cho phép kiểm tra từng bước. Bốn, xung nhịp T4 dao động, nên bọn em đo **xen kẽ** V1, V2, V3 trong cùng phiên và ghi lại xung nhịp. Năm, **ý tưởng thất bại cũng là kết quả**: tile, fuse, CUB đều đúng, đều đã được đo, và bọn em giải thích được vì sao chúng không nhanh hơn."

#### 4.3 · ĐỖ · Hạn chế, hướng tiếp theo, kết thúc (25:30–26:45) · [Slide 34 → 36]
**[Slide 34]**
"Về hạn chế: bọn em chỉ đo trên một GPU là T4 với PCIe 3.0. Feathering không bù sáng; homography không xử lý được thị sai; và chương trình chỉ ghép hai ảnh. Hướng tiếp theo gồm: cho bước tải panorama xuống chồng lên bước warp, pipeline nhiều cặp ảnh để tối ưu thông lượng, và thêm gain compensation cùng multi-band blending cho các cảnh như cặp ảnh đêm."

**[Slide 35]**
"Tài liệu tham khảo đầy đủ có trong notebook, mục 12. Về công cụ AI: nhóm dùng Codex để gỡ lỗi V0, và Claude Code để lập kế hoạch tối ưu từ profile, viết và review mã CUDA, test, notebook và báo cáo. Mọi đề xuất đều được nhóm review, build, test và so với V0, và mỗi thành viên đều giải thích được phần code mình phụ trách."

**[Slide 36]** · **cả nhóm** (khoảng 15 giây, nếu được thì cả ba cùng xuất hiện trên webcam)
"Cảm ơn thầy cô và các bạn đã theo dõi!"

---

## 4. Chuẩn bị cho vấn đáp

Đề bài nói vấn đáp là cách kiểm tra chính. Mỗi người nên trả lời được các câu hỏi về phần mình:

| Người | Câu hỏi có thể gặp | Ý chính để trả lời |
|---|---|---|
| ĐÀM | Vì sao tile và halo không nhanh hơn? | Stencil 7 tap của V1 đã trúng L1; tile tốn thêm phần halo và `__syncthreads`. Đã đo bằng công tắc `harris_tiled`, `nms_tiled`. |
| ĐÀM | Vì sao keypoint dùng atomic mà vẫn ra đúng thứ tự V0? | Khoá 64 bit = (~score bits, chỉ số pixel), sort xong thì có thứ tự bất kể thứ tự append. |
| PHÚC | Vì sao ratio test viết bằng số nguyên? | `4·d1 < 3·d2` tương đương `d1/d2 < 0.75`, nhưng không phụ thuộc cách làm tròn, nên CPU và GPU cho kết quả giống nhau. |
| PHÚC | `__ballot_sync` hoạt động thế nào trong `describe_warp`? | Mỗi lane đánh giá một phép so, ballot gom 32 bit thành một từ, tổng cộng 8 từ = 256 bit. |
| ĐỖ | Vì sao `warp_f32` được phép lệch V0? | Toạ độ canvas nhỏ hơn 7680 px, float đủ chính xác hơn nhiều so với một mức xám. Đã đo: tối đa 6 pixel lệch, PSNR từ 70.6 dB. Là ngoại lệ duy nhất và đã được thống nhất. |
| ĐỖ | Vì sao `streams` cần `pinned`? | `cudaMemcpyAsync` từ bộ nhớ pageable thực chất là đồng bộ, nên không thể chồng lấp với kernel hay stream khác. |
| ĐỖ | V3 đo thời gian từng bước thế nào khi có hai stream? | Mỗi stage ghi một cặp event trên stream mà nó chạy; bước 1–3 tính bằng A + B. Lợi ích được thể hiện ở end-to-end và timeline nsys. |
| Cả nhóm | Vì sao V3/V2 chỉ khoảng 1.77 lần? | Amdahl: ở large, timeline V3 còn khoảng 11.5 ms kernel và 8.5 ms copy, chỉ chồng lên nhau khoảng 2 ms. Copy không thể nhanh hơn băng thông PCIe 3.0. |
