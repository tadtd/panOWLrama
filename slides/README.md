# Slides: panOWLrama (Nhóm 12)

Slide thuyết trình cuối kỳ, theo style của `template/` (Beamer 16:9, theme Madrid, màu Navy–Cyan). Hai file `preamble/packages.tex` và `preamble/settings.tex` được chép nguyên từ template. `preamble/extra.tex` thêm phần hiển thị code (`listings`), thẻ tên người nói (`\Speaker`) và slide chuyển phần (`\PartFrame`).

- `main.pdf`: slide đã biên dịch (36 trang).
- `KICH_BAN_VIDEO.md`: kịch bản quay video cho 3 người, ghi rõ thời lượng, slide, lời thoại và lệnh demo.
- `images/`: hình lấy từ output của `notebooks/PanOWLrama_Final.ipynb`.

Mọi con số trong slide lấy từ output của notebook Final (Tesla T4). Nếu chạy lại notebook mà ra số khác, hãy cập nhật slide theo số mới.

## Biên dịch

```powershell
cd slides
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex   # lần 2 để cập nhật số trang
```

## Cấu trúc

| File | Nội dung | Người nói chính |
|---|---|---|
| `content/01-mo-dau.tex` | Mục lục, bài toán, pipeline, dữ liệu, kết quả nổi bật | Đỗ Tiến Đạt, Tống Thanh Phúc |
| `content/02-phuong-phap.tex` | Bước 1–6, tính tất định | Theo người phụ trách từng bước |
| `content/02b-demo.tex` | Demo trên Colab | Cả nhóm |
| `content/03-v0.tex`, `04-v1.tex` | V0, V1 | Đàm Tiến Đạt |
| `content/05-v2.tex` | V2 | Cả nhóm |
| `content/06-v3.tex` | V3 | Đàm Tiến Đạt (điểm nghẽn), Đỗ Tiến Đạt |
| `content/07-so-sanh.tex` | So sánh tổng thể | Tống Thanh Phúc |
| `content/08-ket-qua.tex` | Bộ sưu tập kết quả, ca thất bại | Tống Thanh Phúc |
| `content/09-ket-luan.tex` | Bài học, hạn chế, tài liệu tham khảo, khai báo AI | Đàm Tiến Đạt, Đỗ Tiến Đạt |
