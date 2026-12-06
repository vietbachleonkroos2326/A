# Phân loại qua webcam với ViT

Giao diện dùng HTML, CSS và JavaScript. Trình duyệt đọc webcam, gửi từng khung JPEG cho Python chạy trên cùng máy, rồi hiện nhãn và điểm của từng lớp. Ảnh chỉ được xử lý trong bộ nhớ của ứng dụng cục bộ.

## Chạy trên Windows

Giải nén, mở PowerShell tại thư mục chứa `app.py` và chạy:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --checkpoints "D:\Train\ptt"
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000), bấm **Bật camera** và cấp quyền camera. Dừng server bằng Ctrl+C.

Mặc định ứng dụng đọc `kfold_fold_01_best.pt` đến `kfold_fold_05_best.pt`. Các checkpoint cần đến từ cùng một lần train với head GEGLU của notebook. Thứ tự lớp được đọc từ checkpoint. Vì checkpoint chỉ lưu tham số fine-tune, lần đầu chạy ứng dụng cần tải ViT-B/16 ImageNet gốc nếu máy chưa có bản cache. Nếu đã tải file weights gốc, truyền đường dẫn bằng `--base-weights "D:\Train\vit_b_16-c867db91.pth"`.

| Tùy chọn | Hành vi |
| --- | --- |
| Mặc định | Trung bình xác suất classifier của 5 fold trên một crop mặt |
| `--tta` | Thêm lật ngang và xoay ±6° cho mỗi crop. Tốn thêm thời gian tính toán |
| `--single-fold` | Chỉ chạy fold 01, phù hợp để thử tốc độ trước |
| `--port 8001` | Chạy ở cổng khác nếu 8000 đang bận |

Ứng dụng tự dùng CUDA nếu bản PyTorch đang cài nhận được GPU NVIDIA. Tốc độ phụ thuộc máy, đặc biệt khi chạy cả 5 fold trên CPU. Camera vẫn hiển thị liên tục trong khi dự đoán cập nhật theo từng khung xử lý xong.

Bản webcam dùng điểm của classifier. Phần prototype trong notebook còn cần embedding tham chiếu tạo từ ảnh huấn luyện của từng fold. Năm file `.pt` hiện tại chỉ chứa tham số ViT đã fine-tune. Mức “Chưa đủ tự tin” dùng ngưỡng giao diện 55%; đây là heuristic cho mô hình phân loại các lớp đã biết.

## Đưa mã nguồn lên GitHub

Tải các tệp trong thư mục này lên một repository. Giữ checkpoint trong `D:\Train\ptt`; `.gitignore` đã loại `.pt` và `.pth` nếu đặt chúng trong thư mục dự án. GitHub dùng để lưu mã nguồn. Khi chạy, frontend và API được phục vụ cùng địa chỉ bởi `app.py` trên máy có webcam và checkpoint. GitHub Pages chỉ phục vụ tệp tĩnh nên không chạy được backend Python của dự án này.

## Nếu không bật được camera

- Nếu trang báo mất kết nối, giữ PowerShell đang chạy `app.py` và mở đúng URL server in ra. Thử mở thêm `http://127.0.0.1:8000/api/health`. Kết quả bình thường là JSON chứa `"ready": true`.
- Nếu trình duyệt chặn quyền, bấm biểu tượng bên trái thanh địa chỉ rồi đặt Camera thành Allow. Trong Windows Settings → Privacy & security → Camera, bật quyền camera cho ứng dụng desktop.
- Nếu báo không đọc được webcam, đóng Camera, Zoom hoặc Teams rồi thử lại.
- Nếu trang báo lỗi xử lý ảnh, đọc traceback ở cửa sổ PowerShell.
