# BaiTapKetMon MVVM

## Chạy trên Windows

1. Cài Python 3.12 cùng Python Launcher.
2. Giải nén toàn bộ ZIP và mở PowerShell tại thư mục dự án.
3. Tạo môi trường ảo (chỉ cần làm lần đầu):

```powershell
py -3.12 -m venv .venv
```

4. Cài đặt thư viện (chỉ cần làm lần đầu, cần Internet):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.runtime.txt
```

5. Khởi chạy ứng dụng Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Các lần sau chỉ cần chạy lại bước 5. Nhấn `Ctrl+C` hoặc đóng cửa sổ lệnh để dừng ứng dụng.

## Thành phần

- `aqsystem/` chứa Model, dịch vụ mô hình và ViewModel.
- `app.py` là giao diện Streamlit.
- `requirements.runtime.txt` chứa danh sách thư viện cần cài đặt.
- `data/raw/` chứa số đo trạm OpenAQ và manifest nguồn dữ liệu.
- `artifacts/` chứa mô hình và báo cáo đánh giá đã tạo.
- `tools/fetch_openaq.py` dùng để tải lại dữ liệu công khai.

Huấn luyện lại từ thư mục dự án bằng

```powershell
.\.venv\Scripts\python.exe -m aqsystem.cli
```

Lệnh tải dữ liệu mới

```powershell
.\.venv\Scripts\python.exe tools\fetch_openaq.py --start 2024-01-29 --end 2026-12-20
```

Sau khi tải, huấn luyện lại và khởi động lại ứng dụng. Nguồn dữ liệu và SHA-256 từng tệp nằm trong `data/raw/manifest.json`.

## Giới hạn

Dữ liệu là số đo trạm [OpenAQ 2161292](https://explore.openaq.org/locations/2161292), có khoảng trống và sai số đo. [Kho dữ liệu](https://docs.openaq.org/aws/about) không bảo đảm chính xác tuyệt đối. Hệ thống dự báo hồi cứu, chưa dùng dữ liệu khí tượng tại trạm. Chỉ số tính toán và dự báo không phải cảnh báo chính thức. Xem `artifacts/report.json` để biết kết quả và giới hạn đánh giá.

Bản phát hành chỉ gồm tệp cần chạy và tái huấn luyện. Bộ kiểm thử và công cụ đóng gói được giữ trong bản mã nguồn phát triển.
