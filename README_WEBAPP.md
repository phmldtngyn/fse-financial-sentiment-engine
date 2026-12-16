# FSE Local Interactive Web-App (Không dùng FastAPI / Streamlit)

Gói giao diện Web-App nhẹ sử dụng 100% thư viện chuẩn Python (`http.server`), kết nối trực tiếp tới bộ trọng số nặng trên máy cục bộ của bạn (`checkpoints/latest/`, `PhoBERT`, `scripts/11_benchmark_dl_architectures.py`).

## 1. Cài đặt (30 giây)
Giải nén toàn bộ gói này vào thẳng thư mục gốc dự án:
`D:\NCKH-FINTECH\FSE\fse_sentiment_index\`

Cấu trúc sau khi giải nén:
- `webapp/server.py` — máy chủ Python chuẩn (không cần cài thêm thư viện)
- `webapp/index.html` — giao diện 1 trang: 1 nút bấm chạy dự báo trực tiếp + Hướng dẫn Trade + Bảng OOS + Biểu đồ 300 DPI + Nhật ký chạy thực
- `start_webapp_local.bat` — mở ngay tại `http://127.0.0.1:8000`
- `start_webapp_public_https.bat` — mở kèm link `https://...trycloudflare.com` công khai để gửi trực tiếp cho giảng viên

## 2. Cách trình diễn trực tiếp
- **Demo trên máy chiếu / laptop cá nhân**: Nhấp đúp `start_webapp_local.bat` → trình duyệt tự mở → bấm nút **"Chạy Dự báo Trực tiếp (T+1)"**.
- **Gửi link HTTPS cho thầy bấm thử trực tiếp**:
  1. Cài 1 lần duy nhất trong PowerShell: `winget install --id Cloudflare.cloudflared`
  2. Nhấp đúp `start_webapp_public_https.bat` → copy đường link `https://...trycloudflare.com` hiện trên màn hình gửi cho thầy.
  3. Khi thầy bấm nút trên link đó, laptop của bạn sẽ chạy thẳng mô hình học sâu bằng bộ trọng số local (~3–5 giây) và trả kết quả + nhật ký chạy thật lên màn hình của thầy.
