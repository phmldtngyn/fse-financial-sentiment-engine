# FSE Financial Sentiment Engine

Hệ thống phân tích cảm xúc tin tức tài chính và dự báo ngắn hạn ($T+1$) cho **26 cổ phiếu ngân hàng niêm yết Việt Nam** (2016–2026), thiết kế theo kỷ luật chống rò rỉ tương lai (*strict 14:45 HOSE ATC cutoff*, *CausalScaler*, *Walk-Forward*).

## Kiến trúc Mô hình (`FSE-RegimeMoE`)
Hệ thống so sánh song song **4 kiến trúc học sâu nhân quả** trên cùng tập đặc trưng ngày giao dịch (kèm `sentiment_variance` và `news_count`), sau đó tổng hợp bằng tầng **Regime-Gated Mixture-of-Experts** và hiệu chuẩn rủi ro đuôi bằng **Online Adaptive CQR (VaR 10%)**:
1. **ANN (`ann`):** MLP + Linear AR Skip + Volatility-Regime Gate *(lõi chính)*.
2. **Bi-LSTM Encoder–Decoder (`bilstm`):** Bi-LSTM 2 chiều chạy chặt trong cửa sổ quá khứ $[t-L+1, \dots, t]$ + Attention Decoder.
3. **Transformer (`transformer`):** Multi-Head Self-Attention Encoder có mặt nạ nhân quả (*causal mask*).
4. **Mamba-Lite (`mamba`):** Selective State Space Model (S6) viết bằng PyTorch thuần (chạy mượt cả CPU lẫn GPU).
5. **Tổng hợp (`FSE-RegimeMoE`):** Cổng điều tiết theo biến động thị trường học trọng số động $\pi_k(X_t)$ cho 4 mô hình thành phần + hiệu chuẩn **Online Adaptive CQR** & **Interval Score**.

*(Nguồn cảm xúc chính thức: **`PhoBERT-base-v2`** đã tinh chỉnh 3 lớp; nguồn **Gemini** tách riêng làm nhánh kiểm chứng chéo độc lập.)*

---

## 1. Cài đặt nhanh (3 bước)

```bash
# Bước 1: Clone kho mã nguồn
git clone https://github.com/phmldtngyn/fse-financial-sentiment-engine.git
cd fse-financial-sentiment-engine

# Bước 2: Tạo môi trường ảo và cài thư viện
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install -r requirements.txt

# Bước 3: Kiểm tra nhanh gói đa mô hình & cơ chế ghi đè checkpoint
python -m unittest tests.test_multimodel_pack -v
```

---

## 2. Hai câu lệnh chạy chính hằng ngày

Toàn bộ luồng điều phối nằm tại `orchestrator/run_pipeline.py` và được tách rõ thành **2 chế độ lệnh**:

| Nhu cầu | Câu lệnh chạy | Việc hệ thống thực hiện |
| :--- | :--- | :--- |
| **1. Crawl + Huấn luyện lại hôm nay** *(định kỳ cuối tuần / mỗi 15 ngày)* | `python orchestrator/run_pipeline.py --mode train` | Crawl tin & giá mới → Cắt giờ 14h45 ATC & Data Health → Train cả 4 kiến trúc + `FSE-RegimeMoE` → **Ghi đè trực tiếp** bộ trọng số mới nhất vào `checkpoints/latest/` → Xuất báo cáo & đồng bộ Paper-Trading. |
| **2. Crawl + Trả báo cáo nhanh** *(chạy hằng ngày sau 14h45)* | `python orchestrator/run_pipeline.py --mode predict` | Crawl tin & giá mới → Cắt giờ 14h45 ATC & Data Health → **Không train lại**, nạp ngay bộ trọng số mới nhất trong `checkpoints/latest/` → Trả dự báo $T+1$, VaR 10%, tỷ trọng $w_t$ & cập nhật Paper-Trading. |

### Một số tùy chọn mở rộng hay dùng
```bash
# Train nhanh chỉ trên cửa sổ gần nhất (bỏ qua Walk-Forward 400 ngày, vẫn ghi đè checkpoints/latest/)
python orchestrator/run_pipeline.py --mode train --skip-walkforward

# Chỉ chạy 2 mô hình cụ thể (ví dụ ANN và Bi-LSTM) với độ dài chuỗi L = 20 ngày
python orchestrator/run_pipeline.py --mode train --models ann,bilstm --seq-len 20

# Chạy suy luận nhanh khi dữ liệu hôm nay đã được crawl sẵn
python orchestrator/run_pipeline.py --mode predict --skip-crawl

# Chạy đầy đủ cả chuỗi kiểm định kinh tế lượng (scripts/03..09) khi train
python orchestrator/run_pipeline.py --mode train --with-econometrics
```

### Quy tắc quản lý Checkpoint (`checkpoints/latest/`)
- Mọi lượt `--mode train` đều ghi ra file tạm `.tmp` rồi dùng `os.replace()` để **ghi đè an toàn** lên lượt train trước đó (`ann_model.pt`, `bilstm_model.pt`, `transformer_model.pt`, `mamba_model.pt`, `moe_model.pt`, `manifest.json`).
- Ổ cứng luôn chỉ giữ **1 bộ trọng số mới nhất**, không sinh file rác và không hỏng checkpoint nếu tiến trình bị ngắt giữa chừng.

---

## 3. Chuẩn hóa dữ liệu đầu ra & API cho Web App

Sau mỗi lượt chạy (`--mode train` hoặc `--mode predict`), hệ thống tự động cập nhật bộ tệp chuẩn JSON để bất kỳ giao diện Web App nào (React, Next.js, Streamlit) đều có thể đọc trực tiếp mà không cần chạm vào code huấn luyện:

- **Báo cáo đọc ngay (Markdown):**
  - `data/processed/ann_dynamics/model/live_report_latest.md` *(Tín hiệu $T+1$ hằng ngày)*
  - `data/processed/ann_dynamics/model/multimodel_benchmark.md` *(Bảng so sánh 4 mô hình + MoE)*
- **Gói JSON tổng hợp duy nhất cho Frontend:**
  - `data/processed/webapp_payload.json` *(chứa đủ: `live_forecast`, `per_model_forecasts`, `benchmark`, `checkpoints`, `data_health`, `paper_trading_summary`)*

### Chạy Backend API & Dashboard
```bash
# Khởi động FastAPI (gắn router api/routes/multimodel.py)
uvicorn api.main:app --reload --port 8000

# Khởi động Dashboard Streamlit (tùy chọn)
streamlit run dashboard/pages/01_ann_forecast_var.py
```

Các endpoint chuẩn sẵn sàng cho Web App:
- `GET /api/multimodel/webapp-payload` — Toàn bộ dữ liệu 1 lần gọi cho trang chủ Web App.
- `GET /api/multimodel/live?sentiment_source=model` — Dự báo $T+1$, VaR 10% và trọng số cổng MoE.
- `GET /api/multimodel/benchmark?sentiment_source=model` — Bảng so sánh RMSE, $R^2_{\text{OOS}}$, Hit Rate, Interval Score, Net Sharpe.
- `GET /api/multimodel/checkpoints` — Thông tin thời điểm train và cấu hình bộ trọng số đang hoạt động.
