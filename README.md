# FSE Financial Sentiment Engine

Hệ thống phân tích cảm xúc tin tức tài chính và dự báo ngắn hạn ($T+1$) cho **26 cổ phiếu ngân hàng niêm yết Việt Nam** (2016–2026), thiết kế theo kỷ luật chống rò rỉ tương lai (*strict 14:45 HOSE ATC cutoff*, *CausalScaler*, *Target Scaling*, *Walk-Forward*).

## Kiến trúc Mô hình (`FSE-RegimeMoE`)
Hệ thống huấn luyện song song **4 kiến trúc học sâu nhân quả** trên cùng tập đặc trưng ngày giao dịch (kèm `sentiment_variance` và `news_count`), áp dụng chuẩn hóa biến mục tiêu nhân quả (*Target Scaling* + *Validation Shrinkage*), tổng hợp bằng tầng **Regime-Gated Mixture-of-Experts** và hiệu chuẩn rủi ro đuôi bằng **Online Adaptive CQR (VaR 10%)**:
1. **ANN (`ann`):** MLP + Linear AR Skip + Volatility-Regime Gate *(lõi chính)*.
2. **Bi-LSTM Encoder–Decoder (`bilstm`):** Bi-LSTM 2 chiều chạy chặt trong cửa sổ quá khứ $[t-L+1, \dots, t]$ + Attention Decoder.
3. **Transformer (`transformer`):** Multi-Head Self-Attention Encoder có mặt nạ nhân quả (*causal mask*).
4. **Mamba-Lite (`mamba`):** Selective State Space Model (S6) viết bằng PyTorch thuần (tối ưu chạy mượt trên cả CPU lẫn GPU).
5. **Tổng hợp (`FSE-RegimeMoE`):** Cổng điều tiết theo biến động thị trường học trọng số động $\pi_k(X_t)$ cho 4 mô hình thành phần + hiệu chuẩn **Online Adaptive CQR** & **Interval Score**.

---

## 1. Cài đặt nhanh (3 bước)

```bash
# Bước 1: Clone kho mã nguồn
git clone https://github.com/phmldtngyn/fse-financial-sentiment-engine.git
cd fse-financial-sentiment-engine

# Bước 2: Tạo môi trường ảo và cài thư viện
python -m venv venv
# Windows (PowerShell): .\venv\Scripts\Activate.ps1
# Linux / macOS:        source venv/bin/activate
pip install -r requirements.txt

# Bước 3: Kiểm tra nhanh toàn bộ bộ test tự động
python -m unittest tests.test_multimodel_pack -v
```

---

## 2. Hai câu lệnh chạy chính hằng ngày

Toàn bộ luồng điều phối nằm tại `orchestrator/run_pipeline.py` và được tách rõ thành **2 chế độ lệnh**:

| Nhu cầu | Câu lệnh chạy | Việc hệ thống thực hiện |
| :--- | :--- | :--- |
| **1. Crawl + Train + Xuất báo cáo đầy đủ** *(định kỳ cuối tuần / 15–30 ngày)* | `python orchestrator/run_pipeline.py --mode train` | Crawl tin & giá mới → Cắt giờ 14h45 ATC & Data Health → Train cả 4 kiến trúc + `FSE-RegimeMoE` → **Ghi đè an toàn** bộ trọng số mới nhất vào `checkpoints/latest/` → Tổng hợp toàn bộ bảng, JSON & 4 biểu đồ 300 DPI vào thư mục **`report/`**. |
| **2. Crawl + Suy luận nhanh từ bộ đã train** *(chạy hằng ngày sau 14h45)* | `python orchestrator/run_pipeline.py --mode predict` | Crawl tin & giá mới → Cắt giờ 14h45 ATC & Data Health → **Không train lại**, nạp trực tiếp bộ trọng số gần nhất từ `checkpoints/latest/` → Cập nhật dự báo $T+1$, `report/webapp_payload.json` & Paper-Trading. |

### Một số tùy chọn mở rộng hay dùng
```bash
# Chạy train khi dữ liệu đã crawl sẵn trong ngày
python orchestrator/run_pipeline.py --mode train --skip-crawl --allow-critical-health

# Chạy suy luận nhanh khi dữ liệu đã crawl sẵn
python orchestrator/run_pipeline.py --mode predict --skip-crawl --allow-critical-health

# Chỉ chạy nhóm mô hình cụ thể với cửa sổ chuỗi L = 20 ngày
python orchestrator/run_pipeline.py --mode train --models ann,bilstm,transformer,mamba --seq-len 20
```

---

## 3. Cấu trúc Thư mục `report/` (Ngang hàng `data/`) & API cho Web App

Toàn bộ sản phẩm đầu ra được tách gọn khỏi `data/processed/` và đóng gói vào **1 thư mục duy nhất `report/`**:

```text
fse-financial-sentiment-engine/
├── data/                    # Dữ liệu thô & dữ liệu đã tiền xử lý
├── checkpoints/latest/      # Duy nhất 1 bộ trọng số mới nhất (tự ghi đè an toàn)
└── report/                  # TOÀN BỘ BÁO CÁO, BIỂU ĐỒ & PAYLOAD WEB APP
    ├── summary_report.md    # Báo cáo tổng hợp hoàn chỉnh (bảng + ảnh + T+1)
    ├── webapp_payload.json  # Gói JSON duy nhất cấp cho Frontend Web App
    ├── benchmark_metrics.csv / .json
    ├── oos_predictions.csv  # Chuỗi OOS theo ngày (lợi suất, VaR, tỷ trọng, cổng MoE)
    ├── live_forecast.md / .json
    └── figures/
        ├── 01_equity_curves_oos.png
        ├── 02_model_benchmark_bars.png
        ├── 03_moe_regime_weights.png
        └── 04_var10_tail_risk.png
```

### Khởi động Backend API cho Web App
```bash
uvicorn api.main:app --reload --port 8000
```
Các endpoint chuẩn đọc trực tiếp từ `report/`:
- `GET /api/multimodel/webapp-payload` — Toàn bộ dữ liệu 1 lần gọi cho trang chủ Web App.
- `GET /api/multimodel/live` — Dự báo $T+1$, VaR 10% và trọng số cổng MoE.
- `GET /api/multimodel/benchmark` — Bảng so sánh 4 kiến trúc + `FSE-RegimeMoE` + Buy & Hold.
- `GET /api/multimodel/checkpoints` — Thông tin bộ trọng số mới nhất trong `checkpoints/latest/`.
- `GET /api/multimodel/figures/{filename}` — Phục vụ trực tiếp 4 biểu đồ PNG 300 DPI.
