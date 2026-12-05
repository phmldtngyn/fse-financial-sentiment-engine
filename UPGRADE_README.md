# FSE Financial Sentiment Engine — Gói bổ sung & nâng cấp (Upgrade Pack)

Gói này bổ sung trực tiếp 6 mảng còn thiếu trong `fse-financial-sentiment-engine` mà không phá vỡ mã nguồn hay dữ liệu hiện có.

## 1. Cấu trúc các file trong gói
- `src/optimization/portfolio_optimizer.py`: Tối ưu danh mục **cấp từng mã ngân hàng** (`SentimentBlackLittermanOptimizer`, `MeanVarianceCVaROptimizer`) kết hợp tín hiệu cảm xúc từng mã + tỷ trọng ngành $w_t$ từ ANN v4 + bộ lọc thanh khoản tối thiểu (`min_adv_vnd`).
- `src/optimization/vn_execution_sim.py`: Mô phỏng thực thi giao dịch thực tế thị trường Việt Nam (`VNMarketExecutionSimulator`): khóa chu kỳ thanh toán **T+2.5**, chặn lệnh khi đụng trần/sàn (HOSE $\pm 7\%$, HNX $\pm 10\%$, UPCoM $\pm 15\%$), phí 15 bps + thuế bán 10 bps + giới hạn tham gia thanh khoản + *drawdown kill-switch*.
- `src/data/strict_cutoff_guard.py`: Siết chặt cutoff tin tức theo giờ đóng cửa ATC **14:45 ICT** và kiểm định *look-ahead leakage*.
- `src/monitoring/data_health.py`: Kiểm tra sức khỏe dữ liệu hằng ngày (độ tươi giá Vietstock, hụt lượng tin crawl so với trung bình 20 phiên, tỷ lệ NaN, trượt phân phối $S_t$ theo z-score) xuất ra `data/processed/monitoring/health_status.json`.
- `src/monitoring/paper_trader.py`: Nhật ký **Paper-Trading out-of-sample** lưu bằng SQLite (`data/processed/paper_trading.db`) để ghi dự báo trước phiên mở cửa và đối chiếu kết quả thực tế sau phiên.
- `src/rag/explainer.py`: Tầng giải thích nguyên nhân biến động $S_t$ theo ngày (Top tin tích cực/tiêu cực nhất + phân rã theo từng mã ngân hàng, hỗ trợ cả chạy offline và hook LLM tùy chọn).
- `orchestrator/run_all_v2.py`: Kết nối tự động `orchestrator/run_all.py` với bước kiểm tra ATC 14:45, `data_health`, chạy `scripts/10_ann_sentiment_dynamics.py` (kèm tùy chọn `--with-econometrics`) và đồng bộ `PaperTradingLedger`.
- `api/schemas_v2.py`, `api/routes/forecast.py`, `api/main_v2.py`: Mở rộng REST API dưới `/api/v1/forecast/*` (`/live`, `/portfolio`, `/explain`, `/health`, `/paper-trading`).
- `dashboard/pages/01_ann_forecast_var.py`, `02_stock_portfolio_t25.py`, `03_monitoring_paper_trading.py`: Bổ sung 3 trang Streamlit trực quan hóa cho thư mục `dashboard/pages/`.
- `tests/test_upgrade_pack.py`: Bộ kiểm thử tự động xác nhận toàn bộ các module mới.

## 2. Cách tích hợp vào kho lưu trữ gốc
Giải nén trực tiếp vào thư mục gốc của `fse-financial-sentiment-engine` (các file đều đặt tên mới hoặc điền vào thư mục đang trống như `src/optimization/` và `dashboard/pages/`, riêng `api/main_v2.py` và `orchestrator/run_all_v2.py` giữ song song để bạn chủ động thay thế `main.py` / `run_all.py` khi đã test xong):

```bash
unzip -o fse_upgrade_pack.zip -d /path/to/fse-financial-sentiment-engine
cd /path/to/fse-financial-sentiment-engine
```

## 3. Lệnh chạy kiểm thử & vận hành
```bash
# 1. Chạy kiểm thử gói nâng cấp
python -m unittest tests/test_upgrade_pack.py -v

# 2. Chạy toàn bộ pipeline tự động (kèm ANN v4 + health check + paper-trading)
python orchestrator/run_all_v2.py --sentiment-source both

# 3. Khởi chạy API v2 và Dashboard đa trang
uvicorn api.main_v2:app --host 0.0.0.0 --port 8000 --reload
streamlit run dashboard/app.py
```
