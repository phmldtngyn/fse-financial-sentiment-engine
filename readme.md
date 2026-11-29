# FSE Engine — Financial Sentiment & Banking Correlation Analysis

Hệ thống phân tích cảm xúc tin tức tài chính tiếng Việt và khảo sát mối liên hệ giữa sentiment với lợi nhuận, thanh khoản và biến động của nhóm cổ phiếu ngân hàng Việt Nam — mở rộng thêm **Module ANN Sliding-Window v4** tích hợp **Volatility-Regime Gate**, **1-Step End-to-End Net-of-Cost Portfolio Head**, **Conformalized Quantile VaR 10% (CQR)**, **Model Confidence Set (MCS)** và **Deflated Sharpe Ratio (DSR)**.

> **Kết quả được báo cáo:** 8/8 cặp tương quan có ý nghĩa thống kê ở mức `p < 0.05` trên 2.492 ngày giao dịch trong giai đoạn 2016–2026. Sentiment tích cực có tương quan dương với return và tương quan âm với intraday range; độ lớn sentiment `|S_t|` có tương quan dương với thanh khoản.

> **Lưu ý:** Các giá trị `F1-macro = 0.XX` bên dưới là chỗ giữ chỗ, cần thay bằng kết quả đánh giá thực tế trước khi công bố. Tương quan thống kê không tự chứng minh quan hệ nhân quả.

## Mục lục

- [Tổng quan](#tổng-quan)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Dataset](#dataset)
- [Model](#model)
- [Module ANN Sliding-Window v4 (Regime-Gated, 1-Step Net-of-Cost & CQR VaR)](#module-ann-sliding-window-v4-regime-gated-1-step-net-of-cost--cqr-var)
- [Kết quả phân tích tương quan](#kết-quả-phân-tích-tương-quan)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [API endpoints](#api-endpoints)
- [Dashboard](#dashboard)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Reproducibility](#reproducibility)
- [Tác giả](#tác-giả)
- [License](#license)

## Tổng quan

### Câu hỏi nghiên cứu

> **1. Cảm xúc tin tức tài chính (`S_t`) có tương quan với thanh khoản, lợi nhuận và biến động của nhóm cổ phiếu ngân hàng Việt Nam hay không?**
> **2. Mẫu hình tăng/giảm của chỉ số cảm xúc trong 1 tuần kết hợp với động lực thanh khoản và lợi suất ngành ngân hàng (qua mạng ANN có cổng chế độ biến động và đầu ra tối ưu trực tiếp sau phí giao dịch) có cải thiện dự báo ngày `T+1`, hiệu chuẩn VaR 10% và Net Sharpe thực tế hay không?**

### Các thành phần chính

1. **Mô hình sentiment 3 lớp:** fine-tune PhoBERT-base-v2 để phân loại tin tức thành tiêu cực, trung tính và tích cực.
2. **Phân tích tương quan:** khảo sát mối liên hệ giữa `S_t` và các chỉ số thị trường gồm volume, return và intraday range.
3. **Module ANN Sliding-Window v4 (`scripts/10_ann_sentiment_dynamics.py`):** kiến trúc **Volatility-Regime Gated Residual-AR Ensemble ANN** tích hợp **1-Step Net-of-Cost Portfolio Weight Head** (`tc = 15 bps/chiều` trong hàm loss), **CQR Quantile VaR 10%**, kiểm định **MCS / DM-HLN / Clark–West / Kupiec / Christoffersen / DSR** và phân hóa **Ngân hàng Quốc doanh (Big 4) vs TMCP Tư nhân**.
4. **Pipeline dữ liệu & Ứng dụng:** FastAPI + Streamlit + Docker.

## Kiến trúc hệ thống

```text
                FSE ENGINE PIPELINE

  News sources                    VN-Quant dataset
  CafeF, VnExpress, ...           6,458 LLM-labeled sentences
        |                                   |
        v                                   v
+---------------+                   +---------------+
| Collector     |                   | Preprocessing |
| APScheduler   |                   | Dataset join  |
+-------+-------+                   +-------+-------+
        |                                   |
        |                                   v
        |                           +---------------+
        |                           | PhoBERT 3-cls |
        |                           | best.pt       |
        |                           +-------+-------+
        +-----------------+-----------------+
                          |
          +---------------+---------------+
          |                               |
          v                               v
+-------------------+         +-------------------------------------------+
| FastAPI + Streamlit|        | ANN Sliding-Window Dynamics Module (v4)   |
| API and dashboard |         | 1W Sentiment Motif + Volatility RegimeGate|
+-------------------+         | -> Point [S_t, Return, ΔLogVol]           |
                              | -> CQR Quantile VaR 10% [q10, q50, q90]   |
                              | -> 1-Step Net-of-Cost Weight w_t (15 bps) |
                              | -> MCS, Kupiec, DSR & Bank Dispersion     |
                              +-------------------------------------------+
```

## Dataset

- **Huấn luyện sentiment:** 6.458 câu (`data/processed/*_3class.parquet`, 12,1% negative / 66,3% neutral / 21,6% positive).
- **Phân tích tương quan & ANN Sliding-Window:** 26 mã ngân hàng (`VCB, BID, CTG, TCB, VPB, MBB, ACB, STB, SHB, HDB, LPB, TPB, VIB, MSB, OCB, SSB, EIB, NAB, BVB, SGB, VBB, KLB, PGB, ABB, BAB, PVCB`), chuỗi ngày `2016-04-22` → `2026-04-14` (`s_t_daily_model_vs_gemini.csv`, `data/processed/vietstock_price_daily.csv`).

## Model

- **Backbone NLP:** `VinAI/phobert-base-v2` (135M tham số, checkpoint tại `checkpoints/fse_sft/best.pt`).

## Module ANN Sliding-Window v4 (Regime-Gated, 1-Step Net-of-Cost & CQR VaR)

Chi tiết công thức xem tại [`docs/ann_dynamics_architecture.md`](docs/ann_dynamics_architecture.md).

- **Volatility-Regime Gate:** điều tiết sức mạnh nhánh mẫu hình cảm xúc 1 tuần dựa trên chế độ biến động 20 phiên (`ret_20d_vol`, `range_ratio_20d`, `liq_zscore_20d`).
- **1-Step End-to-End Net-of-Cost Portfolio Head:** trực tiếp tối ưu tỷ trọng $w_t \in [0, 1]$ theo Differential Sharpe có trừ chi phí giao dịch `15 bps/chiều` và phạt quay vòng, đối chiếu song song với quy trình 2 bước (`Predict-then-Trade`) và Buy & Hold.
- **CQR Quantile VaR 10% & DSR:** hiệu chỉnh Conformal nhân quả trên tập validation cho `[q10, q90]` (kiểm định Kupiec & Christoffersen) và báo cáo Deflated Sharpe Ratio (`dsr_prob`).

## Kết quả phân tích tương quan

`n = 2.492`, giai đoạn 2016–2026 (`S_t ↔ Return`: `r = +0.1414***`, `S_t ↔ Intraday Range`: `r = -0.1223***`, `|S_t| ↔ log(Volume)`: `r = +0.1595***`).

## Cài đặt

```powershell
git clone https://github.com/phmldtngyn/fse-financial-sentiment-engine.git
cd fse-financial-sentiment-engine
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Sử dụng

```bash
# Chạy Module ANN Sliding-Window v4 & xuất báo cáo học thuật đầy đủ (7 biểu đồ + Markdown/JSON)
python -m scripts.10_ann_sentiment_dynamics

# Đối chiếu cả 2 nguồn cảm xúc (Gemini vs PhoBERT Model)
python -m scripts.10_ann_sentiment_dynamics --sentiment-source both

# Chạy kiểm thử tự động v4
python tests/test_ann_dynamics.py
```

## API endpoints

Base URL mặc định: `http://localhost:8000` (`POST /api/v1/sentiment`, `POST /api/v1/rag/query`, `GET /api/v1/correlation`, `GET /health`).

## Dashboard

Dashboard Streamlit gồm ba tab: **Sentiment**, **RAG**, và **Banking Correlation**.

## Cấu trúc dự án

```text
fse-financial-sentiment-engine/
├── api/ & dashboard/
├── config/ann_dynamics.yaml          # Cấu hình v4 (Regime Gate, 1-Step Net-of-Cost, CQR, DSR)
├── src/
│   ├── analysis/ann_academic_metrics.py   # DM-HLN, CW, MCS, Kupiec, Christoffersen, DSR
│   └── models/ann_sentiment_dynamics.py   # Regime-Gated + 1-Step Net-of-Cost + CQR ANN v4
├── scripts/10_ann_sentiment_dynamics.py   # Runner chính v4 & xuất báo cáo
├── docs/ann_dynamics_architecture.md
├── tests/test_ann_dynamics.py
├── install_ann_addon.py
└── readme.md
```

## Reproducibility

Toàn bộ tham số cố định trong `config/ann_dynamics.yaml` (`seed: 42`, `train_window: 500`, `step_size: 15`, `n_ensemble: 3`, `conformal_cqr: true`, `portfolio_tc_bps: 15.0`), tuân thủ nghiêm ngặt tính nhân quả (zero lookahead leakage).

## Tác giả

**Phạm Lê Đạt Nguyên** — [phmldtngyn/fse-financial-sentiment-engine](https://github.com/phmldtngyn/fse-financial-sentiment-engine)

## License

Đồ án nghiên cứu, dự kiến sử dụng cho mục đích học thuật.
