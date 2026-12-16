# BÁO CÁO TỔNG HỢP THỰC NGHIỆM & DỰ BÁO — FSE FINANCIAL SENTIMENT ENGINE

- **Thời điểm tổng hợp (UTC):** `2026-12-16T13:18:26.215851+00:00`
- **Nguồn cảm xúc chính:** `model` (PhoBERT-base-v2 tinh chỉnh 3 lớp)
- **Ngày chốt dữ liệu (sau 14h45 ATC):** `2026-04-14` → **Mục tiêu T+1:** `2026-04-15`
- **Trạng thái Data Health:** `N/A` (Warnings: `0`, Errors: `0`)

## 1. Bảng Đối chiếu Thực nghiệm Ngoại mẫu (Walk-Forward OOS)

| Mô hình | RMSE | R² OOS | Hit Rate | VaR 10% Breach | Kupiec *p* | Christ. *p* | Interval Score | Net Sharpe | Max DD | Turnover |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ANN (Lõi)** | 0.01419 | +0.0850 | 57.25% | 8.50% | 0.3059 | 0.0000 | 0.05520 | **1.036** | -19.70% | 0.0122 |
| **Bi-LSTM Enc–Dec** | 0.01492 | -0.0112 | 41.25% | 8.00% | 0.1686 | 0.0000 | 0.05845 | **0.817** | -21.48% | 0.0042 |
| **Transformer** | 0.01438 | +0.0612 | 61.75% | 9.75% | 0.8671 | 0.0005 | 0.05316 | **1.563** | -11.37% | 0.0481 |
| **Mamba-Lite (S6)** | 0.01498 | -0.0184 | 43.50% | 9.50% | 0.7370 | 0.0000 | 0.05149 | **1.516** | -13.14% | 0.0414 |
| **FSE-RegimeMoE** | 0.01456 | +0.0375 | 56.50% | 9.75% | 0.8671 | 0.0000 | 0.05272 | **1.346** | -15.03% | 0.0331 |
| **Buy & Hold** | 0.01484 | +0.0000 | 51.75% | 10.00% | 1.0000 | 0.0000 | 0.05450 | **0.893** | -38.25% | 0.0025 |

## 2. Phân bổ Trọng số Trung bình của Cổng Điều tiết (FSE-RegimeMoE)

- **ANN (Lõi):** `23.37%`
- **Bi-LSTM Enc–Dec:** `16.80%`
- **Transformer:** `37.36%`
- **Mamba-Lite (S6):** `22.47%`

## 3. Tín hiệu Dự báo Ngày Kế tiếp (T+1)

# Báo cáo Dự báo T+1 — FSE Engine (model)
- **Ngày chốt dữ liệu (sau 14h45 ATC):** `2026-04-14`
- **Ngày giao dịch mục tiêu (T+1):** `2026-04-15`
- **Mô hình tổng hợp chính:** `FSE-RegimeMoE`

## Tín hiệu Chính (FSE-RegimeMoE)
- **Dự báo lợi suất ngành (`avg_return`):** `+0.144%`
- **Dự báo chỉ số cảm xúc (`S_{t+1}`):** `+0.2261`
- **Dự báo thanh khoản (`log_volume`):** `19.366`
- **Biên rủi ro đuôi Online Adaptive CQR VaR 10%:** `-0.971%`
- **Tỷ trọng phân bổ rổ ngân hàng khuyến nghị (`w_t`):** `54.9%`

## Chi tiết từng Kiến trúc Thành phần
| Kiến trúc | Dự báo Lợi suất | VaR 10% | Tỷ trọng w_t | Trọng số cổng MoE |
| :--- | ---: | ---: | ---: | ---: |
| **ANN (Lõi)** | -0.019% | -1.171% | 52.2% | 29.7% |
| **Bi-LSTM Enc–Dec** | +0.188% | -1.127% | 58.7% | 33.2% |
| **Transformer** | +0.387% | -1.064% | 54.6% | 19.1% |
| **Mamba-Lite (S6)** | +0.073% | -0.677% | 52.8% | 18.0% |

## 4. Biểu đồ Trực quan hóa Thực nghiệm

![Hình 1. Đường cong vốn tích lũy và mức sụt giảm vốn (Drawdown) ngoại mẫu sau phí 15 bps/chiều.](figures/01_equity_curves_oos.png)
*Hình 1. Đường cong vốn tích lũy và mức sụt giảm vốn (Drawdown) ngoại mẫu sau phí 15 bps/chiều.*

![Hình 2. So sánh 3 nhóm độ đo cốt lõi (Net Sharpe, RMSE, Interval Score) giữa các kiến trúc.](figures/02_model_benchmark_bars.png)
*Hình 2. So sánh 3 nhóm độ đo cốt lõi (Net Sharpe, RMSE, Interval Score) giữa các kiến trúc.*

![Hình 3. Biến thiên trọng số động của cổng điều tiết Regime-Gated MoE qua các pha thị trường.](figures/03_moe_regime_weights.png)
*Hình 3. Biến thiên trọng số động của cổng điều tiết Regime-Gated MoE qua các pha thị trường.*

![Hình 4. Kiểm định rủi ro đuôi Online Adaptive CQR VaR 10% trên tập ngoại mẫu.](figures/04_var10_tail_risk.png)
*Hình 4. Kiểm định rủi ro đuôi Online Adaptive CQR VaR 10% trên tập ngoại mẫu.*

