# BÁO CÁO TỔNG HỢP THỰC NGHIỆM & DỰ BÁO — FSE FINANCIAL SENTIMENT ENGINE

- **Thời điểm tổng hợp (UTC):** `2026-12-16T14:39:00.060047+00:00`
- **Nguồn cảm xúc chính:** `model` (PhoBERT-base-v2 tinh chỉnh 3 lớp)
- **Ngày chốt dữ liệu (sau 14h45 ATC):** `2026-04-14` → **Mục tiêu T+1:** `2026-04-15`
- **Trạng thái Data Health:** `N/A` (Warnings: `0`, Errors: `0`)

## 1. Bảng Đối chiếu Thực nghiệm Ngoại mẫu (Walk-Forward OOS)

| Mô hình | RMSE | R² OOS | Hit Rate | VaR 10% Breach | Kupiec *p* | Christ. *p* | Interval Score | Net Sharpe | Max DD | Turnover |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FSE-MambaFormer** | 0.01497 | -0.0171 | 50.50% | 9.75% | 0.8671 | 0.0005 | 0.05322 | **1.553** | -10.80% | 0.0456 |
| **Transformer** | 0.01438 | +0.0612 | 61.75% | 9.75% | 0.8671 | 0.0005 | 0.05316 | **1.563** | -11.37% | 0.0481 |
| **Mamba-Lite (S6)** | 0.01498 | -0.0184 | 43.50% | 9.50% | 0.7370 | 0.0000 | 0.05149 | **1.516** | -13.14% | 0.0414 |
| **ANN (Lõi)** | 0.01419 | +0.0850 | 57.25% | 8.50% | 0.3059 | 0.0000 | 0.05520 | **1.036** | -19.70% | 0.0122 |
| **Bi-LSTM Enc–Dec** | 0.01492 | -0.0112 | 41.25% | 8.00% | 0.1686 | 0.0000 | 0.05845 | **0.817** | -21.48% | 0.0042 |
| **Buy & Hold** | 0.01484 | +0.0000 | 51.75% | 10.00% | 1.0000 | 0.0000 | 0.05450 | **0.893** | -38.25% | 0.0025 |

## 3. Tín hiệu Dự báo Ngày Kế tiếp (T+1)

# Báo cáo Dự báo T+1 — FSE Engine (model)
- **Ngày chốt dữ liệu (sau 14h45 ATC):** `2026-04-14`
- **Ngày giao dịch mục tiêu (T+1):** `2026-04-15`
- **Mô hình tổng hợp chính:** `FSE-MambaFormer`

## Tín hiệu Chính (FSE-MambaFormer)
- **Dự báo lợi suất ngành (`avg_return`):** `+0.094%`
- **Dự báo chỉ số cảm xúc (`S_{t+1}`):** `+0.4407`
- **Dự báo thanh khoản (`log_volume`):** `19.316`
- **Biên rủi ro đuôi Online Adaptive CQR VaR 10%:** `-1.312%`
- **Tỷ trọng phân bổ rổ ngân hàng khuyến nghị (`w_t`):** `51.3%`

## Chi tiết từng Kiến trúc Thành phần
| Kiến trúc | Dự báo Lợi suất | VaR 10% | Tỷ trọng w_t | Trọng số cổng MoE |
| :--- | ---: | ---: | ---: | ---: |
| **ANN (Lõi)** | -0.019% | -1.171% | 52.2% | - |
| **Bi-LSTM Enc–Dec** | +0.188% | -1.127% | 58.7% | - |
| **Transformer** | +0.387% | -1.064% | 54.6% | - |
| **Mamba-Lite (S6)** | +0.073% | -0.677% | 52.8% | - |
| **FSE-MambaFormer** | +0.094% | -1.312% | 51.3% | - |

## 4. Biểu đồ Trực quan hóa Thực nghiệm

![Hình 1. Đường cong vốn tích lũy và mức sụt giảm vốn (Drawdown) ngoại mẫu sau phí 15 bps/chiều.](figures/01_equity_curves_oos.png)
*Hình 1. Đường cong vốn tích lũy và mức sụt giảm vốn (Drawdown) ngoại mẫu sau phí 15 bps/chiều.*

![Hình 2. So sánh 3 nhóm độ đo cốt lõi (Net Sharpe, RMSE, Interval Score) giữa các kiến trúc.](figures/02_model_benchmark_bars.png)
*Hình 2. So sánh 3 nhóm độ đo cốt lõi (Net Sharpe, RMSE, Interval Score) giữa các kiến trúc.*

![Hình 3. Diễn biến tỷ trọng phân bổ danh mục động của FSE-MambaFormer so với các mô hình đối chiếu.](figures/03_portfolio_weights_oos.png)
*Hình 3. Diễn biến tỷ trọng phân bổ danh mục động của FSE-MambaFormer so với các mô hình đối chiếu.*

![Hình 4. Kiểm định rủi ro đuôi Online Adaptive CQR VaR 10% trên tập ngoại mẫu.](figures/04_var10_tail_risk.png)
*Hình 4. Kiểm định rủi ro đuôi Online Adaptive CQR VaR 10% trên tập ngoại mẫu.*

