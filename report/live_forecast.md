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
