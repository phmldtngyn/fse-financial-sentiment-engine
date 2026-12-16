# Báo cáo Dự báo T+1 — FSE Engine (model)
- **Ngày chốt dữ liệu (sau 14h45 ATC):** `2026-04-14`
- **Ngày giao dịch mục tiêu (T+1):** `2026-04-15`
- **Mô hình tổng hợp chính:** `FSE-RegimeMoE`

## Tín hiệu Chính (FSE-RegimeMoE)
- **Dự báo lợi suất ngành (`avg_return`):** `-13.582%`
- **Dự báo chỉ số cảm xúc (`S_{t+1}`):** `-0.0018`
- **Biên rủi ro đuôi Online Adaptive CQR VaR 10%:** `0.461%`
- **Tỷ trọng phân bổ rổ ngân hàng khuyến nghị (`w_t`):** `50.8%`

## Chi tiết từng Kiến trúc Thành phần
| Kiến trúc | Dự báo Lợi suất | VaR 10% | Tỷ trọng w_t | Trọng số cổng MoE |
| :--- | ---: | ---: | ---: | ---: |
| **ann** | -8.068% | -7.572% | 50.4% | 10.9% |
| **bilstm** | +11.840% | -1.176% | 53.8% | 12.8% |
| **transformer** | -20.008% | -1.049% | 50.2% | 62.2% |
| **mamba** | -12.682% | 1.663% | 51.1% | 14.1% |
