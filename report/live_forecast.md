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
