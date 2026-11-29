# Kiến trúc Module ANN Sliding-Window v4 (1-Step Net-of-Cost + Regime Gate + CQR + DSR)

Tài liệu mô tả kiến trúc phiên bản **v4** tích hợp 3 đột phá nghiên cứu tài chính định lượng 2025–2026:

1. **Volatility-Regime Gated Mixture** (*MDPI Risks*, 2026; Guo & Hauptmann, 2025):
   Cổng biến động $g_{\text{reg}} = \sigma(W_{\text{reg}} x_t^{\text{reg}} + b_{\text{reg}})$ lấy đầu vào là `ret_20d_vol`, `range_ratio_20d`, `liq_zscore_20d` để điều tiết động mức đóng góp của nhánh mẫu hình cảm xúc 1 tuần:
   $$z_t^{\text{sent,reg}} = z_t^{\text{sent}} \odot (0.5 + g_{\text{reg}}), \qquad z_t^{\text{react}} = z_t^{\text{sent,reg}} \odot \sigma(W_g z_t^{\text{mkt}} + b_g)$$

2. **1-Step End-to-End Net-of-Cost Portfolio Weight Head** (AFA / *Journal of Finance*, 2025):
   Thay vì chỉ dùng quy trình 2 bước (*dự báo $\hat{r}_{t+1}$ → giao dịch*), mạng bổ sung nhánh `portfolio_head` tách gradient (không làm nhiễu các đầu dự báo điểm), nhận `[fused.detach(), r_hat.detach()]` và xuất tỷ trọng liên tục $w_t \in [0, 1]$, huấn luyện trên chuỗi thời gian liên tục theo hàm mất mát **Differential Sharpe trừ thẳng chi phí giao dịch `c = 15 bps/chiều` và phạt quay vòng**:
   $$r_t^{\text{net}} = w_t r_{t+1} - c |w_t - w_{t-1}|, \qquad \mathcal{L}_{\text{port}} = -\frac{\mathbb{E}[r^{\text{net}}]}{\sqrt{\text{Var}(r^{\text{net}}) + 10^{-6}}} + \lambda_{\text{to}}\,\mathbb{E}\big[(w_t - w_{t-1})^2\big]$$

3. **Conformalized Quantile Regression (CQR — Romano, Patterson & Candès, 2019) & Deflated Sharpe Ratio (DSR — Bailey & López de Prado, 2014):**
   - Hiệu chỉnh một phía nhân quả trên tập validation cho `[q10, q90]` bằng độ lệch bất đồng nhất $\delta_{\text{lo}}, \delta_{\text{hi}}$ nhằm đưa tỷ lệ vi phạm VaR 10% về sát chuẩn 10% (`Kupiec p > 0.05`).
   - Báo cáo **Deflated Sharpe Ratio (`dsr_prob`)** hiệu chỉnh skewness, kurtosis và số phép thử (`dsr_n_trials = 4`) cùng **Model Confidence Set (MCS — Hansen, Lunde & Nason, 2011)** và phân hóa **Quốc doanh (Big 4) vs TMCP Tư nhân**.
