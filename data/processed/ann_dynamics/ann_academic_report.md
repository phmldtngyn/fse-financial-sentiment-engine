# Báo cáo Kiểm định Học thuật — ANN Sliding-Window Sentiment Dynamics (GEMINI)

- **Thời điểm chạy:** `2026-11-29 12:51:56`
- **Tệp dữ liệu nguồn:** `D:\NCKH-FINTECH\FSE\fse_sentiment_index\s_t_daily_model_vs_gemini.csv`
- **Nguồn chỉ số cảm xúc:** `gemini` (cột `S_t`)
- **Khoảng thời gian dữ liệu:** `2016-04-22` đến `2026-04-14` (`N = 1996` phiên giao dịch)
- **Cửa sổ mẫu hình cảm xúc:** `5` phiên (~1 tuần giao dịch)
- **Cơ chế cập nhật thời gian:** `sliding` | `train_window = 252` phiên | `step_size = 20` phiên | `warm_start = True`
- **Tập kiểm định Out-of-Sample (OOS):** `400` phiên (`2024-05-07` → `2026-04-14`), tổng `20` cửa sổ tái huấn luyện
- **Backend ANN:** `torch` | Kiến trúc: Dual-Branch Coupled ANN (`pattern_latent=16`, `market_latent=32`, `hidden=[64, 32]`, `dropout=0.2`)

> **Quy ước mức ý nghĩa thống kê:** `*** p < 0.01`, `** p < 0.05`, `* p < 0.10`. Toàn bộ chuẩn hóa (StandardScaler), trích xuất mẫu hình và Early Stopping đều tuân thủ nghiêm ngặt tính nhân quả (zero lookahead bias).

## 1. Dự báo sống cho ngày giao dịch kế tiếp (T+1)

- **Ngày quan sát gần nhất (`T`):** `2026-04-14`
- **Mẫu hình cảm xúc 1 tuần hiện tại:** `Choppy_Oscillation`
- **Dự báo `S_{T+1}`:** `+0.2611`
- **Dự báo lợi suất ngành ngân hàng `avg_return_{T+1}`:** `+0.0683%` (`+6.83` bps)
- **Dự báo thanh khoản `log_volume_{T+1}`:** `19.4819`

## 2. Chẩn đoán kinh tế lượng chuỗi gốc (ADF Stationarity & Granger Causality)

### 2.1. Kiểm định tính dừng Augmented Dickey–Fuller (ADF)

| series | adf_stat | best_lag | stationary_verdict |
| --- | --- | --- | --- |
| S_t | -18.7101 | 3 | Stationary (p < 0.01) |
| avg_return | -44.2738 | 0 | Stationary (p < 0.01) |
| log_volume | -3.2430 | 4 | Stationary (p < 0.05) |

### 2.2. Kiểm định nhân quả Granger song biến (lags 1..5)

| direction | best_lag | f_stat | p_value | sig |
| --- | --- | --- | --- | --- |
| S_t -> avg_return | 2 | 3.1466 | 0.0432 | ** |
| S_t -> log_volume | 1 | 3.4642 | 0.0629 | * |
| avg_return -> S_t | 2 | 5.6625 | 0.0035 | *** |
| log_volume -> S_t | 1 | 2.1301 | 0.1446 |  |
| log_volume -> avg_return | 2 | 1.9724 | 0.1394 |  |
| avg_return -> log_volume | 5 | 12.3496 | 0.0000 | *** |

## 3. Kết quả kiểm định học thuật — Biến mục tiêu: Chỉ số cảm xúc S_t (T+1)

### 3.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.47116 | 0.37928 | -0.2497 | 0.6519 | 0.8464 | -0.0765 | -0.0759 |
| ANN_No_Sentiment_Pattern | 400 | 0.44999 | 0.36339 | -0.1399 | 0.6283 | 0.8084 | 0.0177 | -0.0152 |
| Ridge_Multivariate | 400 | 0.47015 | 0.37389 | -0.2443 | 0.6475 | 0.8446 | -0.0950 | -0.0861 |
| AR_Lag5 | 400 | 0.42603 | 0.34855 | -0.0217 | 0.6618 | 0.7653 | 0.0204 | 0.0235 |
| Naive_RW | 400 | 0.55666 | 0.43642 | -0.7444 | 0.6209 | 1.0000 | 0.1198 | 0.1042 |
| Historical_Mean | 400 | 0.42148 | 0.34708 | 0.0000 | 0.6675 | 0.7571 | -0.0863 | -0.0578 |

### 3.2. Độ chính xác xu hướng & Kiểm định định thời (Pesaran–Timmermann & Henriksson–Merton)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 67.00% | 67.50% | 0.6732 | 6.968 | 0.0000 | 0.3462 | 0.0000 |
| ANN_No_Sentiment_Pattern | 69.25% | 70.50% | 0.7037 | 8.178 | 0.0000 | 0.4071 | 0.0000 |
| Ridge_Multivariate | 70.50% | 69.50% | 0.6928 | 7.778 | 0.0000 | 0.3854 | 0.0000 |
| AR_Lag5 | 73.75% | 69.25% | 0.6917 | 7.680 | 0.0000 | 0.3830 | 0.0000 |
| Naive_RW | 64.50% | 48.00% | 0.3243 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 73.50% | 68.75% | 0.6865 | 7.476 | 0.0000 | 0.3726 | 0.0000 |

### 3.3. Kiểm định so sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

_(DM > 0 & p < 0.05 hoặc CW > 0 & p < 0.05 cho thấy `ANN_Sliding_Full` vượt trội hơn benchmark có ý nghĩa thống kê)_

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | -2.437 | 0.0153 | ** | -2.002 | 0.0459 | ** | 1.462 | 0.0718 | * |
| Ridge_Multivariate | ANN_Sliding_Full | -0.089 | 0.9288 |  | -0.595 | 0.5522 |  | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | -5.072 | 0.0000 | *** | -3.663 | 0.0003 | *** | -0.751 | 0.7738 |  |
| Naive_RW | ANN_Sliding_Full | 4.250 | 0.0000 | *** | 3.155 | 0.0017 | *** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | -5.755 | 0.0000 | *** | -4.132 | 0.0000 | *** | -1.665 | 0.9521 |  |

### 3.4. Chẩn đoán hiệu quả dự báo & phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 0.1959 | -0.1796 | 0.0000 | 0.0011 | 0.0020 | 0.2756 | -0.092 | -0.348 |
| ANN_No_Sentiment_Pattern | 0.1486 | 0.0464 | 0.0000 | 0.0015 | 0.0191 | 0.0415 | -0.258 | -0.341 |
| Ridge_Multivariate | 0.2120 | -0.2402 | 0.0000 | 0.0143 | 0.0331 | 0.0044 | -0.403 | -0.057 |
| AR_Lag5 | 0.1394 | 0.1076 | 0.0024 | 0.9354 | 0.8642 | 0.0081 | -0.287 | -0.499 |
| Naive_RW | 0.1397 | 0.1199 | 0.0000 | 0.0000 | 0.0000 | 0.5567 | -0.132 | -0.026 |
| Historical_Mean | 0.7669 | -3.3339 | 0.0428 | 0.0315 | 0.0935 | 0.0046 | -0.295 | -0.544 |

## 4. Kết quả kiểm định học thuật — Biến mục tiêu: Lợi suất ngành ngân hàng avg_return (T+1)

### 4.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.01460 | 0.00931 | -0.1239 | 0.7802 | 0.7564 | -0.0105 | 0.0342 |
| ANN_No_Sentiment_Pattern | 400 | 0.01446 | 0.00950 | -0.1030 | 0.8113 | 0.7494 | -0.0392 | -0.0989 |
| Ridge_Multivariate | 400 | 0.01519 | 0.00997 | -0.2174 | 0.7499 | 0.7873 | -0.0028 | -0.0483 |
| AR_Lag5 | 400 | 0.01405 | 0.00905 | -0.0411 | 0.8239 | 0.7280 | 0.0171 | -0.0567 |
| Naive_RW | 400 | 0.01930 | 0.01259 | -0.9642 | 0.7005 | 1.0000 | 0.0145 | 0.0549 |
| Historical_Mean | 400 | 0.01377 | 0.00859 | 0.0000 | 0.9332 | 0.7135 | -0.1106 | -0.1487 |

### 4.2. Độ chính xác xu hướng & Kiểm định định thời (Pesaran–Timmermann & Henriksson–Merton)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 54.25% | 69.25% | 0.6925 | 7.760 | 0.0000 | 0.3876 | 0.0000 |
| ANN_No_Sentiment_Pattern | 47.00% | 67.25% | 0.6723 | 6.916 | 0.0000 | 0.3457 | 0.0000 |
| Ridge_Multivariate | 46.50% | 68.00% | 0.6779 | 7.160 | 0.0000 | 0.3555 | 0.0000 |
| AR_Lag5 | 49.75% | 71.00% | 0.7097 | 8.406 | 0.0000 | 0.4202 | 0.0000 |
| Naive_RW | 53.50% | 52.25% | 0.3432 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 55.50% | 72.50% | 0.7249 | 9.025 | 0.0000 | 0.4511 | 0.0000 |

### 4.3. Kiểm định so sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

_(DM > 0 & p < 0.05 hoặc CW > 0 & p < 0.05 cho thấy `ANN_Sliding_Full` vượt trội hơn benchmark có ý nghĩa thống kê)_

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | -0.475 | 0.6350 |  | 0.836 | 0.4034 |  | 2.424 | 0.0077 | *** |
| Ridge_Multivariate | ANN_Sliding_Full | 1.343 | 0.1801 |  | 2.285 | 0.0229 | ** | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | -2.136 | 0.0333 | ** | -1.126 | 0.2608 |  | 1.224 | 0.1105 |  |
| Naive_RW | ANN_Sliding_Full | 4.140 | 0.0000 | *** | 6.206 | 0.0000 | *** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | -3.171 | 0.0016 | *** | -3.606 | 0.0004 | *** | -0.113 | 0.5448 |  |

### 4.4. Chẩn đoán hiệu quả dự báo & phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 0.0009 | -0.0301 | 0.0000 | 0.7791 | 0.8659 | 0.0000 | -0.677 | 7.206 |
| ANN_No_Sentiment_Pattern | 0.0010 | -0.1346 | 0.0000 | 0.6472 | 0.7082 | 0.0000 | -0.391 | 5.844 |
| Ridge_Multivariate | 0.0009 | -0.0059 | 0.0000 | 0.2261 | 0.5493 | 0.0000 | -0.373 | 6.691 |
| AR_Lag5 | 0.0008 | 0.0737 | 0.0001 | 0.3533 | 0.7353 | 0.0000 | -0.484 | 6.727 |
| Naive_RW | 0.0008 | 0.0145 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.446 | 5.843 |
| Historical_Mean | 0.0065 | -5.8933 | 0.0350 | 0.3934 | 0.7195 | 0.0000 | -0.746 | 7.653 |

## 5. Kết quả kiểm định học thuật — Biến mục tiêu: Thanh khoản ngành ngân hàng log_volume (T+1)

### 5.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.40375 | 0.30993 | 0.4032 | 0.0106 | 1.0420 | 0.6668 | 0.6758 |
| ANN_No_Sentiment_Pattern | 400 | 0.40201 | 0.30318 | 0.4083 | 0.0106 | 1.0375 | 0.6691 | 0.6911 |
| Ridge_Multivariate | 400 | 0.34653 | 0.26971 | 0.5604 | 0.0091 | 0.8943 | 0.7518 | 0.7475 |
| AR_Lag5 | 400 | 0.33637 | 0.25453 | 0.5858 | 0.0088 | 0.8681 | 0.7687 | 0.7768 |
| Naive_RW | 400 | 0.38747 | 0.27941 | 0.4504 | 0.0101 | 1.0000 | 0.7256 | 0.7390 |
| Historical_Mean | 400 | 0.52264 | 0.40486 | 0.0000 | 0.0138 | 1.3489 | 0.4240 | 0.5318 |

### 5.2. Độ chính xác xu hướng & Kiểm định định thời (Pesaran–Timmermann & Henriksson–Merton)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 100.00% | 61.00% | 0.6075 | 4.426 | 0.0000 | 0.2185 | 0.0000 |
| ANN_No_Sentiment_Pattern | 100.00% | 63.75% | 0.6361 | 5.521 | 0.0000 | 0.2739 | 0.0000 |
| Ridge_Multivariate | 100.00% | 63.75% | 0.6374 | 5.504 | 0.0000 | 0.2748 | 0.0000 |
| AR_Lag5 | 100.00% | 62.50% | 0.6245 | 5.004 | 0.0000 | 0.2494 | 0.0000 |
| Naive_RW | 100.00% | 50.50% | 0.3355 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 100.00% | 60.25% | 0.5943 | 4.213 | 0.0000 | 0.2023 | 0.0000 |

### 5.3. Kiểm định so sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

_(DM > 0 & p < 0.05 hoặc CW > 0 & p < 0.05 cho thấy `ANN_Sliding_Full` vượt trội hơn benchmark có ý nghĩa thống kê)_

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | -0.214 | 0.8307 |  | -0.950 | 0.3429 |  | 4.314 | 0.0000 | *** |
| Ridge_Multivariate | ANN_Sliding_Full | -4.000 | 0.0001 | *** | -3.770 | 0.0002 | *** | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | -3.913 | 0.0001 | *** | -4.823 | 0.0000 | *** | 1.051 | 0.1466 |  |
| Naive_RW | ANN_Sliding_Full | -0.544 | 0.5869 |  | -2.030 | 0.0430 | ** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | 5.972 | 0.0000 | *** | 6.470 | 0.0000 | *** | 8.935 | 0.0000 | *** |

### 5.4. Chẩn đoán hiệu quả dự báo & phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | -0.5610 | 1.0351 | 0.0000 | 0.0000 | 0.0000 | 0.0004 | 0.377 | 0.612 |
| ANN_No_Sentiment_Pattern | -0.0608 | 1.0086 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.489 | 1.008 |
| Ridge_Multivariate | 0.0199 | 1.0008 | 0.1315 | 0.1968 | 0.0055 | 0.0000 | 0.356 | 1.928 |
| AR_Lag5 | 0.1149 | 0.9959 | 0.0948 | 0.7387 | 0.4405 | 0.0000 | -0.281 | 5.532 |
| Naive_RW | 5.2497 | 0.7251 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.275 | 8.583 |
| Historical_Mean | -4.1838 | 1.2332 | 0.0000 | 0.0000 | 0.0000 | 0.0139 | 0.354 | 0.113 |

## 6. Phân tích mẫu hình cảm xúc 1 tuần (Weekly Motif Reactions — OOS)

| motif | count | share | actual_next_S_t | pred_next_S_t | actual_next_ret_bps | pred_next_ret_bps | actual_next_dliq | pred_next_dliq | ret_hit_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Choppy_Oscillation | 105 | 26.25% | 0.1369 | 0.2218 | -10.76 | 5.34 | -0.0215 | -0.1256 | 54.29% |
| Persistent_Up | 86 | 21.50% | 0.1655 | 0.2234 | 3.48 | 16.91 | 0.0458 | -0.0838 | 53.49% |
| V_Reversal_Up | 83 | 20.75% | 0.2217 | 0.1539 | 40.06 | 23.93 | -0.0181 | -0.0921 | 60.24% |
| Inverted_V_Fade | 77 | 19.25% | 0.1846 | 0.2254 | -1.68 | 11.96 | -0.0131 | -0.1298 | 50.65% |
| Persistent_Down | 47 | 11.75% | 0.0398 | 0.2127 | 19.71 | 2.21 | 0.0453 | -0.0591 | 51.06% |
| Flat_Neutral | 2 | 0.50% | 0.1643 | 0.2515 | 77.22 | 69.14 | -0.3326 | -0.3266 | 50.00% |

## 7. Ma trận độ nhạy phản ứng ANN (Top 15 đặc trưng theo |∂ŷ/∂x|)

| feature | group | signed_grad_S_t | signed_grad_avg_return | signed_grad_log_volume | total_abs_grad |
| --- | --- | --- | --- | --- | --- |
| liq_lag1 | Market_Liquidity_Return | 0.0742 | -0.0216 | 0.1884 | 0.3514 |
| liq_lag0 | Market_Liquidity_Return | -0.0010 | -0.0282 | 0.2047 | 0.3346 |
| ret_lag1 | Market_Liquidity_Return | 0.0775 | 0.0228 | 0.0334 | 0.2717 |
| react_S_x_liq_shock | Sentiment_Market_Reaction | -0.0808 | -0.0200 | -0.0204 | 0.2661 |
| liq_lag4 | Market_Liquidity_Return | -0.0705 | -0.0021 | 0.0878 | 0.2614 |
| range_week_mean | Market_Liquidity_Return | -0.0464 | 0.0174 | -0.0702 | 0.2273 |
| ret_week_pos_ratio | Market_Liquidity_Return | -0.0854 | -0.0350 | 0.0392 | 0.2260 |
| liq_shock_week | Market_Liquidity_Return | 0.0103 | -0.0183 | -0.0004 | 0.2241 |
| liq_lag2 | Market_Liquidity_Return | 0.0414 | 0.0313 | 0.0799 | 0.2229 |
| dow_fri | Market_Liquidity_Return | -0.0813 | -0.0553 | -0.0353 | 0.2226 |
| react_S_x_ret | Sentiment_Market_Reaction | 0.0334 | 0.0477 | 0.0615 | 0.2217 |
| react_dS_x_dliq | Sentiment_Market_Reaction | 0.0727 | 0.0160 | -0.0061 | 0.2170 |
| ret_lag4 | Market_Liquidity_Return | -0.0310 | 0.0499 | 0.0054 | 0.2157 |
| ret_week_std | Market_Liquidity_Return | -0.0152 | 0.0427 | -0.0604 | 0.2116 |
| ret_lag2 | Market_Liquidity_Return | -0.0173 | -0.0230 | 0.0129 | 0.2016 |

## 8. Đánh giá giá trị kinh tế (Economic Backtest — Phí giao dịch 15.0 bps/chiều)

| strategy | cum_return | ann_return | ann_vol | sharpe | sortino | max_drawdown | calmar | win_rate | profit_factor | avg_daily_turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN Long-Short (net phí) | -38.59% | -26.45% | 22.02% | -1.283 | -1.506 | -45.35% | -0.583 | 44.00% | 0.773 | 0.943 |
| ANN Long-Only (net phí) | -7.29% | -4.66% | 16.92% | -0.196 | -0.212 | -19.08% | -0.244 | 53.36% | 1.084 | 0.472 |
| Buy & Hold Ngân hàng | 35.66% | 21.18% | 21.83% | 0.990 | 1.127 | -18.06% | 1.173 | 55.50% | 1.221 | 0.003 |

## 9. Độ ổn định Out-of-Sample theo từng năm

| year | n_days | rmse_S_t | hit_dS_t | rmse_return | hit_return | rmse_log_vol |
| --- | --- | --- | --- | --- | --- | --- |
| 2024.0000 | 141.0000 | 0.4107 | 71.63% | 0.00884 | 59.57% | 0.3309 |
| 2025.0000 | 210.0000 | 0.5127 | 65.24% | 0.01683 | 52.38% | 0.4520 |
| 2026.0000 | 49.0000 | 0.4476 | 65.31% | 0.01731 | 46.94% | 0.3741 |

## 10. Danh sách biểu đồ trực quan đã xuất

- `01_oos_forecast_trajectories.png`
- `02_model_benchmark_comparison.png`
- `03_rolling_window_performance.png`
- `04_sentiment_motif_reactions.png`
- `05_ann_reaction_sensitivity.png`
- `06_economic_backtest_equity.png`