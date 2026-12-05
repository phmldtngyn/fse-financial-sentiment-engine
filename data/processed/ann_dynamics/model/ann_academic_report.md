# Báo cáo Kiểm định Học thuật — ANN Sliding-Window Sentiment Dynamics v4 (MODEL)

- **Thời điểm chạy:** `2026-12-05 17:21:20`
- **Tệp dữ liệu nguồn:** `D:\NCKH-FINTECH\FSE\fse_sentiment_index\s_t_daily_model_vs_gemini.csv` (`N = 1996` phiên, `2016-04-22` → `2026-04-14`)
- **Cơ chế trượt thời gian:** `sliding` | `train_window = 500` | `step_size = 15` | `OOS = 400` phiên (`2024-05-07` → `2026-04-14`)
- **Kiến trúc ANN v4 (`torch`):** Volatility-Regime Gated + Residual-AR + **1-Step Net-of-Cost Head (`tc=15 bps`)** + **CQR Quantile VaR 10%** (`n_ensemble=3`, `conformal_cqr=True`)

## 1. Dự báo sống cho ngày giao dịch kế tiếp (T+1)

- **Ngày quan sát gần nhất (`T`):** `2026-04-14` | **Mẫu hình 1 tuần:** `Choppy_Oscillation`
- **Dự báo `S_{T+1}`:** `+0.1830` | **Thanh khoản `log_volume_{T+1}`:** `19.3369`
- **Dự báo lợi suất `avg_return_{T+1}`:** `+0.1326%` | **Khoảng CQR 80% `[q10, q50, q90]`:** `[-1.07%, +0.45%, +2.32%]`
- **Tỷ trọng tối ưu 1-Step Net-of-Cost `w_{T+1}`:** `69.3%`

## 2. Chẩn đoán kinh tế lượng chuỗi gốc (ADF & Granger Causality)

| series | adf_stat | best_lag | stationary_verdict |
| --- | --- | --- | --- |
| S_t | -41.6554 | 0 | Stationary (p < 0.01) |
| avg_return | -44.2738 | 0 | Stationary (p < 0.01) |
| log_volume | -3.2430 | 4 | Stationary (p < 0.05) |

| direction | best_lag | f_stat | p_value | sig |
| --- | --- | --- | --- | --- |
| S_t -> avg_return | 1 | 1.7952 | 0.1804 |  |
| S_t -> log_volume | 1 | 4.7671 | 0.0291 | ** |
| avg_return -> S_t | 2 | 5.1963 | 0.0056 | *** |
| log_volume -> S_t | 1 | 5.3135 | 0.0213 | ** |
| log_volume -> avg_return | 2 | 1.9724 | 0.1394 |  |
| avg_return -> log_volume | 5 | 12.3496 | 0.0000 | *** |

## 3. Kiểm định học thuật — Biến mục tiêu: Chỉ số cảm xúc S_t (T+1)

### 3.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.40943 | 0.33158 | -0.0136 | 0.7170 | 0.7558 | -0.0681 | -0.0684 |
| ANN_No_Sentiment_Pattern | 400 | 0.40916 | 0.33210 | -0.0123 | 0.7074 | 0.7553 | -0.0736 | -0.1043 |
| Ridge_Multivariate | 400 | 0.42188 | 0.33504 | -0.0762 | 0.6924 | 0.7788 | -0.0292 | -0.0042 |
| AR_Lag5 | 400 | 0.40752 | 0.32742 | -0.0042 | 0.7005 | 0.7523 | 0.0248 | 0.0430 |
| Naive_RW | 400 | 0.54173 | 0.41997 | -0.7746 | 0.6308 | 1.0000 | 0.1012 | 0.1027 |
| Historical_Mean | 400 | 0.40667 | 0.32852 | 0.0000 | 0.7156 | 0.7507 | -0.0294 | -0.0385 |

### 3.2. Độ chính xác xu hướng & Kiểm định định thời (PT 1992 & HM 1981)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 81.75% | 69.25% | 0.6915 | 8.205 | 0.0000 | 0.4164 | 0.0000 |
| ANN_No_Sentiment_Pattern | 81.25% | 69.50% | 0.6937 | 8.239 | 0.0000 | 0.4186 | 0.0000 |
| Ridge_Multivariate | 75.75% | 71.25% | 0.7110 | 8.887 | 0.0000 | 0.4519 | 0.0000 |
| AR_Lag5 | 81.50% | 70.00% | 0.6991 | 8.536 | 0.0000 | 0.4330 | 0.0000 |
| Naive_RW | 73.50% | 59.75% | 0.3740 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 81.75% | 69.25% | 0.6913 | 8.159 | 0.0000 | 0.4144 | 0.0000 |

### 3.3. So sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | -0.181 | 0.8561 |  | 0.328 | 0.7435 |  | 0.782 | 0.2170 |  |
| Ridge_Multivariate | ANN_Sliding_Full | 2.206 | 0.0279 | ** | 0.732 | 0.4646 |  | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | -0.597 | 0.5510 |  | -1.411 | 0.1589 |  | 0.792 | 0.2143 |  |
| Naive_RW | ANN_Sliding_Full | 6.840 | 0.0000 | *** | 5.604 | 0.0000 | *** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | -1.713 | 0.0875 | * | -2.130 | 0.0338 | ** | -1.132 | 0.8713 |  |

### 3.4. Model Confidence Set (MCS — Hansen, Lunde & Nason, 2011)

| model | mean_loss | mcs_pvalue | in_mcs_90 | in_mcs_95 |
| --- | --- | --- | --- | --- |
| Historical_Mean | 0.165377 | 1.0000 | Yes | Yes |
| AR_Lag5 | 0.166070 | 0.7937 | Yes | Yes |
| ANN_No_Sentiment_Pattern | 0.167411 | 0.4925 | Yes | Yes |
| ANN_Sliding_Full | 0.167630 | 0.4012 | Yes | Yes |
| Ridge_Multivariate | 0.177983 | 0.0125 | No | No |
| Naive_RW | 0.293470 | 0.0000 | No | No |

### 3.5. Chẩn đoán phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 0.2308 | -0.6326 | 0.0020 | 0.0686 | 0.0851 | 0.0080 | -0.311 | -0.439 |
| ANN_No_Sentiment_Pattern | 0.2482 | -0.7178 | 0.0022 | 0.0376 | 0.0608 | 0.0096 | -0.291 | -0.467 |
| Ridge_Multivariate | 0.1607 | -0.1069 | 0.0000 | 0.7386 | 0.5622 | 0.0417 | -0.291 | -0.204 |
| AR_Lag5 | 0.1238 | 0.1572 | 0.0284 | 0.9006 | 0.8001 | 0.0144 | -0.302 | -0.379 |
| Naive_RW | 0.1308 | 0.1012 | 0.0000 | 0.0000 | 0.0000 | 0.8241 | 0.062 | -0.089 |
| Historical_Mean | 0.1916 | -0.3427 | 0.0622 | 0.0516 | 0.0774 | 0.0057 | -0.336 | -0.411 |

## 4. Kiểm định học thuật — Biến mục tiêu: Lợi suất ngành ngân hàng avg_return (T+1)

### 4.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.01381 | 0.00864 | -0.0089 | 0.9113 | 0.7157 | -0.0246 | -0.0051 |
| ANN_No_Sentiment_Pattern | 400 | 0.01381 | 0.00863 | -0.0091 | 0.9343 | 0.7158 | -0.0802 | -0.0625 |
| Ridge_Multivariate | 400 | 0.01426 | 0.00944 | -0.0754 | 0.7864 | 0.7390 | 0.0301 | -0.0115 |
| AR_Lag5 | 400 | 0.01393 | 0.00896 | -0.0265 | 0.8630 | 0.7220 | -0.0017 | -0.0169 |
| Naive_RW | 400 | 0.01930 | 0.01259 | -0.9694 | 0.7005 | 1.0000 | 0.0145 | 0.0549 |
| Historical_Mean | 400 | 0.01375 | 0.00859 | 0.0000 | 0.9456 | 0.7126 | -0.0241 | -0.0486 |

### 4.2. Độ chính xác xu hướng & Kiểm định định thời (PT 1992 & HM 1981)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 55.00% | 73.00% | 0.7298 | 9.208 | 0.0000 | 0.4603 | 0.0000 |
| ANN_No_Sentiment_Pattern | 54.50% | 72.75% | 0.7267 | 9.083 | 0.0000 | 0.4532 | 0.0000 |
| Ridge_Multivariate | 49.75% | 68.75% | 0.6871 | 7.493 | 0.0000 | 0.3744 | 0.0000 |
| AR_Lag5 | 50.50% | 69.25% | 0.6921 | 7.694 | 0.0000 | 0.3844 | 0.0000 |
| Naive_RW | 53.50% | 52.25% | 0.3432 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 55.50% | 73.25% | 0.7319 | 9.288 | 0.0000 | 0.4637 | 0.0000 |

### 4.3. So sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | 0.028 | 0.9777 |  | -0.182 | 0.8557 |  | 0.719 | 0.2361 |  |
| Ridge_Multivariate | ANN_Sliding_Full | 2.290 | 0.0225 | ** | 4.585 | 0.0000 | *** | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | 1.188 | 0.2357 |  | 2.942 | 0.0034 | *** | 2.855 | 0.0022 | *** |
| Naive_RW | ANN_Sliding_Full | 4.702 | 0.0000 | *** | 7.928 | 0.0000 | *** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | -1.034 | 0.3019 |  | -0.839 | 0.4017 |  | -0.311 | 0.6222 |  |

### 4.4. Model Confidence Set (MCS — Hansen, Lunde & Nason, 2011)

| model | mean_loss | mcs_pvalue | in_mcs_90 | in_mcs_95 |
| --- | --- | --- | --- | --- |
| Historical_Mean | 0.000189 | 1.0000 | Yes | Yes |
| ANN_Sliding_Full | 0.000191 | 0.6987 | Yes | Yes |
| ANN_No_Sentiment_Pattern | 0.000191 | 0.6987 | Yes | Yes |
| AR_Lag5 | 0.000194 | 0.2625 | Yes | Yes |
| Ridge_Multivariate | 0.000203 | 0.0238 | No | No |
| Naive_RW | 0.000372 | 0.0000 | No | No |

### 4.5. Chẩn đoán phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 0.0011 | -0.2994 | 0.1048 | 0.2732 | 0.6372 | 0.0000 | -0.759 | 7.659 |
| ANN_No_Sentiment_Pattern | 0.0020 | -1.5487 | 0.0309 | 0.3152 | 0.6667 | 0.0000 | -0.725 | 7.595 |
| Ridge_Multivariate | 0.0008 | 0.0972 | 0.0000 | 0.3224 | 0.4493 | 0.0000 | -0.916 | 5.793 |
| AR_Lag5 | 0.0009 | -0.0104 | 0.0037 | 0.5440 | 0.7451 | 0.0000 | -0.690 | 7.256 |
| Naive_RW | 0.0008 | 0.0145 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.446 | 5.843 |
| Historical_Mean | 0.0015 | -0.9825 | 0.6081 | 0.3364 | 0.6850 | 0.0000 | -0.788 | 7.751 |

## 5. Kiểm định học thuật — Biến mục tiêu: Thanh khoản ngành ngân hàng log_volume (T+1)

### 5.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.34263 | 0.25362 | 0.6649 | 0.0090 | 0.8843 | 0.7598 | 0.7703 |
| ANN_No_Sentiment_Pattern | 400 | 0.33887 | 0.24902 | 0.6722 | 0.0089 | 0.8746 | 0.7652 | 0.7809 |
| Ridge_Multivariate | 400 | 0.33713 | 0.25486 | 0.6756 | 0.0088 | 0.8701 | 0.7657 | 0.7687 |
| AR_Lag5 | 400 | 0.33841 | 0.25199 | 0.6731 | 0.0089 | 0.8734 | 0.7707 | 0.7777 |
| Naive_RW | 400 | 0.38747 | 0.27941 | 0.5714 | 0.0101 | 1.0000 | 0.7256 | 0.7390 |
| Historical_Mean | 400 | 0.59186 | 0.46191 | 0.0000 | 0.0156 | 1.5275 | 0.4929 | 0.5456 |

### 5.2. Độ chính xác xu hướng & Kiểm định định thời (PT 1992 & HM 1981)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 100.00% | 63.75% | 0.6373 | 5.527 | 0.0000 | 0.2756 | 0.0000 |
| ANN_No_Sentiment_Pattern | 100.00% | 64.75% | 0.6471 | 5.939 | 0.0000 | 0.2958 | 0.0000 |
| Ridge_Multivariate | 100.00% | 63.75% | 0.6368 | 5.551 | 0.0000 | 0.2760 | 0.0000 |
| AR_Lag5 | 100.00% | 64.25% | 0.6391 | 5.770 | 0.0000 | 0.2832 | 0.0000 |
| Naive_RW | 100.00% | 50.50% | 0.3355 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 100.00% | 59.00% | 0.5565 | 4.154 | 0.0000 | 0.1746 | 0.0000 |

### 5.3. So sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | -1.086 | 0.2780 |  | -1.478 | 0.1403 |  | 0.727 | 0.2337 |  |
| Ridge_Multivariate | ANN_Sliding_Full | -0.553 | 0.5804 |  | 0.271 | 0.7868 |  | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | -0.384 | 0.7015 |  | -0.287 | 0.7740 |  | 2.137 | 0.0163 | ** |
| Naive_RW | ANN_Sliding_Full | 3.337 | 0.0009 | *** | 3.525 | 0.0005 | *** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | 6.933 | 0.0000 | *** | 8.803 | 0.0000 | *** | 9.051 | 0.0000 | *** |

### 5.4. Model Confidence Set (MCS — Hansen, Lunde & Nason, 2011)

| model | mean_loss | mcs_pvalue | in_mcs_90 | in_mcs_95 |
| --- | --- | --- | --- | --- |
| Ridge_Multivariate | 0.113654 | 1.0000 | Yes | Yes |
| ANN_No_Sentiment_Pattern | 0.114831 | 0.9838 | Yes | Yes |
| AR_Lag5 | 0.114524 | 0.9838 | Yes | Yes |
| ANN_Sliding_Full | 0.117393 | 0.7400 | Yes | Yes |
| Naive_RW | 0.150132 | 0.0262 | No | No |
| Historical_Mean | 0.350299 | 0.0000 | No | No |

### 5.5. Chẩn đoán phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 1.8308 | 0.9045 | 0.0427 | 0.0027 | 0.0036 | 0.0000 | 0.404 | 7.056 |
| ANN_No_Sentiment_Pattern | 1.5717 | 0.9185 | 0.0697 | 0.0084 | 0.0067 | 0.0000 | 0.517 | 7.193 |
| Ridge_Multivariate | 0.9996 | 0.9481 | 0.3764 | 0.5327 | 0.2299 | 0.0000 | 0.612 | 3.636 |
| AR_Lag5 | 0.4915 | 0.9773 | 0.0019 | 0.7568 | 0.3694 | 0.0000 | -0.309 | 6.596 |
| Naive_RW | 5.2497 | 0.7251 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.275 | 8.583 |
| Historical_Mean | -12.2064 | 1.6713 | 0.0000 | 0.0000 | 0.0000 | 0.0355 | 0.308 | 0.142 |

## 6. Kiểm định Dự báo Phân vị Hiệu chỉnh CQR & VaR 10% (Kupiec 1995 & Christoffersen 1998)

| model | pinball_q10 | pinball_q50 | pinball_q90 | mean_pinball | pi80_coverage | winkler_score_80 | breach_count | breach_rate | kupiec_lr | kupiec_p | christoffersen_ind_p | christoffersen_cc_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_v4_CQR_Quantile | 0.00274 | 0.00446 | 0.00238 | 0.00319 | 82.75% | 0.05123 | 37 | 9.25% | 0.256 | 0.6130 | 0.1581 | 0.3249 |
| Empirical_Rolling_Quantile | 0.00264 | 0.00429 | 0.00241 | 0.00311 | 80.75% | 0.05053 | 37 | 9.25% | 0.256 | 0.6130 | 0.0554 | 0.1404 |

## 7. Phân tích mẫu hình cảm xúc 1 tuần (Weekly Motif Reactions — OOS)

| motif | count | share | actual_next_S_t | pred_next_S_t | actual_next_ret_bps | pred_next_ret_bps | actual_next_dliq | pred_next_dliq | ret_hit_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Choppy_Oscillation | 188 | 47.00% | 0.1349 | 0.1277 | 9.19 | 6.77 | 0.0008 | 0.0086 | 56.38% |
| V_Reversal_Up | 78 | 19.50% | 0.1545 | 0.1442 | 1.58 | 7.75 | 0.0205 | -0.0151 | 50.00% |
| Inverted_V_Fade | 73 | 18.25% | 0.1667 | 0.1457 | 10.69 | 11.07 | 0.0395 | -0.0181 | 54.79% |
| Persistent_Up | 30 | 7.50% | 0.1346 | 0.1548 | 6.17 | 11.49 | -0.0702 | -0.0277 | 56.67% |
| Persistent_Down | 29 | 7.25% | 0.1283 | 0.1040 | 22.96 | 7.34 | -0.0613 | -0.0625 | 58.62% |
| Flat_Neutral | 2 | 0.50% | 0.4375 | 0.1703 | -18.62 | 5.85 | -0.0588 | 0.2025 | 50.00% |

## 8. Ma trận độ nhạy phản ứng ANN v4 (Top 15 đặc trưng theo |∂ŷ/∂x|)

| feature | group | signed_grad_S_t | signed_grad_avg_return | signed_grad_log_volume | total_abs_grad |
| --- | --- | --- | --- | --- | --- |
| dliq_lag0 | Market_Liquidity_Return | -0.0756 | 0.0571 | -0.2251 | 0.3753 |
| liq_shock_week | Market_Liquidity_Return | -0.1039 | -0.0356 | -0.1285 | 0.2998 |
| ret_20d_vol | Market_Liquidity_Return | -0.1039 | 0.0240 | -0.0783 | 0.2699 |
| range_ratio_20d | Market_Liquidity_Return | 0.0183 | -0.0443 | -0.1730 | 0.2644 |
| react_S_x_ret | Sentiment_Market_Reaction | -0.0181 | 0.1221 | 0.0728 | 0.2419 |
| liq_zscore_20d | Market_Liquidity_Return | 0.0209 | 0.0547 | -0.1428 | 0.2340 |
| S_week_slope | Sentiment_1W_Pattern | -0.0009 | 0.0832 | -0.0215 | 0.2291 |
| S_lag4 | Sentiment_1W_Pattern | 0.0556 | 0.0148 | -0.0325 | 0.2235 |
| dS_lag2 | Sentiment_1W_Pattern | 0.0552 | 0.0920 | -0.0008 | 0.2225 |
| react_S_x_liq_shock | Sentiment_Market_Reaction | 0.0861 | -0.0508 | 0.0140 | 0.2205 |
| S_week_mean | Sentiment_1W_Pattern | -0.0067 | 0.0608 | -0.0683 | 0.2147 |
| S_lag0 | Sentiment_1W_Pattern | 0.0581 | 0.0280 | 0.0859 | 0.2107 |
| liq_week_slope | Market_Liquidity_Return | 0.0273 | -0.0187 | -0.1009 | 0.2085 |
| dS_lag3 | Sentiment_1W_Pattern | 0.0528 | -0.0167 | 0.0584 | 0.2020 |
| S_lag1 | Sentiment_1W_Pattern | 0.0931 | -0.0792 | 0.0009 | 0.2010 |

## 9. Đánh giá Giá trị Kinh tế v4: 1-Step Net-of-Cost vs 2-Step & Deflated Sharpe Ratio (Phí 15.0 bps/chiều)

| strategy | cum_return | ann_return | ann_vol | gross_sharpe | sharpe | dsr_prob | sortino | max_drawdown | calmar | win_rate | profit_factor | avg_daily_turnover | ann_fee_drag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN v4 1-Step Net-of-Cost (AFA/JoF) | 22.27% | 13.50% | 14.24% | 0.978 | 0.961 | 0.561 | 1.091 | -12.20% | 1.106 | 55.50% | 1.213 | 0.0066 | 0.25% |
| ANN v4 1-Step + CQR Tail Guard | 19.71% | 12.00% | 12.79% | 1.143 | 0.950 | 0.556 | 1.099 | -11.08% | 1.083 | 54.50% | 1.214 | 0.0645 | 2.44% |
| ANN 2-Step Predict-then-Trade | 19.77% | 12.04% | 21.12% | 0.956 | 0.644 | 0.406 | 0.730 | -18.29% | 0.658 | 55.06% | 1.187 | 0.1725 | 6.52% |
| Buy & Hold Ngân hàng | 35.66% | 21.18% | 21.83% | 0.994 | 0.990 | 0.887 | 1.127 | -18.06% | 1.173 | 55.50% | 1.221 | 0.0025 | 0.09% |

### 9.1. Độ nhạy theo chi phí giao dịch (Limits to Arbitrage: 0 → 25 bps/chiều)

| tc_bps_per_side | sharpe_1step_netofcost | sharpe_1step_tailguard | sharpe_2step_raw | sharpe_buy_and_hold | ann_ret_1step |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 0.978 | 1.143 | 0.956 | 0.994 | 13.79% |
| 5.0 | 0.973 | 1.079 | 0.852 | 0.993 | 13.69% |
| 10.0 | 0.967 | 1.015 | 0.748 | 0.991 | 13.60% |
| 15.0 | 0.961 | 0.950 | 0.644 | 0.990 | 13.50% |
| 25.0 | 0.949 | 0.822 | 0.437 | 0.987 | 13.31% |

## 10. Kiểm định Đứt gãy Cấu trúc (Pre/Post Shock) & Độ ổn định từng năm

| regime | n_days | rmse_S_t | rmse_return | hit_return_level | rmse_log_vol | net_sharpe_1step | net_sharpe_bh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pre-Break (< 2025-04-01) | 191 | 0.3865 | 0.00814 | 54.97% | 0.3009 | 0.891 | 0.907 |
| Post-Break (>= 2025-04-01) | 209 | 0.4293 | 0.01745 | 55.02% | 0.3767 | 1.063 | 1.106 |

| year | n_days | rmse_S_t | hit_dS_t | rmse_return | hit_return | rmse_log_vol |
| --- | --- | --- | --- | --- | --- | --- |
| 2024 | 141 | 0.4027 | 70.21% | 0.00870 | 56.03% | 0.3284 |
| 2025 | 210 | 0.4281 | 70.48% | 0.01592 | 57.62% | 0.3643 |
| 2026 | 49 | 0.3408 | 61.22% | 0.01589 | 40.82% | 0.2815 |

## 11. Phân hóa Hành vi: Ngân hàng Quốc doanh (Big 4) vs TMCP Tư nhân

- **Giai đoạn khớp dữ liệu:** `2022-01-12 -> 2026-04-13` (`N = 855` phiên)
- **Granger `S_t → Quốc doanh`:** lag `1`, F = `0.633`, p = `0.4264` ``
- **Granger `S_t → TMCP Tư nhân`:** lag `1`, F = `0.729`, p = `0.3935` ``

| motif | count | state_next_ret_bps | private_next_ret_bps | spread_priv_minus_state_bps | spread_tstat | spread_pvalue | sig |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Choppy_Oscillation | 358 | 4.28 | -3.66 | -7.94 | -1.386 | 0.1665 |  |
| V_Reversal_Up | 184 | 7.54 | 3.16 | -4.38 | -0.481 | 0.6310 |  |
| Inverted_V_Fade | 174 | 9.77 | 5.41 | -4.37 | -0.426 | 0.6708 |  |
| Persistent_Up | 71 | 0.00 | -12.47 | -12.47 | -0.998 | 0.3220 |  |
| Persistent_Down | 66 | -19.37 | -5.19 | 14.18 | 1.410 | 0.1633 |  |

## 12. Danh sách 7 biểu đồ trực quan đã xuất

- `01_oos_forecast_trajectories.png`
- `02_model_benchmark_comparison.png`
- `03_rolling_window_performance.png`
- `04_sentiment_motif_reactions.png`
- `05_ann_reaction_sensitivity.png`
- `06_economic_backtest_equity.png`
- `07_quantile_tail_risk_var.png`