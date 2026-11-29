# Báo cáo Kiểm định Học thuật — ANN Sliding-Window Sentiment Dynamics v4 (GEMINI)

- **Thời điểm chạy:** `2026-11-29 14:05:31`
- **Tệp dữ liệu nguồn:** `D:\NCKH-FINTECH\FSE\fse_sentiment_index\s_t_daily_model_vs_gemini.csv` (`N = 1996` phiên, `2016-04-22` → `2026-04-14`)
- **Cơ chế trượt thời gian:** `sliding` | `train_window = 500` | `step_size = 15` | `OOS = 400` phiên (`2024-05-07` → `2026-04-14`)
- **Kiến trúc ANN v4 (`torch`):** Volatility-Regime Gated + Residual-AR + **1-Step Net-of-Cost Head (`tc=15 bps`)** + **CQR Quantile VaR 10%** (`n_ensemble=3`, `conformal_cqr=True`)

## 1. Dự báo sống cho ngày giao dịch kế tiếp (T+1)

- **Ngày quan sát gần nhất (`T`):** `2026-04-14` | **Mẫu hình 1 tuần:** `Choppy_Oscillation`
- **Dự báo `S_{T+1}`:** `+0.2232` | **Thanh khoản `log_volume_{T+1}`:** `19.3406`
- **Dự báo lợi suất `avg_return_{T+1}`:** `+0.1569%` | **Khoảng CQR 80% `[q10, q50, q90]`:** `[-1.03%, +0.50%, +2.74%]`
- **Tỷ trọng tối ưu 1-Step Net-of-Cost `w_{T+1}`:** `64.8%`

## 2. Chẩn đoán kinh tế lượng chuỗi gốc (ADF & Granger Causality)

| series | adf_stat | best_lag | stationary_verdict |
| --- | --- | --- | --- |
| S_t | -18.7101 | 3 | Stationary (p < 0.01) |
| avg_return | -44.2738 | 0 | Stationary (p < 0.01) |
| log_volume | -3.2430 | 4 | Stationary (p < 0.05) |

| direction | best_lag | f_stat | p_value | sig |
| --- | --- | --- | --- | --- |
| S_t -> avg_return | 2 | 3.1466 | 0.0432 | ** |
| S_t -> log_volume | 1 | 3.4642 | 0.0629 | * |
| avg_return -> S_t | 2 | 5.6625 | 0.0035 | *** |
| log_volume -> S_t | 1 | 2.1301 | 0.1446 |  |
| log_volume -> avg_return | 2 | 1.9724 | 0.1394 |  |
| avg_return -> log_volume | 5 | 12.3496 | 0.0000 | *** |

## 3. Kiểm định học thuật — Biến mục tiêu: Chỉ số cảm xúc S_t (T+1)

### 3.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.42355 | 0.34597 | 0.0045 | 0.6945 | 0.7609 | 0.0210 | 0.0433 |
| ANN_No_Sentiment_Pattern | 400 | 0.42439 | 0.34664 | 0.0006 | 0.6871 | 0.7624 | -0.0014 | 0.0032 |
| Ridge_Multivariate | 400 | 0.42872 | 0.34852 | -0.0199 | 0.6648 | 0.7702 | 0.0659 | 0.0447 |
| AR_Lag5 | 400 | 0.42331 | 0.34768 | 0.0056 | 0.6826 | 0.7604 | 0.0622 | 0.0577 |
| Naive_RW | 400 | 0.55666 | 0.43642 | -0.7195 | 0.6209 | 1.0000 | 0.1198 | 0.1042 |
| Historical_Mean | 400 | 0.42451 | 0.34844 | 0.0000 | 0.7175 | 0.7626 | -0.0376 | -0.0516 |

### 3.2. Độ chính xác xu hướng & Kiểm định định thời (PT 1992 & HM 1981)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 72.75% | 67.25% | 0.6719 | 6.885 | 0.0000 | 0.3438 | 0.0000 |
| ANN_No_Sentiment_Pattern | 71.50% | 68.50% | 0.6846 | 7.394 | 0.0000 | 0.3694 | 0.0000 |
| Ridge_Multivariate | 69.00% | 66.50% | 0.6643 | 6.582 | 0.0000 | 0.3285 | 0.0000 |
| AR_Lag5 | 71.50% | 68.00% | 0.6799 | 7.215 | 0.0000 | 0.3606 | 0.0000 |
| Naive_RW | 64.50% | 48.00% | 0.3243 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 73.50% | 67.50% | 0.6748 | 7.007 | 0.0000 | 0.3502 | 0.0000 |

### 3.3. So sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | 0.300 | 0.7641 |  | 0.238 | 0.8117 |  | 1.676 | 0.0469 | ** |
| Ridge_Multivariate | ANN_Sliding_Full | 0.984 | 0.3257 |  | 0.528 | 0.5981 |  | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | -0.055 | 0.9558 |  | 0.410 | 0.6819 |  | 1.802 | 0.0357 | ** |
| Naive_RW | ANN_Sliding_Full | 6.615 | 0.0000 | *** | 5.382 | 0.0000 | *** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | 0.333 | 0.7395 |  | 0.893 | 0.3727 |  | 1.599 | 0.0549 | * |

### 3.4. Model Confidence Set (MCS — Hansen, Lunde & Nason, 2011)

| model | mean_loss | mcs_pvalue | in_mcs_90 | in_mcs_95 |
| --- | --- | --- | --- | --- |
| AR_Lag5 | 0.179192 | 1.0000 | Yes | Yes |
| ANN_Sliding_Full | 0.179399 | 0.9775 | Yes | Yes |
| ANN_No_Sentiment_Pattern | 0.180105 | 0.9775 | Yes | Yes |
| Historical_Mean | 0.180210 | 0.9775 | Yes | Yes |
| Ridge_Multivariate | 0.183803 | 0.5813 | Yes | Yes |
| Naive_RW | 0.309875 | 0.0000 | No | No |

### 3.5. Chẩn đoán phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 0.1386 | 0.1352 | 0.0245 | 0.0740 | 0.1579 | 0.0042 | -0.305 | -0.534 |
| ANN_No_Sentiment_Pattern | 0.1601 | -0.0097 | 0.0122 | 0.0487 | 0.1349 | 0.0041 | -0.284 | -0.579 |
| Ridge_Multivariate | 0.1224 | 0.2319 | 0.0001 | 0.9434 | 0.8514 | 0.0161 | -0.268 | -0.456 |
| AR_Lag5 | 0.1136 | 0.3031 | 0.0156 | 0.9985 | 0.9317 | 0.0056 | -0.302 | -0.507 |
| Naive_RW | 0.1397 | 0.1199 | 0.0000 | 0.0000 | 0.0000 | 0.5567 | -0.132 | -0.026 |
| Historical_Mean | 0.2055 | -0.3463 | 0.0082 | 0.0068 | 0.0177 | 0.0024 | -0.331 | -0.535 |

## 4. Kiểm định học thuật — Biến mục tiêu: Lợi suất ngành ngân hàng avg_return (T+1)

### 4.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.01376 | 0.00869 | -0.0017 | 0.9024 | 0.7132 | 0.0241 | -0.0076 |
| ANN_No_Sentiment_Pattern | 400 | 0.01382 | 0.00868 | -0.0104 | 0.8951 | 0.7163 | -0.0013 | -0.0268 |
| Ridge_Multivariate | 400 | 0.01425 | 0.00939 | -0.0748 | 0.7894 | 0.7388 | 0.0281 | 0.0009 |
| AR_Lag5 | 400 | 0.01393 | 0.00896 | -0.0265 | 0.8630 | 0.7220 | -0.0017 | -0.0169 |
| Naive_RW | 400 | 0.01930 | 0.01259 | -0.9694 | 0.7005 | 1.0000 | 0.0145 | 0.0549 |
| Historical_Mean | 400 | 0.01375 | 0.00859 | 0.0000 | 0.9456 | 0.7126 | -0.0241 | -0.0486 |

### 4.2. Độ chính xác xu hướng & Kiểm định định thời (PT 1992 & HM 1981)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 56.00% | 71.25% | 0.7124 | 8.519 | 0.0000 | 0.4259 | 0.0000 |
| ANN_No_Sentiment_Pattern | 56.50% | 72.25% | 0.7217 | 8.882 | 0.0000 | 0.4432 | 0.0000 |
| Ridge_Multivariate | 51.00% | 69.25% | 0.6919 | 7.688 | 0.0000 | 0.3840 | 0.0000 |
| AR_Lag5 | 50.50% | 69.25% | 0.6921 | 7.694 | 0.0000 | 0.3844 | 0.0000 |
| Naive_RW | 53.50% | 52.25% | 0.3432 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 55.50% | 73.25% | 0.7319 | 9.288 | 0.0000 | 0.4637 | 0.0000 |

### 4.3. So sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | 0.811 | 0.4181 |  | -0.135 | 0.8929 |  | 2.058 | 0.0198 | ** |
| Ridge_Multivariate | ANN_Sliding_Full | 2.220 | 0.0270 | ** | 4.062 | 0.0001 | *** | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | 1.694 | 0.0910 | * | 2.505 | 0.0127 | ** | 3.273 | 0.0005 | *** |
| Naive_RW | ANN_Sliding_Full | 4.694 | 0.0000 | *** | 7.666 | 0.0000 | *** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | -0.243 | 0.8079 |  | -1.675 | 0.0947 | * | 0.847 | 0.1985 |  |

### 4.4. Model Confidence Set (MCS — Hansen, Lunde & Nason, 2011)

| model | mean_loss | mcs_pvalue | in_mcs_90 | in_mcs_95 |
| --- | --- | --- | --- | --- |
| Historical_Mean | 0.000189 | 1.0000 | Yes | Yes |
| ANN_Sliding_Full | 0.000189 | 0.8113 | Yes | Yes |
| ANN_No_Sentiment_Pattern | 0.000191 | 0.4188 | Yes | Yes |
| AR_Lag5 | 0.000194 | 0.2137 | Yes | Yes |
| Ridge_Multivariate | 0.000203 | 0.0537 | No | Yes |
| Naive_RW | 0.000372 | 0.0000 | No | No |

### 4.5. Chẩn đoán phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 0.0006 | 0.2703 | 0.4309 | 0.3027 | 0.6369 | 0.0000 | -0.784 | 7.655 |
| ANN_No_Sentiment_Pattern | 0.0009 | -0.0123 | 0.0868 | 0.2360 | 0.5644 | 0.0000 | -0.716 | 7.460 |
| Ridge_Multivariate | 0.0008 | 0.0917 | 0.0000 | 0.7089 | 0.7003 | 0.0000 | -0.937 | 6.705 |
| AR_Lag5 | 0.0009 | -0.0104 | 0.0037 | 0.5440 | 0.7451 | 0.0000 | -0.690 | 7.256 |
| Naive_RW | 0.0008 | 0.0145 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.446 | 5.843 |
| Historical_Mean | 0.0015 | -0.9825 | 0.6081 | 0.3364 | 0.6850 | 0.0000 | -0.788 | 7.751 |

## 5. Kiểm định học thuật — Biến mục tiêu: Thanh khoản ngành ngân hàng log_volume (T+1)

### 5.1. Độ chính xác điểm (Point Forecast Accuracy)

| model | n | rmse | mae | r2_oos | theil_u1 | theil_u2 | pearson_r | spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 400 | 0.33501 | 0.24956 | 0.6796 | 0.0088 | 0.8646 | 0.7707 | 0.7765 |
| ANN_No_Sentiment_Pattern | 400 | 0.34080 | 0.25001 | 0.6684 | 0.0089 | 0.8796 | 0.7626 | 0.7803 |
| Ridge_Multivariate | 400 | 0.32957 | 0.25083 | 0.6899 | 0.0086 | 0.8506 | 0.7776 | 0.7771 |
| AR_Lag5 | 400 | 0.33841 | 0.25199 | 0.6731 | 0.0089 | 0.8734 | 0.7707 | 0.7777 |
| Naive_RW | 400 | 0.38747 | 0.27941 | 0.5714 | 0.0101 | 1.0000 | 0.7256 | 0.7390 |
| Historical_Mean | 400 | 0.59186 | 0.46191 | 0.0000 | 0.0156 | 1.5275 | 0.4929 | 0.5456 |

### 5.2. Độ chính xác xu hướng & Kiểm định định thời (PT 1992 & HM 1981)

| model | hit_rate_level | hit_rate_delta | f1_macro_dir | pt_stat | pt_pvalue | hm_skill | hm_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 100.00% | 63.75% | 0.6375 | 5.514 | 0.0000 | 0.2753 | 0.0000 |
| ANN_No_Sentiment_Pattern | 100.00% | 65.00% | 0.6500 | 6.017 | 0.0000 | 0.3003 | 0.0000 |
| Ridge_Multivariate | 100.00% | 64.00% | 0.6399 | 5.620 | 0.0000 | 0.2804 | 0.0000 |
| AR_Lag5 | 100.00% | 64.25% | 0.6391 | 5.770 | 0.0000 | 0.2832 | 0.0000 |
| Naive_RW | 100.00% | 50.50% | 0.3355 | N/A | N/A | 0.0000 | 1.0000 |
| Historical_Mean | 100.00% | 59.00% | 0.5565 | 4.154 | 0.0000 | 0.1746 | 0.0000 |

### 5.3. So sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)

| benchmark | proposed | dm_mse_stat | dm_mse_pvalue | dm_mse_sig | dm_mae_stat | dm_mae_pvalue | dm_mae_sig | cw_stat | cw_pvalue | cw_sig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_No_Sentiment_Pattern | ANN_Sliding_Full | 0.967 | 0.3342 |  | 0.116 | 0.9074 |  | 2.418 | 0.0078 | *** |
| Ridge_Multivariate | ANN_Sliding_Full | -0.550 | 0.5824 |  | 0.291 | 0.7709 |  | N/A | N/A |  |
| AR_Lag5 | ANN_Sliding_Full | 0.395 | 0.6927 |  | 0.409 | 0.6827 |  | 3.820 | 0.0001 | *** |
| Naive_RW | ANN_Sliding_Full | 3.141 | 0.0018 | *** | 3.727 | 0.0002 | *** | N/A | N/A |  |
| Historical_Mean | ANN_Sliding_Full | 7.299 | 0.0000 | *** | 9.183 | 0.0000 | *** | 9.340 | 0.0000 | *** |

### 5.4. Model Confidence Set (MCS — Hansen, Lunde & Nason, 2011)

| model | mean_loss | mcs_pvalue | in_mcs_90 | in_mcs_95 |
| --- | --- | --- | --- | --- |
| Ridge_Multivariate | 0.108615 | 1.0000 | Yes | Yes |
| ANN_Sliding_Full | 0.112234 | 0.7975 | Yes | Yes |
| ANN_No_Sentiment_Pattern | 0.116147 | 0.7975 | Yes | Yes |
| AR_Lag5 | 0.114524 | 0.7975 | Yes | Yes |
| Naive_RW | 0.150132 | 0.0275 | No | No |
| Historical_Mean | 0.350299 | 0.0000 | No | No |

### 5.5. Chẩn đoán phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)

| model | mz_alpha | mz_beta | mz_pvalue | lb_p_lag5 | lb_p_lag10 | jb_pvalue | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_Sliding_Full | 1.1989 | 0.9383 | 0.1105 | 0.0049 | 0.0031 | 0.0000 | 0.173 | 6.280 |
| ANN_No_Sentiment_Pattern | 1.7028 | 0.9116 | 0.0459 | 0.0065 | 0.0049 | 0.0000 | 0.509 | 7.450 |
| Ridge_Multivariate | 0.4755 | 0.9762 | 0.3526 | 0.7459 | 0.3136 | 0.0000 | 0.395 | 2.939 |
| AR_Lag5 | 0.4915 | 0.9773 | 0.0019 | 0.7568 | 0.3694 | 0.0000 | -0.309 | 6.596 |
| Naive_RW | 5.2497 | 0.7251 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.275 | 8.583 |
| Historical_Mean | -12.2064 | 1.6713 | 0.0000 | 0.0000 | 0.0000 | 0.0355 | 0.308 | 0.142 |

## 6. Kiểm định Dự báo Phân vị Hiệu chỉnh CQR & VaR 10% (Kupiec 1995 & Christoffersen 1998)

| model | pinball_q10 | pinball_q50 | pinball_q90 | mean_pinball | pi80_coverage | winkler_score_80 | breach_count | breach_rate | kupiec_lr | kupiec_p | christoffersen_ind_p | christoffersen_cc_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN_v4_CQR_Quantile | 0.00270 | 0.00439 | 0.00235 | 0.00315 | 82.00% | 0.05050 | 37 | 9.25% | 0.256 | 0.6130 | 0.1581 | 0.3249 |
| Empirical_Rolling_Quantile | 0.00264 | 0.00429 | 0.00241 | 0.00311 | 80.75% | 0.05053 | 37 | 9.25% | 0.256 | 0.6130 | 0.0554 | 0.1404 |

## 7. Phân tích mẫu hình cảm xúc 1 tuần (Weekly Motif Reactions — OOS)

| motif | count | share | actual_next_S_t | pred_next_S_t | actual_next_ret_bps | pred_next_ret_bps | actual_next_dliq | pred_next_dliq | ret_hit_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Choppy_Oscillation | 105 | 26.25% | 0.1369 | 0.1502 | -10.76 | 5.92 | -0.0215 | -0.0334 | 57.14% |
| Persistent_Up | 86 | 21.50% | 0.1655 | 0.1489 | 3.48 | 7.61 | 0.0458 | -0.0148 | 58.14% |
| V_Reversal_Up | 83 | 20.75% | 0.2217 | 0.1392 | 40.06 | 7.52 | -0.0181 | -0.0069 | 56.63% |
| Inverted_V_Fade | 77 | 19.25% | 0.1846 | 0.1610 | -1.68 | 11.56 | -0.0131 | -0.0494 | 50.65% |
| Persistent_Down | 47 | 11.75% | 0.0398 | 0.1274 | 19.71 | 12.01 | 0.0453 | 0.0186 | 55.32% |
| Flat_Neutral | 2 | 0.50% | 0.1643 | 0.2197 | 77.22 | 4.27 | -0.3326 | -0.1685 | 100.00% |

## 8. Ma trận độ nhạy phản ứng ANN v4 (Top 15 đặc trưng theo |∂ŷ/∂x|)

| feature | group | signed_grad_S_t | signed_grad_avg_return | signed_grad_log_volume | total_abs_grad |
| --- | --- | --- | --- | --- | --- |
| dliq_lag0 | Market_Liquidity_Return | -0.0433 | 0.0226 | -0.2214 | 0.3415 |
| liq_zscore_20d | Market_Liquidity_Return | 0.1124 | 0.0656 | -0.1447 | 0.3313 |
| react_S_x_ret | Sentiment_Market_Reaction | -0.0824 | 0.0879 | 0.1155 | 0.3165 |
| range_ratio_20d | Market_Liquidity_Return | 0.0351 | -0.0440 | -0.1784 | 0.2853 |
| S_lag0 | Sentiment_1W_Pattern | 0.1132 | 0.0394 | 0.1010 | 0.2803 |
| liq_shock_week | Market_Liquidity_Return | -0.0617 | -0.0523 | -0.1231 | 0.2662 |
| liq_week_slope | Market_Liquidity_Return | 0.0723 | -0.0400 | -0.0969 | 0.2536 |
| dS_lag2 | Sentiment_1W_Pattern | 0.0924 | 0.0659 | -0.0484 | 0.2366 |
| ret_20d_vol | Market_Liquidity_Return | -0.0673 | 0.0251 | -0.0690 | 0.2316 |
| S_week_slope | Sentiment_1W_Pattern | 0.0322 | 0.0682 | -0.0376 | 0.2290 |
| S_week_mean | Sentiment_1W_Pattern | 0.0065 | 0.0796 | -0.0706 | 0.2281 |
| ret_20d_cum | Market_Liquidity_Return | 0.0718 | -0.0498 | -0.0733 | 0.2257 |
| react_S_x_liq_shock | Sentiment_Market_Reaction | -0.0300 | -0.0335 | -0.0685 | 0.2215 |
| S_week_net_change | Sentiment_1W_Pattern | 0.0413 | -0.0212 | -0.0468 | 0.2147 |
| range_t | Market_Liquidity_Return | -0.0600 | -0.0107 | -0.0638 | 0.2122 |

## 9. Đánh giá Giá trị Kinh tế v4: 1-Step Net-of-Cost vs 2-Step & Deflated Sharpe Ratio (Phí 15.0 bps/chiều)

| strategy | cum_return | ann_return | ann_vol | gross_sharpe | sharpe | dsr_prob | sortino | max_drawdown | calmar | win_rate | profit_factor | avg_daily_turnover | ann_fee_drag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANN v4 1-Step Net-of-Cost (AFA/JoF) | 22.47% | 13.62% | 13.71% | 1.025 | 1.000 | 0.579 | 1.140 | -11.74% | 1.160 | 55.50% | 1.220 | 0.0086 | 0.32% |
| ANN v4 1-Step + CQR Tail Guard | 17.84% | 10.89% | 12.55% | 1.079 | 0.887 | 0.525 | 0.994 | -10.07% | 1.082 | 53.00% | 1.195 | 0.0635 | 2.40% |
| ANN 2-Step Predict-then-Trade | 25.39% | 15.32% | 20.92% | 1.254 | 0.786 | 0.476 | 0.910 | -18.47% | 0.829 | 55.12% | 1.253 | 0.2575 | 9.73% |
| Buy & Hold Ngân hàng | 35.66% | 21.18% | 21.83% | 0.994 | 0.990 | 0.887 | 1.127 | -18.06% | 1.173 | 55.50% | 1.221 | 0.0025 | 0.09% |

### 9.1. Độ nhạy theo chi phí giao dịch (Limits to Arbitrage: 0 → 25 bps/chiều)

| tc_bps_per_side | sharpe_1step_netofcost | sharpe_1step_tailguard | sharpe_2step_raw | sharpe_buy_and_hold | ann_ret_1step |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 1.025 | 1.079 | 1.254 | 0.994 | 13.99% |
| 5.0 | 1.017 | 1.015 | 1.098 | 0.993 | 13.87% |
| 10.0 | 1.009 | 0.951 | 0.942 | 0.991 | 13.74% |
| 15.0 | 1.000 | 0.887 | 0.786 | 0.990 | 13.62% |
| 25.0 | 0.984 | 0.759 | 0.475 | 0.987 | 13.37% |

## 10. Kiểm định Đứt gãy Cấu trúc (Pre/Post Shock) & Độ ổn định từng năm

| regime | n_days | rmse_S_t | rmse_return | hit_return_level | rmse_log_vol | net_sharpe_1step | net_sharpe_bh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pre-Break (< 2025-04-01) | 191 | 0.3852 | 0.00821 | 54.97% | 0.2878 | 0.907 | 0.907 |
| Post-Break (>= 2025-04-01) | 209 | 0.4558 | 0.01734 | 56.94% | 0.3730 | 1.112 | 1.106 |

| year | n_days | rmse_S_t | hit_dS_t | rmse_return | hit_return | rmse_log_vol |
| --- | --- | --- | --- | --- | --- | --- |
| 2024 | 141 | 0.3929 | 69.50% | 0.00879 | 56.03% | 0.3127 |
| 2025 | 210 | 0.4470 | 67.62% | 0.01587 | 57.62% | 0.3591 |
| 2026 | 49 | 0.4051 | 59.18% | 0.01561 | 48.98% | 0.2864 |

## 11. Phân hóa Hành vi: Ngân hàng Quốc doanh (Big 4) vs TMCP Tư nhân

- **Giai đoạn khớp dữ liệu:** `2022-01-12 -> 2026-04-13` (`N = 855` phiên)
- **Granger `S_t → Quốc doanh`:** lag `5`, F = `1.743`, p = `0.1222` ``
- **Granger `S_t → TMCP Tư nhân`:** lag `2`, F = `2.383`, p = `0.0929` `*`

| motif | count | state_next_ret_bps | private_next_ret_bps | spread_priv_minus_state_bps | spread_tstat | spread_pvalue | sig |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Choppy_Oscillation | 220 | -1.30 | -12.64 | -11.34 | -1.511 | 0.1323 |  |
| V_Reversal_Up | 177 | 17.93 | 15.85 | -2.08 | -0.233 | 0.8163 |  |
| Inverted_V_Fade | 176 | -0.62 | -3.22 | -2.61 | -0.305 | 0.7608 |  |
| Persistent_Up | 159 | 0.38 | -9.67 | -10.05 | -0.994 | 0.3218 |  |
| Persistent_Down | 121 | 4.43 | 7.37 | 2.93 | 0.311 | 0.7566 |  |

## 12. Danh sách 7 biểu đồ trực quan đã xuất

- `01_oos_forecast_trajectories.png`
- `02_model_benchmark_comparison.png`
- `03_rolling_window_performance.png`
- `04_sentiment_motif_reactions.png`
- `05_ann_reaction_sensitivity.png`
- `06_economic_backtest_equity.png`
- `07_quantile_tail_risk_var.png`