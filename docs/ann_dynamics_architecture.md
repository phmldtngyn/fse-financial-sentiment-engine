# Kiến trúc Module ANN Sliding-Window: Mẫu hình Cảm xúc 1 Tuần & Động lực Phản ứng Ngành Ngân hàng

Tài liệu này mô tả thiết kế toán học, quy trình huấn luyện trượt theo thời gian (Sliding Window) không rò rỉ dữ liệu, và bộ kiểm định học thuật của module bổ sung `scripts/10_ann_sentiment_dynamics.py`.

## 1. Mục tiêu mô hình hóa

Khác với phân tích tương quan tĩnh (`S_t` với `avg_return`, `log_volume` cùng kỳ), module này mô hình hóa **động lực thời gian phi tuyến**:

1. **Quan sát mẫu hình cảm xúc ~1 tuần (`W_p = 5` phiên giao dịch):** Trích xuất quỹ đạo tăng/giảm của `S_t` gồm chuỗi trễ $S_{t}, \dots, S_{t-W_p+1}$, sai phân ngày $\Delta S_{t-k}$, dấu tăng/giảm rời rạc, chuỗi phiên tăng/giảm liên tiếp (streak), độ dốc xu hướng tuyến tính (slope), gia tốc $\Delta^2 S_t$, độ biến động tuần và nhãn mẫu hình tuần (*Persistent Up*, *Persistent Down*, *V-Reversal Up*, *Inverted-V Fade*, *Choppy Oscillation*, *Flat Neutral*).
2. **Học quy luật phản ứng bằng Dual-Branch Coupled ANN:**
   - **Nhánh 1 (`SentimentPatternEncoder`):** Nén vector mẫu hình cảm xúc 1 tuần $x_t^{\text{sent}}$ thành biểu diễn ẩn $z_t^{\text{sent}} \in \mathbb{R}^{16}$.
   - **Nhánh 2 (`MarketReactionEncoder`):** Mã hóa trạng thái thanh khoản (`log_volume`, cú sốc thanh khoản tuần, độ dốc), lợi suất ngành ngân hàng (`avg_return`, lợi suất tích lũy tuần, biến động), biên độ dao động (`avg_range`), hiệu ứng thứ trong tuần và các số hạng tương tác trực tiếp ($S_t \times \text{liq\_shock}_t$, $|S_t| \times \text{liq\_shock}_t$, $S_t \times r_t$, $\Delta S_t \times \Delta \text{log\_vol}_t$) thành $z_t^{\text{mkt}} \in \mathbb{R}^{32}$.
   - **Cơ chế cổng tương tác (Multiplicative Reaction Gate):**
     $$z_t^{\text{react}} = z_t^{\text{sent}} \odot \sigma(W_g z_t^{\text{mkt}} + b_g)$$
     $$h_t = \text{MLP}\big([z_t^{\text{sent}},\, z_t^{\text{mkt}},\, z_t^{\text{react}}]\big)$$
   - **Đầu ra dự báo đồng thời ngày kế tiếp ($T+1$):**
     $$\hat{y}_{t+1} = \big[\hat{S}_{t+1},\; \widehat{\text{avg\_return}}_{t+1},\; \widehat{\text{log\_volume}}_{t+1}\big]$$

## 2. Cơ chế cập nhật Sliding Window (Zero Lookahead Leakage)

Tại mỗi điểm tái huấn luyện $t$:
- Tập huấn luyện chỉ sử dụng cửa sổ lịch sử liền trước $[t - W_{\text{train}},\, t)$ (hoặc $[0, t)$ ở chế độ `expanding`).
- 15% đuôi cuối theo đúng thứ tự thời gian của cửa sổ huấn luyện được tách làm tập Validation cho Early Stopping.
- `CausalScaler` (chuẩn hóa z-score) chỉ `fit` trên phần Train của cửa sổ hiện tại, tuyệt đối không tiếp cận dữ liệu tương lai.
- Hỗ trợ `warm_start=True` để kế thừa trọng số từ cửa sổ liền trước và thích nghi mượt với chuyển dịch chế độ thị trường (regime shift).

## 3. Bộ 6 mô hình đối chiếu & Kiểm định học thuật

Mỗi biến mục tiêu được đánh giá đồng thời trên cùng tập ngày Out-of-Sample (OOS) cho 6 mô hình:

| Mô hình | Mục đích đối chiếu |
|---|---|
| `ANN_Sliding_Full` | Mô hình đề xuất (Mẫu hình cảm xúc 1 tuần + Thanh khoản + Lợi suất + Cổng phản ứng) |
| `ANN_No_Sentiment_Pattern` | Kiểm chứng Ablation: loại bỏ hoàn toàn nhánh cảm xúc 1 tuần và biến tương tác |
| `Ridge_Multivariate` | Đối chiếu tuyến tính trên **cùng tập đặc trưng** để đo giá trị phi tuyến của ANN |
| `AR_Lag5` | Tự hồi quy tuyến tính `AR(5) + Day-of-Week` |
| `Naive_RW` | Random Walk $\hat{y}_{t+1} = y_t$ |
| `Historical_Mean` | Trung bình trượt của cửa sổ huấn luyện |

### Danh mục kiểm định trong báo cáo (`ann_academic_report.md`)

1. **Chẩn đoán chuỗi gốc:** Augmented Dickey–Fuller (ADF) & Nhân quả Granger song biến (lags 1–5).
2. **Độ chính xác điểm:** RMSE, MAE, MedAE, sMAPE, Out-of-Sample $R^2_{\text{OOS}}$ (Campbell & Thompson, 2008), Theil's $U_1, U_2$, Pearson $r$, Spearman $\rho$.
3. **Định hướng & Định thời:** Hit Rate (mức và sai phân $\Delta y$), F1-macro chiều biến động, **Pesaran–Timmermann (1992)**, **Henriksson–Merton (1981)**.
4. **So sánh cặp mô hình:** **Diebold–Mariano (1995)** hiệu chỉnh mẫu nhỏ **Harvey–Leybourne–Newbold (1997)** (Newey–West HAC) và **Clark–West (2007)** cho mô hình lồng nhau.
5. **Hiệu quả dự báo & Phần dư:** **Mincer–Zarnowitz (1969)** (kiểm định Wald $H_0: \alpha=0, \beta=1$), **Ljung–Box Q-test** (lags 5, 10), **Jarque–Bera** (skewness, excess kurtosis).
6. **Giải thích cơ chế phản ứng:** Ma trận độ nhạy Jacobian $\mathbb{E}[\partial \hat{y}_{t+1}/\partial x_t]$ và phân tích phản ứng theo từng mẫu hình cảm xúc 1 tuần (Weekly Motif Reactions).
7. **Giá trị kinh tế (Economic Backtest):** So sánh chiến lược Long-Short, Long-Only (trừ phí 15 bps/chiều) với Buy & Hold ngành ngân hàng (Sharpe, Sortino, Max Drawdown, Calmar, Profit Factor).
