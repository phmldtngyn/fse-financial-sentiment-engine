# Integration Notes — Drop vào repo gốc

## Cách merge file vào repo FSE Engine

Repo gốc có cấu trúc `src/analysis/correlation_stats.py` (script `correlation_robust.py`
import từ đó). Gói fix này bổ sung 6 module mới vào cùng thư mục `src/analysis/`.

### Bước 1: Copy module vào `src/analysis/`

```bash
cp fse-fix-pack/src/analysis/__init__.py        src/analysis/__init__.py.bak  # backup nếu đã có
cp fse-fix-pack/src/analysis/bootstrap.py       src/analysis/
cp fse-fix-pack/src/analysis/breaks.py          src/analysis/
cp fse-fix-pack/src/analysis/causality.py       src/analysis/
cp fse-fix-pack/src/analysis/irf.py             src/analysis/
cp fse-fix-pack/src/analysis/garch_x.py         src/analysis/
cp fse-fix-pack/src/analysis/partial_corr.py    src/analysis/
```

**Nếu `src/analysis/__init__.py` đã có:** merge nội dung bằng tay, giữ export cũ +
thêm 6 module mới. File `__init__.py` của fix pack chỉ re-export 6 module mới.

### Bước 2: Copy 9 script vào `scripts/`

```bash
cp fse-fix-pack/scripts/01_evaluate_model.py        scripts/
cp fse-fix-pack/scripts/02_compare_sentiments.py    scripts/
cp fse-fix-pack/scripts/03_robustness_battery.py    scripts/
cp fse-fix-pack/scripts/04_granger_causality.py     scripts/
cp fse-fix-pack/scripts/05_var_irf.py               scripts/
cp fse-fix-pack/scripts/06_egarch_x.py              scripts/
cp fse-fix-pack/scripts/07_partial_correlation.py   scripts/
cp fse-fix-pack/scripts/08_event_study.py           scripts/
cp fse-fix-pack/scripts/09_forecast_comparison.py   scripts/
```

**Lưu ý về cách chạy:** vì tên file bắt đầu bằng số, KHÔNG chạy được bằng
`python -m scripts.01_evaluate_model` (module name không thể bắt đầu bằng số).
Phải chạy bằng path:

```bash
python scripts/01_evaluate_model.py --test data/processed/test_3class.parquet
```

Toàn bộ script đã có `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`
đảm bảo `from src.analysis.X import Y` hoạt động khi chạy theo path.

### Bước 3: Copy config

```bash
cp fse-fix-pack/config/macro_controls.yaml   config/
cp fse-fix-pack/config/events.yaml           config/
```

Nếu repo đã có thư mục `config/`, chỉ merge 2 file YAML này vào.

### Bước 4: Copy tài liệu

```bash
cp fse-fix-pack/docs/depth_extensions.md     docs/
```

### Bước 5: Update `requirements-*.txt`

Thêm các package trong `requirements-additional.txt` vào `requirements-api.txt`
(hoặc tạo `requirements-analysis.txt` mới nếu muốn tách biệt).

```bash
cat fse-fix-pack/requirements-additional.txt >> requirements-api.txt
pip install -r requirements-api.txt
```

## Input cần chuẩn bị trước khi chạy

| Script | Input cần có | Nguồn |
|---|---|---|
| 01 | `data/processed/test_3class.parquet` | do `scripts/prepare_3class_dataset.py` tạo |
| 02 | `data/processed/news_with_probs.parquet` | **CHƯA CÓ** — chạy `scripts/00a_generate_news_probs.py` (xem mục dưới) |
| 02 | `data/processed/banking_with_sentiment_vietstock.parquet` | đã có (do `k4_refresh_vietstock.py` tạo) |
| 03 | `data/processed/banking_with_sentiment_vietstock.parquet` | đã có |
| 04 | tương tự 03 | đã có |
| 05 | tương tự 03 | đã có |
| 06 | tương tự 03 | đã có |
| 07 | `data/processed/macro.parquet` (cột: date, vnindex_close, foreign_net_buy_banking, vix, dxy_close, usd_vnd, vnindex_volume) | **CHƯA CÓ** — chạy `scripts/00b_generate_macro.py` (xem mục dưới) |
| 08 | `data/processed/vnindex.parquet` (cột: date, vnindex_close) | **CHƯA CÓ** — có thể sinh từ basket banking (script tự fallback) |
| 09 | input chính + cột `s_model` (từ script 02) | phụ thuộc 02 |

### Sinh `news_with_probs.parquet` (bắt buộc cho script 02)

Chạy `scripts/00a_generate_news_probs.py` — script dùng đúng `FSEModel` class và
checkpoint `checkpoints/fse_sft/best.pt` của repo (KHÔNG dùng
`AutoModelForSequenceClassification`).

```bash
# Mac dinh: --device tu dong chon cuda neu torch.cuda.is_available(), nguoc lai cpu.
python scripts/00a_generate_news_probs.py --news-path texts_with_dates.csv --ckpt checkpoints/fse_sft/best.pt --backbone VinAI/phobert-base-v2 --output data/processed/news_with_probs.parquet --batch-size 32 --max-length 256
```

**Lưu ý CUDA:** nếu bạn cài torch CPU-only (`pip install torch` mặc định),
`torch.cuda.is_available()` trả `False`. Script tự auto-fallback sang CPU
ngay cả khi bạn truyền `--device cuda`. Không cần chỉnh gì. Nếu muốn chạy
thật trên GPU, cài lại `torch+cu118` hoặc `torch+cu121` theo hướng dẫn
`pytorch.org/get-started/locally/`.

Trên CPU, 6458 bài × batch 32 × max_len 256 ≈ 10-30 phút. Smoke test trước:
`--limit 100 --device cpu` (~1-2 phút).

Default (không truyền flags):
- `--news-path`: tự tìm `texts_with_dates.csv` ở root → `data/processed/news_history.parquet` → `data/raw/news.*`
- `--ckpt`: `checkpoints/fse_sft/best.pt`
- `--backbone`: `VinAI/phobert-base-v2`
- `--device`: `cuda` nếu có CUDA, nguoc lại `cpu`

Nếu `best.pt` không ở `checkpoints/fse_sft/`, tìm ở `checkpoints/fse_sft/selected/best.pt`
hoặc `checkpoints/fse_sft/seed42/best.pt`, truyền lại `--ckpt`.

Tự động phát hiện:
- **Cột text**: thử `text`, `content`, `body`, `title`, `headline`, `summary`.
- **Cột date**: thử `date`, `datetime`, `published_at`, `time`, `timestamp`, `ngay`.
- **BOM UTF-8** trong CSV: tự xử lý (`encoding='utf-8-sig'`).
- **best.pt format**: chịu cả state_dict trực tiếp lẫn `{'state_dict': ...}`.

Output: cột `probs` là list `[neg, neu, pos]` per article (class labels 0/1/2
theo `src/models/fse_model.py`). Script 02 đọc cột này đúng format.

Yêu cầu: `pip install torch transformers pandas pyarrow tqdm`.

Smoke test (chỉ chạy 100 bài đầu): `--limit 100`.

### Sinh `macro.parquet` (OPTIONAL cho script 07)

**Quan trọng:** script 07 (`partial_correlation.py`) **gracefully handle** missing
`macro.parquet` — nếu file không có, script chạy partial correlation KHÔNG controls
(= Pearson thường). Bạn vẫn có kết quả cho sentiment ↔ return, chỉ không partial out
được hiệu ứng thị trường chung.

Repo hiện tại **KHÔNG có sẵn**:
- File VN-INDEX daily close + volume (`data/processed/vnindex_*.parquet`)
- File foreign net buy banking (`data/processed/foreign_flows.*`)

`scripts/fetch_price_vietstock.py` của repo chỉ fetch **banking stocks** (ABB, ACB,
BID, ... 25 ticker) — KHÔNG fetch VN-INDEX. Banking basket avg_close KHÔNG thể dùng
làm proxy VN-INDEX cho partial corr vì nó trùng với target `avg_return` (circular).

**2 lựa chọn:**

**Lựa chọn A — Skip 00b, script 07 chạy Pearson fallback:**
```bash
# Bỏ qua 00b, chạy thẳng 07:
python scripts/07_partial_correlation.py
# Output: partial corr không controls (= Pearson), vẫn có kết quả sentiment ↔ return
```

**Lựa chọn B — Crawl VN-INDEX + foreign flows rồi chạy 00b:**
```bash
# 1. Crawl VN-INDEX (cần script riêng, vd CafeF/VietStock API cho ticker VNINDEX)
# 2. Crawl foreign net buy banking (trang foreign buy/sell của VietStock)
# 3. Lưu thành data/processed/vnindex_history.parquet + foreign_flows.parquet
# 4. Chạy:
python scripts/00b_generate_macro.py --vnindex-path data/processed/vnindex_history.parquet --foreign-path data/processed/foreign_flows.parquet --output data/processed/macro.parquet
```

3 biến **required**: `vnindex_close`, `foreign_net_buy_banking`, `vnindex_volume`.
Các biến khác (`vix`, `dxy_close`, `usd_vnd`) **optional** — script tự detect file
`data/processed/external_macro.parquet` nếu có rồi merge vào.

Yêu cầu: chỉ cần `pip install pandas pyarrow` (không cần torch).

## Lệnh chạy nhanh

```bash
# Từ repo root:
bash run_all.sh    # hoặc chạy từng script riêng:
python scripts/01_evaluate_model.py
python scripts/02_compare_sentiments.py
# ... etc
```

## Xung đột có thể gặp

1. **`src/analysis/__init__.py` đã có** → merge tay, không ghi đè.
2. **`config/` đã có file cùng tên** → backup file cũ rồi copy file mới.
3. **`scikit-learn` cũ** → cần ≥1.3 cho `zero_division` param trong `f1_score`.
4. **`arch` chưa cài** → script 06 sẽ raise `ImportError` với hướng dẫn `pip install arch`.
5. **Tên file bắt đầu bằng số** → không chạy được `-m scripts.01_...`, dùng path.

## Audit trail

Mỗi script ghi `*_summary.json` với trường `interpretation` tiếng Việt — đưa thẳng
vào báo cáo nghiên cứu như một cách trình bày phương pháp.
