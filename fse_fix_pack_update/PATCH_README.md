# Patch update v2 — fse-fix-pack (00a dùng FSEModel + 00b optional)

## Đã sửa so với v1
- 00a: dùng đúng FSEModel class + checkpoints/fse_sft/best.pt (không dùng AutoModelForSequenceClassification)
- 00a: default news file là texts_with_dates.csv (root), xử lý BOM UTF-8
- 00a: flags mới --ckpt, --backbone thay cho --model-path, --tokenizer
- 00b: thông báo lỗi rõ ràng — script 07 sẽ fallback Pearson nếu thiếu macro.parquet
- INTEGRATION_NOTES: giải thích rõ 00b là optional

## Cách apply (Windows PowerShell)

```powershell
cd D:\NCKH-FINTECH\FSE\fse_sentiment_index
Expand-Archive fse_fix_pack_update.zip -DestinationPath . -Force
Copy-Item fse-fix-pack\scripts\00a_generate_news_probs.py scripts\
Copy-Item fse-fix-pack\scripts\00b_generate_macro.py       scripts\
Copy-Item fse-fix-pack\run_all.sh .
git add scripts/00a_generate_news_probs.py scripts/00b_generate_macro.py fse-fix-pack/scripts/00a_generate_news_probs.py fse-fix-pack/scripts/00b_generate_macro.py fse-fix-pack/run_all.sh fse-fix-pack/README.md fse-fix-pack/INTEGRATION_NOTES.md run_all.sh
git commit -m "Fix 00a to use FSEModel + best.pt; mark 00b optional"
git push
```

## Chạy 00a (sinh news_with_probs.parquet)

```powershell
python scripts\00a_generate_news_probs.py --news-path texts_with_dates.csv --ckpt checkpoints\fse_sft\best.pt --backbone VinAI/phobert-base-v2 --batch-size 32 --max-length 256 --device cuda
```

Smoke test 100 bài đầu: thêm `--limit 100`.

## 00b — SKIP (repo không có VN-INDEX + foreign flows)

Repo có fetch_price_vietstock.py nhưng chỉ fetch banking stocks (ABB, ACB, ...),
KHÔNG fetch VN-INDEX. Script 07 sẽ fallback Pearson nếu thiếu macro.parquet.

Chạy thẳng script 07:
```powershell
python scripts\07_partial_correlation.py
```
