# Patch update v3 — fse-fix-pack

## Mới trong v3
- 00a: AUTO-FALLBACK CUDA -> CPU khi torch.cuda.is_available() == False
  (xu ly loi "Attempting to deserialize object on a CUDA device")
- INTEGRATION_NOTES: bo --device cuda khoi command mac dinh, them note ve torch CPU-only

## Da co tu v2
- 00a: dung FSEModel + checkpoints/fse_sft/best.pt (khong dung AutoModelForSequenceClassification)
- 00a: default news = texts_with_dates.csv (root), xu ly BOM UTF-8
- 00a: flags --ckpt, --backbone
- 00b: thong bao fallback Pearson neu thieu macro.parquet

## Cach apply (Windows PowerShell)

```powershell
cd D:\NCKH-FINTECH\FSE\fse_sentiment_index
Expand-Archive fse_fix_pack_update.zip -DestinationPath . -Force
Copy-Item fse-fix-pack\scripts\00a_generate_news_probs.py scripts\
Copy-Item fse-fix-pack\scripts\00b_generate_macro.py       scripts\
Copy-Item fse-fix-pack\run_all.sh .

git add scripts/00a_generate_news_probs.py scripts/00b_generate_macro.py fse-fix-pack/scripts/00a_generate_news_probs.py fse-fix-pack/scripts/00b_generate_macro.py fse-fix-pack/run_all.sh fse-fix-pack/README.md fse-fix-pack/INTEGRATION_NOTES.md run_all.sh
git commit -m "Fix 00a: FSEModel + best.pt + auto-fallback CUDA->CPU"
git push
```

## Chay 00a (sinh news_with_probs.parquet)

```powershell
# Bo --device, script tu auto-detect (cuda neu co, nguoc lai cpu)
python scripts\00a_generate_news_probs.py --news-path texts_with_dates.csv --ckpt checkpoints\fse_sft\best.pt --backbone VinAI/phobert-base-v2 --batch-size 32 --max-length 256
```

Smoke test 100 bai (CPU, ~1-2 phut):
```powershell
python scripts\00a_generate_news_probs.py --limit 100 --device cpu
```

## 00b SKIP (thieu VN-INDEX + foreign flows)

Repo co fetch_price_vietstock.py nhung chi fetch banking stocks, KHONG fetch VN-INDEX.
Script 07 se fallback Pearson neu thieu macro.parquet:

```powershell
python scripts\07_partial_correlation.py
```
