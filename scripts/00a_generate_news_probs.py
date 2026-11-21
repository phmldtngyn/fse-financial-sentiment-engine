#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00a_generate_news_probs.py
==========================
Sinh news_with_probs.parquet tu news raw + PhoBERT model da finetune.

OUTPUT: data/processed/news_with_probs.parquet
  Cot bat buoc: date, text, probs (list float dai = num_classes)
  Script 02 (compare_sentiments) doc file nay de aggregate S_t theo nhieu cach.

CACH DUNG (chay trong repo goc FSE Engine):
    python scripts/00a_generate_news_probs.py \\
        --news-path  data/processed/news_history.parquet \\
        --model-path models/phobert_fse \\
        --tokenizer  vinai/phobert-base-v2 \\
        --output     data/processed/news_with_probs.parquet

Neu KHONG truyen --news-path / --model-path, script tu tim o cac vi tri pho bien:
    News:  data/processed/news_history.parquet, data/raw/news.parquet, data/raw/news.csv
    Model: models/phobert_fse, models/phobert_sentiment, checkpoints/phobert_fse

YEU CAU: pip install torch transformers pandas pyarrow tqdm
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd

log = logging.getLogger("news_probs")

# ----- vi tri tu tim -----
NEWS_CANDIDATES = [
    "data/processed/news_history.parquet",
    "data/raw/news.parquet",
    "data/raw/news.csv",
    "data/news.parquet",
    "data/news.csv",
]
MODEL_CANDIDATES = [
    Path("models/phobert_fse"),
    Path("models/phobert_sentiment"),
    Path("checkpoints/phobert_fse"),
    Path("models/phobert-base-v2-finetuned"),
]

TEXT_COLS = ["text", "content", "body", "title", "headline", "summary", "message"]
DATE_COLS = ["date", "datetime", "published_at", "time", "publish_date", "timestamp", "ngay"]


# ====================== NEWS LOADING ======================

def load_news(path: Path) -> pd.DataFrame:
    """Load news tu parquet/csv/json. Return df voi it nhat cot date + text."""
    if not path.exists():
        raise FileNotFoundError(f"News file khong ton tai: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix in (".csv", ".tsv"):
        df = pd.read_csv(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Dinh dang khong ho tro: {suffix}")

    text_col = next((c for c in TEXT_COLS if c in df.columns), None)
    if text_col is None:
        raise ValueError(
            f"Khong tim thay cot text. Da thu: {TEXT_COLS}. "
            f"Cac cot hien co: {list(df.columns)}"
        )

    date_col = next((c for c in DATE_COLS if c in df.columns), None)
    if date_col is None:
        log.warning("Khong tim thay cot date, dung index lam date")
        df["date"] = pd.to_datetime(df.index, errors="coerce")
    else:
        df["date"] = pd.to_datetime(df[date_col], errors="coerce")

    if text_col != "text":
        df["text"] = df[text_col]

    before = len(df)
    df = df.dropna(subset=["text", "date"]).copy()
    df["text"] = df["text"].astype(str)
    if len(df) < before:
        log.warning(f"Bo {before - len(df)} dong thieu text/date")

    keep = ["date", "text"] + [c for c in df.columns if c not in ("date", "text", text_col, date_col)]
    return df[keep].reset_index(drop=True)


# ====================== MODEL INFERENCE ======================

def find_model_path(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Model path khong ton tai: {explicit}")
        return explicit
    for c in MODEL_CANDIDATES:
        if c.exists() and (c / "config.json").exists():
            return c
    raise FileNotFoundError(
        "Khong tim thay model PhoBERT da finetune. Huy truyen --model-path. "
        f"Da thu: {[str(c) for c in MODEL_CANDIDATES]}"
    )


def batched(seq: list, batch_size: int) -> Iterator[list]:
    for i in range(0, len(seq), batch_size):
        yield seq[i:i + batch_size]


def predict_probs(
    texts: list[str],
    model_path: Path,
    tokenizer_name: str,
    batch_size: int,
    max_length: int,
    device: str,
) -> np.ndarray:
    """Return (N, num_classes) softmax probs."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        raise SystemExit(
            f"Thieu dependency: {e}. Cai: pip install torch transformers"
        ) from e

    log.info(f"Loading model: {model_path} | tokenizer: {tokenizer_name} | device: {device}")
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(device).eval()
    num_classes = int(model.config.num_labels)

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **kw):  # type: ignore
            return x

    out = np.zeros((len(texts), num_classes), dtype=np.float32)
    batches = list(batched(texts, batch_size))
    for i, batch in enumerate(tqdm(batches, desc="Inference")):
        enc = tok(batch, return_tensors="pt", truncation=True,
                  max_length=max_length, padding=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        start = i * batch_size
        out[start:start + len(batch)] = probs

    return out


# ====================== MAIN ======================

def main(argv=None) -> int:
    try:
        import torch as _t
        default_device = "cuda" if _t.cuda.is_available() else "cpu"
    except ImportError:
        default_device = "cpu"

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--news-path", type=Path, default=None,
                   help="Duong dan file news raw. Bo trong de tu tim.")
    p.add_argument("--model-path", type=Path, default=None,
                   help="Thu muc model PhoBERT da finetune (chua config.json).")
    p.add_argument("--tokenizer", default="vinai/phobert-base-v2",
                   help="Tokenizer name hoac path (default: vinai/phobert-base-v2)")
    p.add_argument("--output", type=Path,
                   default=Path("data/processed/news_with_probs.parquet"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--device", default=default_device,
                   help=f"cuda | cpu (default: {default_device})")
    p.add_argument("--limit", type=int, default=None,
                   help="Gioi han so bai (debug / smoke test)")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # 1. find news
    news_path = args.news_path
    if news_path is None:
        for c in NEWS_CANDIDATES:
            if Path(c).exists():
                news_path = Path(c)
                break
        if news_path is None:
            print("ERROR: Khong tim thay file news. Da thu:")
            for c in NEWS_CANDIDATES:
                print(f"  - {c}")
            print("Hay truyen --news-path /duong/dan/news.parquet")
            return 2

    log.info(f"Loading news from {news_path}")
    df = load_news(news_path)
    if args.limit:
        df = df.head(args.limit)
    log.info(
        f"Loaded {len(df)} articles, date range: "
        f"{df['date'].min()} -> {df['date'].max()}"
    )

    # 2. find model
    model_path = find_model_path(args.model_path)
    log.info(f"Using model at {model_path}")

    # 3. predict
    probs = predict_probs(
        df["text"].tolist(), model_path, args.tokenizer,
        args.batch_size, args.max_length, args.device,
    )
    log.info(f"Predicted probs shape: {probs.shape}")

    # 4. save
    df["probs"] = [row.tolist() for row in probs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    log.info(f"Saved -> {args.output} ({len(df)} rows)")

    # 5. summary
    print()
    print("=" * 60)
    print(f"OUTPUT: {args.output}")
    print(f"  Rows:                {len(df)}")
    print(f"  Date range:          {df['date'].min()} -> {df['date'].max()}")
    print(f"  Probs shape:         {probs.shape}")
    print(f"  Probs mean per cls:  {probs.mean(axis=0).round(4).tolist()}")
    print(f"  Probs std  per cls:  {probs.std(axis=0).round(4).tolist()}")
    print("=" * 60)
    print()
    print("BUOC TIEP THEO:")
    print("  python scripts/02_compare_sentiments.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
