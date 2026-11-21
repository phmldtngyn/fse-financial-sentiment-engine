#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00a_generate_news_probs.py
==========================
Sinh news_with_probs.parquet tu news corpus + FSEModel (PhoBERT finetune 3-class).

Dung dung FSEModel class va checkpoint cua repo (checkpoints/fse_sft/best.pt),
KHONG dung AutoModelForSequenceClassification.

OUTPUT: data/processed/news_with_probs.parquet
  Cot bat buoc: date, text, probs (list float dai = 3: [neg, neu, pos])
  Script 02 (compare_sentiments) doc file nay de aggregate S_t theo nhieu cach.

CACH DUNG (chay trong repo goc FSE Engine):
    python scripts/00a_generate_news_probs.py --news-path texts_with_dates.csv --ckpt checkpoints/fse_sft/best.pt --backbone VinAI/phobert-base-v2 --output data/processed/news_with_probs.parquet --batch-size 32 --max-length 256 --device cuda

Neu KHONG truyen --news-path, script tu tim o:
    texts_with_dates.csv                  (corpus goc, o root)
    texts_with_dates.parquet
    data/processed/news_history.parquet
    data/raw/news.parquet
    data/raw/news.csv
    data/news.csv

Neu KHONG truyen --ckpt, mac dinh: checkpoints/fse_sft/best.pt

YEU CAU: pip install torch transformers pandas pyarrow tqdm
         (FSEModel + best.pt da co san trong repo)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd

# Them repo root vao sys.path de import src.models.fse_model
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

log = logging.getLogger("news_probs")

# ----- vi tri tu tim -----
NEWS_CANDIDATES = [
    "texts_with_dates.csv",                  # corpus goc cua user (root)
    "texts_with_dates.parquet",
    "data/processed/news_history.parquet",
    "data/raw/news.parquet",
    "data/raw/news.csv",
    "data/news.parquet",
    "data/news.csv",
]

CKPT_DEFAULT = "checkpoints/fse_sft/best.pt"
BACKBONE_DEFAULT = "VinAI/phobert-base-v2"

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
        # encoding='utf-8-sig' de xu ly BOM (file CSV cua user co BOM ﻿)
        df = pd.read_csv(path, encoding="utf-8-sig")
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


# ====================== MODEL LOADING (FSEModel) ======================

def load_fse_model(ckpt: Path, backbone: str, device: str):
    """Load FSEModel + tokenizer tu checkpoint .pt (state_dict).

    Returns: (tokenizer, model, device)
    """
    try:
        import torch
        from transformers import AutoTokenizer
        from src.models.fse_model import FSEModel
    except ImportError as e:
        raise SystemExit(
            f"Thieu dependency: {e}. Cai: pip install torch transformers"
        ) from e

    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint khong ton tai: {ckpt}\n"
            f"  Kiem tra xem best.pt co o dau:\n"
            f"    - checkpoints/fse_sft/best.pt\n"
            f"    - checkpoints/fse_sft/selected/best.pt\n"
            f"    - checkpoints/fse_sft/seed42/best.pt"
        )

    # Auto-fallback CUDA -> CPU neu torch la ban CPU-only (pip install torch mac dinh)
    if device == "cuda" and not torch.cuda.is_available():
        log.warning(
            "torch.cuda.is_available() == False -> ban cai torch CPU-only. "
            "Auto-fallback sang CPU. (De dung CUDA: cai lai torch+cu118 "
            "hoac torch+cu121 theo huang dan pytorch.org)"
        )
        device = "cpu"

    log.info(f"Loading tokenizer: {backbone}")
    tok = AutoTokenizer.from_pretrained(backbone)

    log.info(f"Loading FSEModel + state_dict: {ckpt}")
    model = FSEModel(backbone)
    # map_location=device de remap tensor tu CUDA checkpoint sang CPU neu can
    state = torch.load(ckpt, map_location=device, weights_only=True)
    # best.pt co the la state_dict truc tiep hoac {'state_dict': ...}
    if isinstance(state, dict) and "state_dict" in state and not set(state.keys()) <= set(model.state_dict().keys()):
        state = state["state_dict"]
    model.load_state_dict(state)
    model.to(device).eval()
    log.info(f"Model loaded -> device={device}")
    return tok, model, device


# ====================== BATCH INFERENCE ======================

def batched(seq: list, batch_size: int) -> Iterator[list]:
    for i in range(0, len(seq), batch_size):
        yield seq[i:i + batch_size]


def predict_probs(
    texts: list[str],
    tok,
    model,
    device: str,
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    """Return (N, 3) softmax probs, theo thu tu cot [negative, neutral, positive].

    Dung model.forward_batch(input_ids, attention_mask) — giong recompute_sentiment.py.
    Class labels: 0=negative, 1=neutral, 2=positive (theo src/models/fse_model.py).
    """
    import torch

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **kw):  # type: ignore
            return x

    num_classes = 3
    out = np.zeros((len(texts), num_classes), dtype=np.float32)
    batches = list(batched(texts, batch_size))

    for i, batch in enumerate(tqdm(batches, desc="Inference")):
        enc = tok(batch, return_tensors="pt", truncation=True,
                  max_length=max_length, padding=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model.forward_batch(enc["input_ids"], enc["attention_mask"])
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
                   help="Duong dan file news raw. Bo trong de tu tim "
                        "(mac dinh: texts_with_dates.csv o root).")
    p.add_argument("--ckpt", type=Path, default=Path(CKPT_DEFAULT),
                   help=f"Duong dan file .pt (state_dict). Mac dinh: {CKPT_DEFAULT}")
    p.add_argument("--backbone", default=BACKBONE_DEFAULT,
                   help=f"Tokenizer/backbone name. Mac dinh: {BACKBONE_DEFAULT}")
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
            print("Hay truyen --news-path /duong/dan/news.csv")
            return 2

    log.info(f"Loading news from {news_path}")
    df = load_news(news_path)
    if args.limit:
        df = df.head(args.limit)
    log.info(
        f"Loaded {len(df)} articles, date range: "
        f"{df['date'].min()} -> {df['date'].max()}"
    )

    # 2. load FSEModel + tokenizer
    tok, model, device = load_fse_model(args.ckpt, args.backbone, args.device)

    # 3. predict
    probs = predict_probs(
        df["text"].tolist(), tok, model, device,
        args.batch_size, args.max_length,
    )
    log.info(f"Predicted probs shape: {probs.shape}")
    log.info(
        f"Class means: neg={probs[:,0].mean():.3f}, "
        f"neu={probs[:,1].mean():.3f}, pos={probs[:,2].mean():.3f}"
    )

    # 4. save — probs as [neg, neu, pos] per row (matching script 02)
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
    print(f"  Probs shape:         {probs.shape}  ([neg, neu, pos])")
    print(f"  Class means:         neg={probs[:,0].mean():.4f}  "
          f"neu={probs[:,1].mean():.4f}  pos={probs[:,2].mean():.4f}")
    pred_labels = probs.argmax(axis=1)
    label_names = ["negative", "neutral", "positive"]
    print(f"  Predicted label dist:")
    for k in range(3):
        print(f"    {label_names[k]:10s}: {(pred_labels == k).sum()}  "
              f"({(pred_labels == k).mean()*100:.1f}%)")
    print("=" * 60)
    print()
    print("BUOC TIEP THEO:")
    print("  python scripts/02_compare_sentiments.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
