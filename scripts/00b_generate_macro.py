#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00b_generate_macro.py
=====================
Gop du lieu thi truong thanh macro.parquet cho script 07 (partial_correlation).

OUTPUT: data/processed/macro.parquet
  Cot required: date, vnindex_close, vnindex_volume, foreign_net_buy_banking
  Cot optional (neu co): vix, dxy_close, usd_vnd

CACH DUNG (chay trong repo goc FSE Engine):
    python scripts/00b_generate_macro.py \\
        --vnindex-path data/processed/vnindex_history.parquet \\
        --foreign-path data/processed/foreign_flows.parquet \\
        --output     data/processed/macro.parquet

Neu KHONG truyen --vnindex-path / --foreign-path, script tu tim o cac vi tri pho bien:
    VNINDEX: data/processed/vnindex_history.parquet, data/raw/vnindex.csv, ...
    Foreign: data/processed/foreign_flows.parquet, data/raw/foreign_flows.csv, ...

YEU CAU: pip install pandas pyarrow
Khong can torch/transformers cho script nay.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("macro")

# ----- vi tri tu tim -----
VNINDEX_CANDIDATES = [
    "data/processed/vnindex_history.parquet",
    "data/processed/vnindex.parquet",
    "data/raw/vnindex_history.parquet",
    "data/raw/vnindex.csv",
    "data/vnindex.parquet",
    "data/vnindex.csv",
]
FOREIGN_CANDIDATES = [
    "data/processed/foreign_flows.parquet",
    "data/processed/foreign_net.parquet",
    "data/raw/foreign_flows.csv",
    "data/foreign_flows.parquet",
    "data/foreign_flows.csv",
]

CLOSE_COLS = ["vnindex_close", "close", "adj_close", "adjclose", "price", "last", "gia_dong_cua"]
VOLUME_COLS = ["vnindex_volume", "volume", "vol", "qty", "kl", "khoi_luong"]
DATE_COLS = ["date", "datetime", "time", "trading_date", "ngay", "trade_date"]

# Tu khoa nhan dien cot "foreign net buy banking" trong file foreign_flows
BANK_KEYWORDS = ["bank", "ngan_hang", "nganhang", "banking", "ctcp_ngan"]
NETBUY_KEYWORDS = ["net", "rr", "mua", "muabao", "no_bao", "foreign"]


def _first_match(cols, candidates):
    return next((c for c in candidates if c in cols), None)


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".csv", ".tsv"):
        return pd.read_csv(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Dinh dang khong ho tro: {suffix}")


# ====================== VNINDEX ======================

def load_vnindex(path: Optional[Path]) -> Optional[pd.DataFrame]:
    """Return df voi cot date, vnindex_close, vnindex_volume (volume optional)."""
    if path is None or not path.exists():
        return None
    try:
        df = _read_table(path)
    except Exception as e:
        log.warning(f"Doc VNINDEX that bai ({path}): {e}")
        return None

    date_col = _first_match(df.columns, DATE_COLS)
    close_col = _first_match(df.columns, CLOSE_COLS)
    vol_col = _first_match(df.columns, VOLUME_COLS)

    if date_col is None or close_col is None:
        log.warning(f"VNINDEX file thieu cot date/close. Columns: {list(df.columns)}")
        return None

    out = pd.DataFrame({
        "date": pd.to_datetime(df[date_col], errors="coerce"),
        "vnindex_close": pd.to_numeric(df[close_col], errors="coerce"),
    })
    if vol_col is not None:
        out["vnindex_volume"] = pd.to_numeric(df[vol_col], errors="coerce")
    else:
        out["vnindex_volume"] = np.nan
        log.warning("VNINDEX khong co cot volume, se de NaN (script 07 van chay duoc)")

    out = out.dropna(subset=["date"]).drop_duplicates("date").sort_values("date")
    return out.reset_index(drop=True)


# ====================== FOREIGN NET BUY (BANKING) ======================

def load_foreign(path: Optional[Path]) -> Optional[pd.DataFrame]:
    """Return df voi cot date + foreign_net_buy_banking."""
    if path is None or not path.exists():
        return None
    try:
        df = _read_table(path)
    except Exception as e:
        log.warning(f"Doc foreign flows that bai ({path}): {e}")
        return None

    date_col = _first_match(df.columns, DATE_COLS)
    if date_col is None:
        log.warning(f"Foreign file thieu cot date. Columns: {list(df.columns)}")
        return None

    cols_lower = {c: c.lower() for c in df.columns}
    # 1) Cot ten chinh xac
    for c in df.columns:
        if cols_lower[c] in ("foreign_net_buy_banking", "fnnb_banking", "banking_net"):
            net_buy_col = c
            break
    else:
        # 2) Cot co ca tu khoa banking + net/mua
        net_buy_col = None
        for c in df.columns:
            low = cols_lower[c]
            has_bank = any(k in low for k in BANK_KEYWORDS)
            has_net = any(k in low for k in NETBUY_KEYWORDS)
            if has_bank and has_net:
                net_buy_col = c
                break
        # 3) Cot chi co banking
        if net_buy_col is None:
            for c in df.columns:
                if any(k in cols_lower[c] for k in BANK_KEYWORDS):
                    net_buy_col = c
                    break

    if net_buy_col is None:
        log.warning(
            f"Foreign file khong co cot 'foreign_net_buy_banking'. "
            f"Columns: {list(df.columns)}"
        )
        return None

    log.info(f"Foreign: dung cot '{net_buy_col}' lam foreign_net_buy_banking")
    out = pd.DataFrame({
        "date": pd.to_datetime(df[date_col], errors="coerce"),
        "foreign_net_buy_banking": pd.to_numeric(df[net_buy_col], errors="coerce"),
    })
    out = out.dropna(subset=["date"]).drop_duplicates("date").sort_values("date")
    return out.reset_index(drop=True)


# ====================== OPTIONAL EXTERNAL MACRO ======================

def load_optional_macro() -> pd.DataFrame:
    """Tu tim file VIX/DXY/USDVND (optional). Return empty df neu khong co."""
    candidates = [
        "data/processed/external_macro.parquet",
        "data/processed/macro_external.parquet",
        "data/raw/external_macro.csv",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                df = _read_table(Path(c))
                log.info(f"Loaded optional external macro from {c}")
                return df
            except Exception as e:
                log.warning(f"Doc external macro that bai: {e}")
                return pd.DataFrame()
    return pd.DataFrame()


# ====================== MAIN ======================

def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--vnindex-path", type=Path, default=None,
                   help="Duong dan file VN-INDEX. Bo trong de tu tim.")
    p.add_argument("--foreign-path", type=Path, default=None,
                   help="Duong dan file foreign flows. Bo trong de tu tim.")
    p.add_argument("--output", type=Path,
                   default=Path("data/processed/macro.parquet"))
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # 1. VNINDEX
    vnindex_path = args.vnindex_path
    if vnindex_path is None:
        for c in VNINDEX_CANDIDATES:
            if Path(c).exists():
                vnindex_path = Path(c)
                break
    vnindex_df = load_vnindex(vnindex_path)
    if vnindex_df is None:
        print("ERROR: Khong tim thay data VN-INDEX. Da thu:")
        for c in VNINDEX_CANDIDATES:
            print(f"  - {c}")
        print()
        print("LUU Y: scripts/fetch_price_vietstock.py chi fetch BANKING STOCKS (ABB, ACB, ...)")
        print("       KHONG fetch VN-INDEX. Banking basket KHONG the lam proxy VN-INDEX")
        print("       (circular voi target avg_return).")
        print()
        print(">>> BO QUA 00b: macro.parquet se khong duoc tao. Script 07 se chay")
        print("    partial corr KHONG controls (= Pearson). Van co ket qua sentiment <-> return.")
        return 2
    log.info(
        f"VN-INDEX loaded: {len(vnindex_df)} rows, "
        f"range {vnindex_df['date'].min()} -> {vnindex_df['date'].max()}"
    )

    # 2. Foreign
    foreign_path = args.foreign_path
    if foreign_path is None:
        for c in FOREIGN_CANDIDATES:
            if Path(c).exists():
                foreign_path = Path(c)
                break
    foreign_df = load_foreign(foreign_path)
    if foreign_df is None:
        print("ERROR: Khong tim thay foreign flow data. Da thu:")
        for c in FOREIGN_CANDIDATES:
            print(f"  - {c}")
        print()
        print(">>> BO QUA 00b: macro.parquet se khong duoc tao. Script 07 se chay")
        print("    partial corr KHONG controls (= Pearson). Van co ket qua sentiment <-> return.")
        print("    Neu muon co controls, crawl foreign net buy banking tu VietStock/CafeF,")
        print("    luu thanh data/processed/foreign_flows.parquet, roi chay lai 00b.")
        return 2
    log.info(f"Foreign loaded: {len(foreign_df)} rows")

    # 3. Merge
    macro = (
        vnindex_df
        .merge(foreign_df, on="date", how="outer")
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Forward/backward fill VN-INDEX (chi fill trong khoang thoi gian co giao dich)
    macro["vnindex_close"] = macro["vnindex_close"].ffill().bfill()
    macro["vnindex_volume"] = macro["vnindex_volume"].ffill().bfill()

    # Drop rows missing required cols (foreign_net_buy_banking khong fill)
    required = ["vnindex_close", "foreign_net_buy_banking"]
    before = len(macro)
    macro = macro.dropna(subset=required)
    if before - len(macro) > 0:
        log.info(f"Dropped {before - len(macro)} rows missing required cols")

    # 4. Optional external macro
    ext = load_optional_macro()
    if not ext.empty:
        # Reuse heuristic for date column
        ext_date_col = _first_match(ext.columns, DATE_COLS)
        if ext_date_col is not None:
            ext = ext.rename(columns={ext_date_col: "date"})
            ext["date"] = pd.to_datetime(ext["date"], errors="coerce")
            keep = ["date"] + [c for c in ext.columns if c != "date"]
            macro = macro.merge(ext[keep], on="date", how="left")
            log.info(f"Merged optional cols: {keep[1:]}")

    # 5. Save
    args.output.parent.mkdir(parents=True, exist_ok=True)
    macro.to_parquet(args.output, index=False)
    log.info(f"Saved -> {args.output}")

    # 6. Summary
    print()
    print("=" * 60)
    print(f"OUTPUT: {args.output}")
    print(f"  Rows:         {len(macro)}")
    print(f"  Date range:   {macro['date'].min()} -> {macro['date'].max()}")
    print(f"  Columns:      {list(macro.columns)}")
    print(f"  Nulls per col:")
    for c in macro.columns:
        n_null = macro[c].isna().sum()
        flag = "" if n_null == 0 else "  <-- missing!"
        print(f"    {c:30s}: {n_null}{flag}")
    print("=" * 60)
    print()
    print("BUOC TIEP THEO:")
    print("  python scripts/07_partial_correlation.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
