"""Dynamic stock data loading, workspace CSV discovery, uploaded CSV parsing, and technical indicators."""

from __future__ import annotations

import io
import re
import socket
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
import yfinance as yf

# Metadata deskriptif opsional untuk konstituen JII & saham BEI populer (tidak membatasi input dinamis)
STOCK_METADATA: dict[str, dict[str, str]] = {
    "TLKM.JK": {"name": "Telkom Indonesia (Persero) Tbk", "sector": "Infrastruktur & Telekomunikasi"},
    "ANTM.JK": {"name": "Aneka Tambang Tbk", "sector": "Barang Baku & Pertambangan"},
    "ICBP.JK": {"name": "Indofood CBP Sukses Makmur Tbk", "sector": "Barang Konsumen Primer"},
    "BRIS.JK": {"name": "Bank Syariah Indonesia Tbk", "sector": "Keuangan Syariah"},
    "^JKII": {"name": "Jakarta Islamic Index (Indeks JII)", "sector": "Indeks Acuan Syariah"},
    "AADI.JK": {"name": "Adaro Andalan Indonesia Tbk", "sector": "Energi"},
    "ADMR.JK": {"name": "Adaro Minerals Indonesia Tbk", "sector": "Barang Baku & Energi"},
    "ADRO.JK": {"name": "Alamtri Resources Indonesia Tbk", "sector": "Energi"},
    "ARCI.JK": {"name": "Archi Indonesia Tbk", "sector": "Barang Baku & Pertambangan"},
    "BKSL.JK": {"name": "Sentul City Tbk", "sector": "Properti & Real Estat"},
    "BRMS.JK": {"name": "Bumi Resources Minerals Tbk", "sector": "Barang Baku"},
    "CPIN.JK": {"name": "Charoen Pokphand Indonesia Tbk", "sector": "Barang Konsumen Primer"},
    "DEWA.JK": {"name": "Darma Henwa Tbk", "sector": "Energi"},
    "ENRG.JK": {"name": "Energi Mega Persada Tbk", "sector": "Energi"},
    "EXCL.JK": {"name": "XL Axiata Tbk", "sector": "Infrastruktur & Telekomunikasi"},
    "INDF.JK": {"name": "Indofood Sukses Makmur Tbk", "sector": "Barang Konsumen Primer"},
    "ITMG.JK": {"name": "Indo Tambangraya Megah Tbk", "sector": "Energi"},
    "JPFA.JK": {"name": "Japfa Comfeed Indonesia Tbk", "sector": "Barang Konsumen Primer"},
    "KLBF.JK": {"name": "Kalbe Farma Tbk", "sector": "Kesehatan"},
    "MIKA.JK": {"name": "Mitra Keluarga Karyasehat Tbk", "sector": "Kesehatan"},
    "PGAS.JK": {"name": "Perusahaan Gas Negara Tbk", "sector": "Energi"},
    "PTBA.JK": {"name": "Bukit Asam Tbk", "sector": "Energi"},
    "RAJA.JK": {"name": "Rukun Raharja Tbk", "sector": "Energi"},
    "SMGR.JK": {"name": "Semen Indonesia (Persero) Tbk", "sector": "Barang Baku"},
    "TINS.JK": {"name": "Timah Tbk", "sector": "Barang Baku"},
    "TKIM.JK": {"name": "Pabrik Kertas Tjiwi Kimia Tbk", "sector": "Barang Baku"},
    "TPIA.JK": {"name": "Chandra Asri Pacific Tbk", "sector": "Barang Baku"},
    "UNTR.JK": {"name": "United Tractors Tbk", "sector": "Perindustrian"},
    "UNVR.JK": {"name": "Unilever Indonesia Tbk", "sector": "Barang Konsumen Primer"},
    "WIFI.JK": {"name": "Solusi Sinergi Digital Tbk", "sector": "Teknologi & Infrastruktur"},
}

CORE_JII_TICKERS: list[str] = ["TLKM.JK", "ANTM.JK", "ICBP.JK", "BRIS.JK", "^JKII"]

# Backward-compatible alias
JII_STOCKS = STOCK_METADATA


def _normalize_ticker_symbol(raw_symbol: str) -> str:
    """Normalize a stock ticker string (e.g. 'TLKM' -> 'TLKM.JK', '^JKII' stays '^JKII')."""
    sym = raw_symbol.strip().upper()
    if not sym:
        return ""
    if sym.startswith("^") or "." in sym:
        return sym
    return f"{sym}.JK"


def _infer_ticker_from_filename(filename: str) -> str:
    """Infer ticker symbol dynamically from CSV filename patterns."""
    stem = Path(filename).stem
    # Match explicit .JK or index ticker like AADI.JK, ICBP.JK, ^JKII
    m_explicit = re.search(r"(\^[A-Z0-9]+|[A-Z0-9]{3,6}\.JK)", stem, flags=re.IGNORECASE)
    if m_explicit:
        return _normalize_ticker_symbol(m_explicit.group(1))

    # Match patterns like data_saham_ANTM_JK or data_saham_TLKM or data_ADRO
    m_saham = re.search(r"data_saham_([A-Z0-9]+?)(?:_JK)?$", stem, flags=re.IGNORECASE)
    if m_saham:
        return _normalize_ticker_symbol(m_saham.group(1))

    m_data = re.search(r"^data_([A-Z0-9]+)$", stem, flags=re.IGNORECASE)
    if m_data:
        return _normalize_ticker_symbol(m_data.group(1))

    # Generic fallback: first uppercase 4-letter token in filename
    m_token = re.search(r"\b([A-Z]{4})\b", stem)
    if m_token:
        return _normalize_ticker_symbol(m_token.group(1))

    return stem.upper()


def _detect_separator(sample_text: str) -> str:
    """Detect whether a CSV text uses semicolon or comma as delimiter."""
    first_line = sample_text.splitlines()[0] if sample_text else ""
    if first_line.count(";") > first_line.count(","):
        return ";"
    return ","


def _read_csv_bytes(source: Path | str | bytes | IO[bytes] | Any) -> tuple[bytes, str]:
    """Read raw bytes and source name from a path, bytes, or uploaded buffer."""
    if isinstance(source, (Path, str)):
        p = Path(source)
        return p.read_bytes(), p.name
    if isinstance(source, bytes):
        return source, "uploaded.csv"
    if hasattr(source, "getvalue"):
        return bytes(source.getvalue()), getattr(source, "name", "uploaded.csv")
    raw = source.read()
    if hasattr(source, "seek"):
        source.seek(0)
    return raw, getattr(source, "name", "uploaded.csv")


def _extract_tickers_from_raw_df(df_raw: pd.DataFrame, filename: str) -> list[str]:
    """Extract ticker symbol(s) present inside a raw CSV DataFrame or its filename."""
    # 1. Check explicit Ticker column
    for col in df_raw.columns:
        if str(col).strip().lower() in ("ticker", "symbol", "kode", "emiten"):
            vals = (
                df_raw[col]
                .dropna()
                .astype(str)
                .str.strip()
            )
            vals = [v for v in vals if v and v.lower() not in ("nan", "none", "ticker")]
            if vals:
                unique_tickers = list(dict.fromkeys(_normalize_ticker_symbol(v) for v in vals))
                return [t for t in unique_tickers if t]

    # 2. Check Yahoo Finance secondary ticker header row (where Date cell is empty/NaN)
    if not df_raw.empty:
        first_col = df_raw.columns[0]
        first_cell = str(df_raw.iloc[0, 0]).strip() if pd.notna(df_raw.iloc[0, 0]) else ""
        if str(first_col).strip().lower() in ("date", "tanggal", "datetime") and first_cell == "":
            row_vals = [
                str(v).strip()
                for v in df_raw.iloc[0, 1:].tolist()
                if pd.notna(v) and str(v).strip()
            ]
            if row_vals:
                return [_normalize_ticker_symbol(row_vals[0])]

    # 3. Fallback to filename inference
    inferred = _infer_ticker_from_filename(filename)
    return [inferred] if inferred else []


def discover_local_csvs(base_dir: Path | str | None = None) -> dict[str, list[Path]]:
    """Dynamically discover all valid stock CSV files in base_dir mapped by normalized ticker."""
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    discovered: dict[str, list[Path]] = {}
    if not root.is_dir():
        return discovered

    for csv_path in sorted(root.glob("*.csv")):
        try:
            # Read only first few lines to inspect headers & ticker quickly
            with csv_path.open("rb") as fh:
                head_bytes = fh.read(4096)
            text = head_bytes.decode("utf-8-sig", errors="replace")
            sep = _detect_separator(text)
            head_df = pd.read_csv(io.StringIO(text), sep=sep, nrows=5)
            cols_lower = {str(c).strip().lower() for c in head_df.columns}
            if not ({"date", "tanggal", "datetime"} & cols_lower and ({"close", "adj close"} & cols_lower)):
                continue
            tickers = _extract_tickers_from_raw_df(head_df, csv_path.name)
            for t in tickers:
                discovered.setdefault(t, []).append(csv_path)
        except Exception:
            continue

    return discovered


def get_available_stocks(base_dir: Path | str | None = None) -> dict[str, dict[str, str]]:
    """Build dynamic stock catalog combining core JII tickers and all workspace CSVs."""
    local_map = discover_local_csvs(base_dir=base_dir)
    all_tickers: list[str] = list(CORE_JII_TICKERS)
    for t in sorted(local_map.keys()):
        if t not in all_tickers:
            all_tickers.append(t)
    for t in sorted(STOCK_METADATA.keys()):
        if t not in all_tickers:
            all_tickers.append(t)

    catalog: dict[str, dict[str, str]] = {}
    for t in all_tickers:
        meta = STOCK_METADATA.get(t)
        if meta:
            catalog[t] = dict(meta)
        else:
            catalog[t] = {"name": f"Emiten {t}", "sector": "CSV / Kustom"}
    return catalog


def find_local_csv(ticker: str, base_dir: Path | str | None = None) -> Path | None:
    """Dynamically locate a matching local CSV file for a given ticker in the workspace."""
    norm_ticker = _normalize_ticker_symbol(ticker)
    discovered = discover_local_csvs(base_dir=base_dir)
    paths = discovered.get(norm_ticker, [])
    if not paths:
        return None
    # Prefer the largest file (e.g. 5-year history over 1-year file) if multiple exist
    return max(paths, key=lambda p: p.stat().st_size)


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """Convert string/mixed numeric series to float64 cleanly."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(" ", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def normalize_ohlcv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize arbitrary Yahoo Finance / CSV stock DataFrame into standard OHLCV schema."""
    if df.empty:
        raise ValueError("Dataset kosong dan tidak memiliki baris data.")

    work = df.copy()

    # Flatten MultiIndex columns from yfinance if present
    if isinstance(work.columns, pd.MultiIndex):
        work.columns = [
            str(col[0]) if col[0] not in ("", None) else str(col[1])
            for col in work.columns
        ]

    if "Date" not in work.columns:
        if isinstance(work.index, pd.DatetimeIndex) or work.index.name in ("Date", "Datetime", "Tanggal"):
            work = work.reset_index()
        elif "Datetime" in work.columns:
            work = work.rename(columns={"Datetime": "Date"})

    col_map: dict[str, str] = {}
    for col in work.columns:
        norm = str(col).strip().lower().replace("_", " ")
        if norm in ("date", "tanggal", "datetime", "timestamp"):
            col_map[col] = "Date"
        elif norm == "open":
            col_map[col] = "Open"
        elif norm == "high":
            col_map[col] = "High"
        elif norm == "low":
            col_map[col] = "Low"
        elif norm in ("close", "harga penutupan", "price"):
            col_map[col] = "Close"
        elif norm in ("adj close", "adj_close", "adjusted close"):
            col_map[col] = "Adj Close"
        elif norm in ("volume", "vol"):
            col_map[col] = "Volume"

    work = work.rename(columns=col_map)

    if "Date" not in work.columns:
        raise ValueError("Kolom 'Date' / 'Tanggal' tidak ditemukan pada data.")

    if "Close" not in work.columns and "Adj Close" in work.columns:
        work["Close"] = work["Adj Close"]
    if "Close" not in work.columns:
        raise ValueError("Kolom 'Close' tidak ditemukan pada data.")

    # Drop Yahoo Finance secondary ticker header row (where Date is blank or 'Ticker')
    date_str = work["Date"].astype(str).str.strip()
    valid_date_mask = (date_str != "") & (~date_str.str.lower().isin(["nan", "none", "ticker", "date"]))
    work = work.loc[valid_date_mask].copy()

    # Parse dates (supports ISO YYYY-MM-DD as well as DD/MM/YYYY)
    parsed_iso = pd.to_datetime(work["Date"], errors="coerce", format="mixed", dayfirst=False)
    if work["Date"].astype(str).str.contains(r"^\d{2}/\d{2}/\d{4}$", regex=True).any():
        parsed_dmy = pd.to_datetime(work["Date"], errors="coerce", dayfirst=True)
        parsed_iso = parsed_dmy.fillna(parsed_iso)

    work["Date"] = parsed_iso
    work = work.dropna(subset=["Date"]).copy()

    if work["Date"].dt.tz is not None:
        work["Date"] = work["Date"].dt.tz_localize(None)

    work["Close"] = _clean_numeric_series(work["Close"])
    work = work.dropna(subset=["Close"]).copy()
    work = work[work["Close"] > 0].copy()

    for price_col in ("Open", "High", "Low"):
        if price_col in work.columns:
            work[price_col] = _clean_numeric_series(work[price_col]).fillna(work["Close"])
        else:
            work[price_col] = work["Close"]

    if "Volume" in work.columns:
        work["Volume"] = _clean_numeric_series(work["Volume"]).fillna(0.0).clip(lower=0.0)
    else:
        work["Volume"] = 0.0

    work = (
        work[["Date", "Open", "High", "Low", "Close", "Volume"]]
        .sort_values("Date", ascending=True)
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )

    if len(work) < 30:
        raise ValueError(f"Data valid terlalu sedikit ({len(work)} baris). Minimal diperlukan 30 hari bursa.")

    return work


def inspect_uploaded_csv(source: Path | str | bytes | IO[bytes] | Any) -> dict[str, Any]:
    """Read an uploaded CSV, detect separator, extract tickers, and group rows if multi-ticker."""
    raw_bytes, filename = _read_csv_bytes(source)
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    sep = _detect_separator(text)
    df_raw = pd.read_csv(io.StringIO(text), sep=sep)

    tickers = _extract_tickers_from_raw_df(df_raw, filename)
    ticker_col = next(
        (c for c in df_raw.columns if str(c).strip().lower() in ("ticker", "symbol", "kode", "emiten")),
        None,
    )
    return {
        "filename": filename,
        "separator": sep,
        "raw_df": df_raw,
        "tickers": tickers,
        "ticker_col": ticker_col,
    }


def parse_stock_csv(
    source: Path | str | bytes | IO[bytes] | Any,
    selected_ticker: str | None = None,
) -> pd.DataFrame:
    """Read and normalize CSV stock history from a file path, bytes, or uploaded buffer."""
    info = inspect_uploaded_csv(source)
    df_raw = info["raw_df"]
    ticker_col = info["ticker_col"]

    if selected_ticker and ticker_col is not None:
        target_norm = _normalize_ticker_symbol(selected_ticker)
        mask = df_raw[ticker_col].astype(str).apply(_normalize_ticker_symbol) == target_norm
        filtered = df_raw.loc[mask].copy()
        if not filtered.empty:
            df_raw = filtered

    return normalize_ohlcv_dataframe(df_raw)


def load_stock_data(
    ticker: str,
    period: str = "5y",
    uploaded_csv: Any = None,
    prefer_local: bool = False,
    base_dir: Path | str | None = None,
    uploaded_ticker: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load historical stock data dynamically from uploaded CSV, yfinance, or local workspace fallback."""
    if uploaded_csv is not None:
        df = parse_stock_csv(uploaded_csv, selected_ticker=uploaded_ticker)
        filename = getattr(uploaded_csv, "name", "file_csv_unggah.csv")
        return df, f"CSV Unggahan Pengguna ({filename})"

    local_path = find_local_csv(ticker, base_dir=base_dir)

    if prefer_local:
        if local_path is None:
            raise FileNotFoundError(f"Dataset lokal untuk {ticker} tidak ditemukan di workspace.")
        df = parse_stock_csv(local_path, selected_ticker=ticker)
        return df, f"Dataset Lokal Workspace ({local_path.name})"

    try:
        # Fast pre-check so offline environments fall back immediately instead of waiting on curl_cffi retries
        with socket.create_connection(("query1.finance.yahoo.com", 443), timeout=2):
            pass
        hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True, timeout=8)
        if hist is not None and not hist.empty:
            df = normalize_ohlcv_dataframe(hist)
            return df, f"Yahoo Finance (yfinance, periode {period})"
    except Exception as exc:
        if local_path is None:
            raise RuntimeError(
                f"Gagal mengunduh data {ticker} dari Yahoo Finance ({exc}) dan dataset lokal tidak tersedia."
            ) from exc

    if local_path is not None:
        df = parse_stock_csv(local_path, selected_ticker=ticker)
        return df, f"Fallback Dataset Lokal ({local_path.name})"

    raise RuntimeError(f"Data untuk {ticker} tidak tersedia dari Yahoo Finance maupun file lokal.")


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute MA20, MA50, and Daily Return (%) without mutating input DataFrame."""
    out = df.copy()
    out["MA20"] = out["Close"].rolling(window=20, min_periods=20).mean()
    out["MA50"] = out["Close"].rolling(window=50, min_periods=50).mean()
    out["Daily_Return"] = out["Close"].pct_change() * 100.0
    return out


def get_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Extract summary market statistics for top KPI cards."""
    work = df.sort_values("Date").reset_index(drop=True)
    if "Daily_Return" not in work.columns:
        work = add_technical_features(work)

    last_close = float(work["Close"].iloc[-1])
    prev_close = float(work["Close"].iloc[-2]) if len(work) >= 2 else last_close
    daily_change = last_close - prev_close
    daily_return = ((last_close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

    returns = work["Daily_Return"].dropna()
    mean_daily_return = float(returns.mean()) if not returns.empty else 0.0
    daily_volatility = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    annual_volatility = daily_volatility * float(np.sqrt(252))

    recent_52w = work.tail(252)
    high_52w = float(recent_52w["High"].max())
    low_52w = float(recent_52w["Low"].min())
    avg_volume_20d = float(work["Volume"].tail(20).mean())

    return {
        "start_date": pd.to_datetime(work["Date"].iloc[0]).strftime("%Y-%m-%d"),
        "last_date": pd.to_datetime(work["Date"].iloc[-1]).strftime("%Y-%m-%d"),
        "n_rows": int(len(work)),
        "last_close": last_close,
        "daily_change": daily_change,
        "daily_return": daily_return,
        "mean_daily_return": mean_daily_return,
        "daily_volatility": daily_volatility,
        "annual_volatility": annual_volatility,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "avg_volume_20d": avg_volume_20d,
    }
