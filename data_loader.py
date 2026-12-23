import argparse
import email.utils
import io
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

REQ_HEADERS = {"User-Agent": "ai-crypto-evolution-lab/2.0"}
OHLCV_COLS = ["open", "high", "low", "close", "volume"]
MICRO_COLS = ["quote_volume", "trade_count", "taker_buy_volume"]
FUND_RAW_COLS = [
    "quote_volume",
    "trade_count",
    "taker_buy_volume",
    "funding_rate",
    "has_real_funding",
    "open_interest",
    "ls_ratio",
    "fear_greed",
]
ALL_COLS = OHLCV_COLS + FUND_RAW_COLS

# New schema suffix so old Spot v1 cache CSVs are never mixed with Futures v2 data
CACHE_SCHEMA_VERSION = "v2_fut"

# In-memory registry populated by load_aligned_universe() so engine.py reads
# fundamental/orderflow columns seamlessly without modifying main.py
_FUND_REGISTRY: Dict[Tuple[str, int, int, int], Dict[str, np.ndarray]] = {}

# Public crypto RSS news feeds (used ONLY in live/paper intelligence mode, never leaked into backtest)
DEFAULT_NEWS_FEEDS = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
]

# Weighted keyword sentiment & event-shock lexicon for real-time news scoring
_BULL_KW = {
    "etf approved": 2.2,
    "approval": 1.1,
    "inflow": 1.3,
    "inflows": 1.3,
    "rate cut": 1.7,
    "dovish": 1.2,
    "all-time high": 1.4,
    "ath": 1.0,
    "breakout": 0.9,
    "surge": 0.8,
    "rally": 0.8,
    "adoption": 1.0,
    "accumulation": 1.1,
    "institutional": 0.9,
    "upgrade": 0.9,
    "partnership": 0.7,
    "treasury buy": 1.2,
    "stimulus": 1.3,
    "dismissed": 1.1,
    "settled": 0.5,
}
_BEAR_KW = {
    "hack": -2.5,
    "hacked": -2.5,
    "exploit": -2.4,
    "drained": -2.3,
    "rug pull": -2.5,
    "insolvent": -2.6,
    "bankruptcy": -2.6,
    "bankrupt": -2.6,
    "depeg": -2.4,
    "outage": -1.9,
    "halted": -2.0,
    "suspended": -1.7,
    "delist": -1.8,
    "delisted": -1.8,
    "sec lawsuit": -2.0,
    "lawsuit": -1.3,
    "ban": -1.8,
    "banned": -1.8,
    "crackdown": -1.5,
    "outflow": -1.2,
    "outflows": -1.2,
    "rate hike": -1.8,
    "hawkish": -1.3,
    "liquidation": -1.2,
    "liquidations": -1.2,
    "crash": -1.4,
    "plunge": -1.2,
    "dump": -1.1,
    "investigation": -1.2,
    "tariff": -1.0,
    "war": -1.4,
    "sanction": -1.4,
}
_SEVERE_SHOCK_KW = (
    "hack",
    "hacked",
    "exploit",
    "drained",
    "insolvent",
    "bankrupt",
    "bankruptcy",
    "depeg",
    "outage",
    "halted",
    "sec lawsuit",
    "emergency",
)
_MACRO_KW = ("fed", "fomc", "cpi", "inflation", "powell", "interest rate", "treasury", "tariff", "gdp", "jobs report")
_ASSET_KW = {
    "BTCUSDT": ("bitcoin", "btc", "spot btc", "microstrategy", "strategy"),
    "ETHUSDT": ("ethereum", "eth", "ether", "vitalik", "pectra", "l2", "blob"),
    "SOLUSDT": ("solana", "sol", "pump.fun", "jupiter", "phantom"),
}


def _epoch_ms_array(idx: pd.DatetimeIndex) -> np.ndarray:
    """Version-safe UTC epoch milliseconds (works identically across pandas 1.x/2.x/3.x)."""
    if idx.tz is None:
        utc_idx = idx.tz_localize("UTC")
    else:
        utc_idx = idx.tz_convert("UTC")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((utc_idx - epoch) // pd.Timedelta("1ms")).to_numpy(dtype=np.int64)


def _registry_key(symbol: str, timestamps: pd.DatetimeIndex) -> Tuple[str, int, int, int]:
    ms = _epoch_ms_array(timestamps)
    if len(ms) == 0:
        return (symbol, 0, 0, 0)
    return (symbol, int(len(ms)), int(ms[0]), int(ms[-1]))


def _align_asof_series(
    target_idx: pd.DatetimeIndex,
    src_series: Optional[pd.Series],
    shift_hours: float = 0.0,
    max_age_hours: Optional[float] = None,
) -> np.ndarray:
    """Strictly causal backward merge_asof using integer epoch-ms keys."""
    if src_series is None or src_series.empty or len(target_idx) == 0:
        return np.full(len(target_idx), np.nan, dtype=np.float64)
    s = pd.to_numeric(src_series, errors="coerce").dropna()
    if s.empty:
        return np.full(len(target_idx), np.nan, dtype=np.float64)
    s_idx = pd.DatetimeIndex(s.index)
    if s_idx.tz is None:
        s_idx = s_idx.tz_localize("UTC")
    else:
        s_idx = s_idx.tz_convert("UTC")
    if shift_hours != 0.0:
        s_idx = s_idx + pd.Timedelta(hours=shift_hours)
    s = pd.Series(s.values.astype(np.float64), index=s_idx)
    s = s[~s.index.duplicated(keep="last")].sort_index()

    left = pd.DataFrame({"_ts": _epoch_ms_array(target_idx)})
    right = pd.DataFrame({"_ts": _epoch_ms_array(s.index), "_val": s.values})
    right = right.sort_values("_ts")
    tol = int(max_age_hours * 3600 * 1000) if max_age_hours is not None else None
    merged = pd.merge_asof(left, right, on="_ts", direction="backward", tolerance=tol)
    return merged["_val"].to_numpy(dtype=np.float64)


def _detect_ts_unit(series: pd.Series) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return "ms"
    sample = float(clean.iloc[0])
    if sample > 1e17:
        return "ns"
    if sample > 1e14:
        return "us"
    if sample > 1e11:
        return "ms"
    return "s"


def _month_list(start_dt: datetime, end_dt: datetime) -> List[Tuple[int, int]]:
    months = []
    cur = datetime(start_dt.year, start_dt.month, 1, tzinfo=timezone.utc)
    limit = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    while cur < limit:
        months.append((cur.year, cur.month))
        if cur.month == 12:
            cur = datetime(cur.year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            cur = datetime(cur.year, cur.month + 1, 1, tzinfo=timezone.utc)
    return months


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    cols_keep = OHLCV_COLS + [c for c in MICRO_COLS if c in df.columns]
    if df.empty:
        return pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)
    df = df.copy()
    df = df[~df.index.isna()]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    for col in OHLCV_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=OHLCV_COLS)
    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    df = df[
        (df["high"] >= df[["open", "close"]].max(axis=1) * 0.9999)
        & (df["low"] <= df[["open", "close"]].min(axis=1) * 1.0001)
    ]
    df["high"] = np.maximum(df["high"], df[["open", "close"]].max(axis=1))
    df["low"] = np.minimum(df["low"], df[["open", "close"]].min(axis=1))

    # Microstructure columns (quote_volume, trade_count, taker_buy_volume)
    if "quote_volume" not in df.columns:
        df["quote_volume"] = df["close"] * df["volume"]
    else:
        qv = pd.to_numeric(df["quote_volume"], errors="coerce")
        df["quote_volume"] = qv.where(qv >= 0, np.nan)
    if "trade_count" not in df.columns:
        df["trade_count"] = np.nan
    else:
        tc = pd.to_numeric(df["trade_count"], errors="coerce")
        df["trade_count"] = tc.where(tc >= 0, np.nan)
    if "taker_buy_volume" not in df.columns:
        df["taker_buy_volume"] = np.nan
    else:
        tb = pd.to_numeric(df["taker_buy_volume"], errors="coerce")
        df["taker_buy_volume"] = tb.clip(lower=0.0, upper=df["volume"].clip(lower=0.0))

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "timestamp"
    return df[OHLCV_COLS + MICRO_COLS]


def _parse_binance_kline_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    df_raw = pd.read_csv(io.BytesIO(raw_bytes), header=None, low_memory=False)
    if df_raw.empty:
        return pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)

    first_val = str(df_raw.iloc[0, 0]).strip().lower()
    if not first_val.replace(".", "", 1).isdigit():
        df_raw = df_raw.iloc[1:].reset_index(drop=True)
    if df_raw.empty or df_raw.shape[1] < 6:
        return pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)

    ts = pd.to_numeric(df_raw.iloc[:, 0], errors="coerce")
    unit = _detect_ts_unit(ts)
    idx = pd.to_datetime(ts, unit=unit, utc=True)

    payload = {
        "open": pd.to_numeric(df_raw.iloc[:, 1], errors="coerce").values,
        "high": pd.to_numeric(df_raw.iloc[:, 2], errors="coerce").values,
        "low": pd.to_numeric(df_raw.iloc[:, 3], errors="coerce").values,
        "close": pd.to_numeric(df_raw.iloc[:, 4], errors="coerce").values,
        "volume": pd.to_numeric(df_raw.iloc[:, 5], errors="coerce").values,
    }
    if df_raw.shape[1] >= 10:
        payload["quote_volume"] = pd.to_numeric(df_raw.iloc[:, 7], errors="coerce").values
        payload["trade_count"] = pd.to_numeric(df_raw.iloc[:, 8], errors="coerce").values
        payload["taker_buy_volume"] = pd.to_numeric(df_raw.iloc[:, 9], errors="coerce").values
    return _clean_ohlcv(pd.DataFrame(payload, index=idx))


def _fetch_zip_df(url: str, parser_fn, timeout: int = 20):
    for attempt in range(2):
        try:
            r = requests.get(url, headers=REQ_HEADERS, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                    if not csv_names:
                        return None
                    return parser_fn(zf.read(csv_names[0]))
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None


def _fetch_binance_vision_klines(
    market: str, symbol: str, interval: str, start_dt: datetime, end_dt: datetime
) -> pd.DataFrame:
    """market in ('futures/um', 'spot')."""
    months = _month_list(start_dt, end_dt)
    urls = [
        f"https://data.binance.vision/data/{market}/monthly/klines/"
        f"{symbol}/{interval}/{symbol}-{interval}-{y:04d}-{m:02d}.zip"
        for (y, m) in months
    ]
    tail_start = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    cur_day = tail_start
    while cur_day.date() < end_dt.date():
        urls.append(
            f"https://data.binance.vision/data/{market}/daily/klines/"
            f"{symbol}/{interval}/{symbol}-{interval}-{cur_day.year:04d}-{cur_day.month:02d}-{cur_day.day:02d}.zip"
        )
        cur_day += timedelta(days=1)

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_zip_df, u, _parse_binance_kline_csv_bytes) for u in urls]
        for fut in as_completed(futs):
            df = fut.result()
            if df is not None and not df.empty:
                frames.append(df)

    if not frames:
        return pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)
    merged = _clean_ohlcv(pd.concat(frames))
    return merged.loc[(merged.index >= start_dt) & (merged.index <= end_dt)]


def _fetch_binance_rest_klines(
    base_url: str, path: str, symbol: str, interval: str, start_dt: datetime, end_dt: datetime
) -> pd.DataFrame:
    rows = []
    cur_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    while cur_ms < end_ms:
        try:
            r = requests.get(
                f"{base_url}{path}",
                params={
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": cur_ms,
                    "endTime": end_ms,
                    "limit": 1000,
                },
                headers=REQ_HEADERS,
                timeout=15,
            )
            if r.status_code != 200:
                break
            data = r.json()
            if not data or not isinstance(data, list):
                break
            rows.extend(data)
            last_ms = int(data[-1][0])
            if last_ms <= cur_ms:
                break
            cur_ms = last_ms + 1
            if len(data) < 1000:
                break
            time.sleep(0.05)
        except Exception:
            break
    if not rows:
        return pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)
    df = pd.DataFrame(
        {
            "open": [float(x[1]) for x in rows],
            "high": [float(x[2]) for x in rows],
            "low": [float(x[3]) for x in rows],
            "close": [float(x[4]) for x in rows],
            "volume": [float(x[5]) for x in rows],
            "quote_volume": [float(x[7]) if len(x) > 7 else np.nan for x in rows],
            "trade_count": [float(x[8]) if len(x) > 8 else np.nan for x in rows],
            "taker_buy_volume": [float(x[9]) if len(x) > 9 else np.nan for x in rows],
        },
        index=pd.to_datetime([int(x[0]) for x in rows], unit="ms", utc=True),
    )
    return _clean_ohlcv(df)


def _fetch_bybit_rest_klines(
    symbol: str, interval: str, start_dt: datetime, end_dt: datetime, category: str = "linear"
) -> pd.DataFrame:
    iv_map = {"15m": "15", "30m": "30", "1h": "60", "2h": "120", "4h": "240"}
    bybit_iv = iv_map.get(interval, "60")
    step_ms = int(bybit_iv) * 60 * 1000
    rows = []
    cur_end = int(end_dt.timestamp() * 1000)
    start_ms = int(start_dt.timestamp() * 1000)
    while cur_end > start_ms:
        try:
            r = requests.get(
                "https://api.bybit.com/v5/market/kline",
                params={"category": category, "symbol": symbol, "interval": bybit_iv, "end": cur_end, "limit": 1000},
                headers=REQ_HEADERS,
                timeout=15,
            )
            if r.status_code != 200:
                break
            batch = r.json().get("result", {}).get("list", [])
            if not batch:
                break
            rows.extend(batch)
            oldest = min(int(x[0]) for x in batch)
            if oldest >= cur_end:
                break
            cur_end = oldest - step_ms
            if len(batch) < 200:
                break
            time.sleep(0.05)
        except Exception:
            break
    if not rows:
        return pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)
    df = pd.DataFrame(
        {
            "open": [float(x[1]) for x in rows],
            "high": [float(x[2]) for x in rows],
            "low": [float(x[3]) for x in rows],
            "close": [float(x[4]) for x in rows],
            "volume": [float(x[5]) for x in rows],
            "quote_volume": [float(x[6]) if len(x) > 6 else np.nan for x in rows],
            "trade_count": [np.nan] * len(rows),
            "taker_buy_volume": [np.nan] * len(rows),
        },
        index=pd.to_datetime([int(x[0]) for x in rows], unit="ms", utc=True),
    )
    df = _clean_ohlcv(df)
    return df.loc[(df.index >= start_dt) & (df.index <= end_dt)]


def _fetch_okx_rest_klines(
    symbol: str, interval: str, start_dt: datetime, end_dt: datetime, is_swap: bool = True
) -> pd.DataFrame:
    if not symbol.endswith("USDT"):
        return pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)
    base = symbol[:-4]
    inst_id = f"{base}-USDT-SWAP" if is_swap else f"{base}-USDT"
    iv_map = {"15m": "15m", "30m": "30m", "1h": "1H", "2h": "2H", "4h": "4H"}
    okx_iv = iv_map.get(interval, "1H")
    rows = []
    cur_after = int(end_dt.timestamp() * 1000)
    start_ms = int(start_dt.timestamp() * 1000)
    while cur_after > start_ms:
        try:
            r = requests.get(
                "https://www.okx.com/api/v5/market/history-candles",
                params={"instId": inst_id, "bar": okx_iv, "after": str(cur_after), "limit": "100"},
                headers=REQ_HEADERS,
                timeout=15,
            )
            if r.status_code != 200:
                break
            batch = r.json().get("data", [])
            if not batch:
                break
            rows.extend(batch)
            oldest = min(int(x[0]) for x in batch)
            if oldest >= cur_after:
                break
            cur_after = oldest
            time.sleep(0.06)
        except Exception:
            break
    if not rows:
        return pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)
    # OKX candle: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
    df = pd.DataFrame(
        {
            "open": [float(x[1]) for x in rows],
            "high": [float(x[2]) for x in rows],
            "low": [float(x[3]) for x in rows],
            "close": [float(x[4]) for x in rows],
            "volume": [float(x[6]) if len(x) > 6 and is_swap else float(x[5]) for x in rows],
            "quote_volume": [float(x[7]) if len(x) > 7 else np.nan for x in rows],
            "trade_count": [np.nan] * len(rows),
            "taker_buy_volume": [np.nan] * len(rows),
        },
        index=pd.to_datetime([int(x[0]) for x in rows], unit="ms", utc=True),
    )
    df = _clean_ohlcv(df)
    return df.loc[(df.index >= start_dt) & (df.index <= end_dt)]


def _parse_funding_csv_bytes(raw_bytes: bytes) -> pd.Series:
    df_raw = pd.read_csv(io.BytesIO(raw_bytes), header=None, low_memory=False)
    if df_raw.empty:
        return pd.Series(dtype=np.float64)

    first_val = str(df_raw.iloc[0, 0]).strip().lower()
    if not first_val.replace(".", "", 1).isdigit():
        cols = [str(x).strip().lower() for x in df_raw.iloc[0].tolist()]
        df_raw = df_raw.iloc[1:].reset_index(drop=True)
        df_raw.columns = cols
        ts_col = next((c for c in cols if "time" in c), cols[0])
        rate_col = next((c for c in cols if "rate" in c), cols[-1])
        ts_raw = pd.to_numeric(df_raw[ts_col], errors="coerce")
        rate_raw = pd.to_numeric(df_raw[rate_col], errors="coerce")
    else:
        ts_raw = pd.to_numeric(df_raw.iloc[:, 0], errors="coerce")
        rate_raw = pd.to_numeric(df_raw.iloc[:, -1], errors="coerce")

    if ts_raw.dropna().empty:
        return pd.Series(dtype=np.float64)
    unit = _detect_ts_unit(ts_raw)
    idx = pd.to_datetime(ts_raw, unit=unit, utc=True).round("min")
    s = pd.Series(rate_raw.values, index=idx, name="funding_rate").dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _fetch_funding_history(symbol: str, start_dt: datetime, end_dt: datetime) -> pd.Series:
    """Download 5y historical 8h funding rates from Binance Futures Vision + REST tail."""
    months = _month_list(start_dt, end_dt)
    urls = [
        f"https://data.binance.vision/data/futures/um/monthly/fundingRate/"
        f"{symbol}/{symbol}-fundingRate-{y:04d}-{m:02d}.zip"
        for (y, m) in months
    ]
    parts: List[pd.Series] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_zip_df, u, _parse_funding_csv_bytes) for u in urls]
        for fut in as_completed(futs):
            ser = fut.result()
            if ser is not None and not ser.empty:
                parts.append(ser)

    # REST tail for current incomplete month (with Bybit/OKX fallback for US IPs)
    tail_start = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    tail = _fetch_funding_rest_tail(symbol, tail_start, end_dt)
    if not tail.empty:
        parts.append(tail)

    if not parts:
        # Full fallback if Binance Vision funding archive unreachable
        return _fetch_funding_rest_tail(symbol, max(start_dt, end_dt - timedelta(days=90)), end_dt)

    merged = pd.concat(parts).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    return merged.loc[(merged.index >= start_dt - timedelta(days=2)) & (merged.index <= end_dt)]


def _fetch_funding_rest_tail(symbol: str, start_dt: datetime, end_dt: datetime) -> pd.Series:
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    # 1. Binance Futures REST
    try:
        rows = []
        cur = start_ms
        while cur < end_ms:
            r = requests.get(
                "https://fapi.binance.com/fapi/v1/fundingRate",
                params={"symbol": symbol, "startTime": cur, "endTime": end_ms, "limit": 1000},
                headers=REQ_HEADERS,
                timeout=10,
            )
            if r.status_code != 200:
                break
            batch = r.json()
            if not batch or not isinstance(batch, list):
                break
            rows.extend(batch)
            last_t = int(batch[-1]["fundingTime"])
            if last_t <= cur or len(batch) < 1000:
                break
            cur = last_t + 1
        if rows:
            idx = pd.to_datetime([int(x["fundingTime"]) for x in rows], unit="ms", utc=True).round("min")
            s = pd.Series([float(x["fundingRate"]) for x in rows], index=idx, name="funding_rate")
            return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        pass

    # 2. Bybit Linear REST fallback
    try:
        r = requests.get(
            "https://api.bybit.com/v5/market/funding/history",
            params={"category": "linear", "symbol": symbol, "limit": 200},
            headers=REQ_HEADERS,
            timeout=10,
        )
        if r.status_code == 200:
            batch = r.json().get("result", {}).get("list", [])
            if batch:
                idx = pd.to_datetime([int(x["fundingRateTimestamp"]) for x in batch], unit="ms", utc=True).round("min")
                s = pd.Series([float(x["fundingRate"]) for x in batch], index=idx, name="funding_rate")
                return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        pass

    # 3. OKX Swap REST fallback
    if symbol.endswith("USDT"):
        try:
            inst_id = f"{symbol[:-4]}-USDT-SWAP"
            r = requests.get(
                "https://www.okx.com/api/v5/public/funding-rate-history",
                params={"instId": inst_id, "limit": "100"},
                headers=REQ_HEADERS,
                timeout=10,
            )
            if r.status_code == 200:
                batch = r.json().get("data", [])
                if batch:
                    idx = pd.to_datetime([int(x["fundingTime"]) for x in batch], unit="ms", utc=True).round("min")
                    s = pd.Series([float(x["fundingRate"]) for x in batch], index=idx, name="funding_rate")
                    return s[~s.index.duplicated(keep="last")].sort_index()
        except Exception:
            pass

    return pd.Series(dtype=np.float64)


def _parse_metrics_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    df_raw = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    if df_raw.empty:
        return pd.DataFrame(columns=["open_interest", "ls_ratio"])
    cols = {c.lower().strip(): c for c in df_raw.columns}
    ts_col = cols.get("create_time")
    oi_col = cols.get("sum_open_interest")
    ls_col = cols.get("count_toptrader_long_short_ratio") or cols.get("count_long_short_ratio")
    if not ts_col or (not oi_col and not ls_col):
        return pd.DataFrame(columns=["open_interest", "ls_ratio"])
    idx = pd.to_datetime(df_raw[ts_col], utc=True, errors="coerce")
    out = pd.DataFrame(
        {
            "open_interest": pd.to_numeric(df_raw[oi_col], errors="coerce").values if oi_col else np.nan,
            "ls_ratio": pd.to_numeric(df_raw[ls_col], errors="coerce").values if ls_col else np.nan,
        },
        index=idx,
    )
    out = out[~out.index.isna()].sort_index()
    # Resample strictly causally: label='right' ensures an hour's value is visible only after the hour closes
    hourly = out.resample("1h", closed="left", label="right").last()
    return hourly.dropna(how="all")


def _fetch_recent_metrics(symbol: str, end_dt: datetime, days: int) -> pd.DataFrame:
    """Download recent daily OI / Long-Short Ratio metrics from Binance Vision (fast bounded window)."""
    if days <= 0:
        return pd.DataFrame(columns=["open_interest", "ls_ratio"])
    urls = []
    for d in range(1, days + 1):
        day_dt = end_dt - timedelta(days=d)
        urls.append(
            f"https://data.binance.vision/data/futures/um/daily/metrics/"
            f"{symbol}/{symbol}-metrics-{day_dt.year:04d}-{day_dt.month:02d}-{day_dt.day:02d}.zip"
        )
    parts: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_zip_df, u, _parse_metrics_csv_bytes, 12) for u in urls]
        for fut in as_completed(futs):
            df = fut.result()
            if df is not None and not df.empty:
                parts.append(df)

    if not parts:
        # Lightweight Bybit Linear OI fallback (last ~200h)
        try:
            r = requests.get(
                "https://api.bybit.com/v5/market/open-interest",
                params={"category": "linear", "symbol": symbol, "intervalTime": "1h", "limit": 200},
                headers=REQ_HEADERS,
                timeout=10,
            )
            if r.status_code == 200:
                batch = r.json().get("result", {}).get("list", [])
                if batch:
                    idx = pd.to_datetime([int(x["timestamp"]) for x in batch], unit="ms", utc=True) + pd.Timedelta(hours=1)
                    return pd.DataFrame(
                        {"open_interest": [float(x["openInterest"]) for x in batch], "ls_ratio": np.nan},
                        index=idx,
                    ).sort_index()
        except Exception:
            pass
        return pd.DataFrame(columns=["open_interest", "ls_ratio"])

    merged = pd.concat(parts).sort_index()
    return merged[~merged.index.duplicated(keep="last")]


def _fetch_fear_greed_history() -> pd.Series:
    """Historical Crypto Fear & Greed Index (0..100). Caller lags by +24h for strict zero lookahead."""
    try:
        r = requests.get(
            "https://api.alternative.me/fng/?limit=2200&format=json",
            headers=REQ_HEADERS,
            timeout=12,
        )
        if r.status_code != 200:
            return pd.Series(dtype=np.float64)
        rows = r.json().get("data", [])
        if not rows:
            return pd.Series(dtype=np.float64)
        idx = pd.to_datetime([int(x["timestamp"]) for x in rows], unit="s", utc=True)
        vals = [float(x["value"]) for x in rows]
        s = pd.Series(vals, index=idx, name="fear_greed").dropna()
        return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        return pd.Series(dtype=np.float64)


def _fetch_vision_wrap(market: str, symbol: str, interval: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    df = _fetch_binance_vision_klines(market, symbol, interval, start_dt, end_dt)
    if not df.empty and (end_dt - df.index[-1]) > timedelta(hours=6):
        rest_base = "https://fapi.binance.com" if market == "futures/um" else "https://api.binance.com"
        rest_path = "/fapi/v1/klines" if market == "futures/um" else "/api/v3/klines"
        tail = _fetch_binance_rest_klines(rest_base, rest_path, symbol, interval, df.index[-1] + timedelta(seconds=1), end_dt)
        if not tail.empty:
            df = _clean_ohlcv(pd.concat([df, tail]))
    return df


def _attach_fundamental_columns(
    df: pd.DataFrame,
    funding_ser: pd.Series,
    metrics_df: pd.DataFrame,
    fg_ser: pd.Series,
) -> pd.DataFrame:
    out = df.copy()
    idx = out.index

    # 1. Real historical 8h funding rate (strictly backward-matched to settled calc_time <= bar open)
    f_vals = _align_asof_series(idx, funding_ser, shift_hours=0.0, max_age_hours=16.0)
    has_f = np.isfinite(f_vals).astype(np.float64)
    out["funding_rate"] = np.where(np.isfinite(f_vals), f_vals, 0.0001)
    out["has_real_funding"] = has_f

    # 2. Recent OI & Top-Trader L/S Ratio (already labeled 'right' so zero intra-hour peek)
    if metrics_df is not None and not metrics_df.empty:
        out["open_interest"] = _align_asof_series(idx, metrics_df["open_interest"], shift_hours=0.0, max_age_hours=6.0)
        out["ls_ratio"] = _align_asof_series(idx, metrics_df["ls_ratio"], shift_hours=0.0, max_age_hours=6.0)
    else:
        out["open_interest"] = np.nan
        out["ls_ratio"] = np.nan

    # 3. Fear & Greed strictly lagged by +24h so bar t ONLY sees already-completed yesterday's value
    out["fear_greed"] = _align_asof_series(idx, fg_ser, shift_hours=24.0, max_age_hours=72.0)
    return out[ALL_COLS]


def extract_fundamental_dict(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Extract raw fundamental/orderflow columns as float64 numpy arrays."""
    n = len(df)
    out: Dict[str, np.ndarray] = {}
    for col in FUND_RAW_COLS:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        elif col == "has_real_funding":
            out[col] = np.zeros(n, dtype=np.float64)
        elif col == "funding_rate":
            out[col] = np.full(n, 0.0001, dtype=np.float64)
        else:
            out[col] = np.full(n, np.nan, dtype=np.float64)
    return out


def get_fundamental_arrays(
    symbol: str, timestamps: pd.DatetimeIndex, cache_dir: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """Retrieve aligned fundamental/orderflow arrays for engine.py."""
    key = _registry_key(symbol, timestamps)
    if key in _FUND_REGISTRY:
        return _FUND_REGISTRY[key]

    # Disk fallback if simulate_strategy is invoked standalone in another process
    if cache_dir and os.path.isdir(cache_dir):
        for fname in sorted(os.listdir(cache_dir)):
            if fname.startswith(f"{symbol}_") and fname.endswith(f"_{CACHE_SCHEMA_VERSION}.csv"):
                try:
                    cached = pd.read_csv(os.path.join(cache_dir, fname), index_col="timestamp", parse_dates=True)
                    if cached.index.tz is None:
                        cached.index = cached.index.tz_localize("UTC")
                    else:
                        cached.index = cached.index.tz_convert("UTC")
                    aligned = cached.reindex(timestamps)
                    return extract_fundamental_dict(aligned)
                except Exception:
                    continue

    # Safe neutral fallback if cache unavailable
    n = len(timestamps)
    return {
        "quote_volume": np.full(n, np.nan, dtype=np.float64),
        "trade_count": np.full(n, np.nan, dtype=np.float64),
        "taker_buy_volume": np.full(n, np.nan, dtype=np.float64),
        "funding_rate": np.full(n, 0.0001, dtype=np.float64),
        "has_real_funding": np.zeros(n, dtype=np.float64),
        "open_interest": np.full(n, np.nan, dtype=np.float64),
        "ls_ratio": np.full(n, np.nan, dtype=np.float64),
        "fear_greed": np.full(n, np.nan, dtype=np.float64),
    }


def load_symbol_data(
    symbol: str,
    interval: str,
    years: int,
    cache_dir: str,
    fg_ser: Optional[pd.Series] = None,
    metrics_days: Optional[int] = None,
) -> Tuple[pd.DataFrame, str]:
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{symbol}_{interval}_{years}y_{CACHE_SCHEMA_VERSION}.csv")

    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=int(years * 365.25))
    bpd = {"15m": 96, "30m": 48, "1h": 24, "2h": 12, "4h": 6}.get(interval, 24)
    min_expected_bars = int(years * 365 * bpd * 0.70)

    if os.path.exists(cache_path):
        age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600.0
        if age_hours < 48.0:
            try:
                cached = pd.read_csv(cache_path, index_col="timestamp", parse_dates=True)
                if cached.index.tz is None:
                    cached.index = cached.index.tz_localize("UTC")
                if all(c in cached.columns for c in ALL_COLS) and len(cached) >= min_expected_bars:
                    cached = cached[~cached.index.duplicated(keep="last")].sort_index()
                    f_cov = 100.0 * float(np.mean(cached["has_real_funding"].values > 0.5))
                    print(f"[DATA] Loaded {symbol} (v2 Futures) from cache ({len(cached):,} bars, funding cov {f_cov:.0f}%)")
                    return cached[ALL_COLS], "cache(futures_v2)"
            except Exception:
                pass

    providers = [
        ("data.binance.vision/futures_um", lambda: _fetch_vision_wrap("futures/um", symbol, interval, start_dt, end_dt)),
        ("api.bybit.com/linear", lambda: _fetch_bybit_rest_klines(symbol, interval, start_dt, end_dt, "linear")),
        ("www.okx.com/swap", lambda: _fetch_okx_rest_klines(symbol, interval, start_dt, end_dt, True)),
        ("data.binance.vision/spot_fallback", lambda: _fetch_vision_wrap("spot", symbol, interval, start_dt, end_dt)),
        ("api.binance.us/spot_fallback", lambda: _fetch_binance_rest_klines("https://api.binance.us", "/api/v3/klines", symbol, interval, start_dt, end_dt)),
    ]

    best_df = pd.DataFrame(columns=OHLCV_COLS + MICRO_COLS)
    best_src = "none"
    for name, fn in providers:
        print(f"[DATA] Trying {name} for {symbol} ({interval}, {years}y)...")
        df = fn()
        if len(df) > len(best_df):
            best_df = df
            best_src = name
        if len(df) >= min_expected_bars:
            break

    if len(best_df) < 1000:
        raise RuntimeError(f"Insufficient historical data for {symbol} ({len(best_df)} bars from {best_src}).")

    print(f"[DATA] Fetching historical 8h funding rates for {symbol}...")
    funding_ser = _fetch_funding_history(symbol, best_df.index[0].to_pydatetime(), end_dt)

    if metrics_days is None:
        metrics_days = int(os.getenv("METRICS_DAYS", "30"))
    print(f"[DATA] Fetching recent {metrics_days}d OI / Long-Short metrics for {symbol}...")
    metrics_df = _fetch_recent_metrics(symbol, end_dt, metrics_days)

    if fg_ser is None:
        fg_ser = _fetch_fear_greed_history()

    enriched = _attach_fundamental_columns(best_df, funding_ser, metrics_df, fg_ser)
    enriched.to_csv(cache_path)

    f_cov = 100.0 * float(np.mean(enriched["has_real_funding"].values > 0.5))
    tb_cov = 100.0 * float(np.mean(np.isfinite(enriched["taker_buy_volume"].values)))
    fg_cov = 100.0 * float(np.mean(np.isfinite(enriched["fear_greed"].values)))
    print(
        f"[DATA] {symbol}: {len(enriched):,} bars from {best_src} | "
        f"Funding={f_cov:.0f}% | Orderflow={tb_cov:.0f}% | F&G={fg_cov:.0f}% | "
        f"({enriched.index[0].strftime('%Y-%m-%d')} -> {enriched.index[-1].strftime('%Y-%m-%d')})"
    )
    return enriched, best_src


# ---------------------------------------------------------------------------
# LIVE MARKET TELEMETRY & REAL-TIME NEWS SENTIMENT (Strictly Live/Paper Only)
# ---------------------------------------------------------------------------

def _fetch_live_symbol_snapshot(symbol: str) -> Dict[str, Any]:
    """Fetch real-time ticker, mark/funding, OI, and top-20 orderbook imbalance."""
    snap: Dict[str, Any] = {
        "symbol": symbol,
        "source": "unavailable",
        "last_price": None,
        "mark_price": None,
        "funding_rate": None,
        "open_interest": None,
        "volume_24h_usd": None,
        "price_change_24h_pct": None,
        "orderbook_imbalance": None,  # [-1, +1]; >0 means stronger bid wall
    }

    # 1. Bybit Linear (works reliably on US GitHub Actions runners)
    try:
        rt = requests.get(
            "https://api.bybit.com/v5/market/tickers",
            params={"category": "linear", "symbol": symbol},
            headers=REQ_HEADERS,
            timeout=8,
        )
        if rt.status_code == 200:
            items = rt.json().get("result", {}).get("list", [])
            if items:
                it = items[0]
                snap["source"] = "bybit_linear"
                snap["last_price"] = float(it.get("lastPrice", 0) or 0)
                snap["mark_price"] = float(it.get("markPrice", 0) or 0)
                snap["funding_rate"] = float(it.get("fundingRate", 0) or 0)
                snap["open_interest"] = float(it.get("openInterest", 0) or 0)
                snap["volume_24h_usd"] = float(it.get("turnover24h", 0) or 0)
                snap["price_change_24h_pct"] = round(float(it.get("price24hPcnt", 0) or 0) * 100.0, 2)
        rb = requests.get(
            "https://api.bybit.com/v5/market/orderbook",
            params={"category": "linear", "symbol": symbol, "limit": 25},
            headers=REQ_HEADERS,
            timeout=8,
        )
        if rb.status_code == 200:
            res = rb.json().get("result", {})
            bid_vol = sum(float(x[1]) for x in res.get("b", [])[:20])
            ask_vol = sum(float(x[1]) for x in res.get("a", [])[:20])
            tot = bid_vol + ask_vol
            if tot > 0:
                snap["orderbook_imbalance"] = round((bid_vol - ask_vol) / tot, 4)
        if snap["last_price"]:
            return snap
    except Exception:
        pass

    # 2. OKX Swap fallback
    if symbol.endswith("USDT"):
        inst_id = f"{symbol[:-4]}-USDT-SWAP"
        try:
            rt = requests.get(
                "https://www.okx.com/api/v5/market/ticker",
                params={"instId": inst_id},
                headers=REQ_HEADERS,
                timeout=8,
            )
            if rt.status_code == 200:
                data = rt.json().get("data", [])
                if data:
                    it = data[0]
                    last = float(it.get("last", 0) or 0)
                    op24 = float(it.get("open24h", 0) or 0)
                    snap["source"] = "okx_swap"
                    snap["last_price"] = last
                    snap["volume_24h_usd"] = float(it.get("volCcy24h", 0) or 0) * last
                    if op24 > 0:
                        snap["price_change_24h_pct"] = round((last - op24) / op24 * 100.0, 2)
            rf = requests.get(
                "https://www.okx.com/api/v5/public/funding-rate",
                params={"instId": inst_id},
                headers=REQ_HEADERS,
                timeout=8,
            )
            if rf.status_code == 200:
                fd = rf.json().get("data", [])
                if fd:
                    snap["funding_rate"] = float(fd[0].get("fundingRate", 0) or 0)
            rb = requests.get(
                "https://www.okx.com/api/v5/market/books",
                params={"instId": inst_id, "sz": "20"},
                headers=REQ_HEADERS,
                timeout=8,
            )
            if rb.status_code == 200:
                bd = rb.json().get("data", [])
                if bd:
                    bid_vol = sum(float(x[1]) for x in bd[0].get("bids", [])[:20])
                    ask_vol = sum(float(x[1]) for x in bd[0].get("asks", [])[:20])
                    if (bid_vol + ask_vol) > 0:
                        snap["orderbook_imbalance"] = round((bid_vol - ask_vol) / (bid_vol + ask_vol), 4)
            if snap["last_price"]:
                return snap
        except Exception:
            pass

    # 3. Binance Futures fallback (may return 451 from US IPs)
    try:
        rp = requests.get(
            "https://fapi.binance.com/fapi/v1/premiumIndex",
            params={"symbol": symbol},
            headers=REQ_HEADERS,
            timeout=6,
        )
        if rp.status_code == 200:
            it = rp.json()
            snap["source"] = "binance_futures"
            snap["mark_price"] = float(it.get("markPrice", 0) or 0)
            snap["last_price"] = snap["mark_price"]
            snap["funding_rate"] = float(it.get("lastFundingRate", 0) or 0)
    except Exception:
        pass

    return snap


def _score_headline(title: str) -> Tuple[float, bool]:
    txt = re.sub(r"\s+", " ", title.lower())
    score = 0.0
    for kw, w in _BULL_KW.items():
        if kw in txt:
            score += w
    for kw, w in _BEAR_KW.items():
        if kw in txt:
            score += w
    shock = any(kw in txt for kw in _SEVERE_SHOCK_KW)
    return max(-3.0, min(3.0, score)), shock


def fetch_realtime_news_sentiment(symbols: List[str], max_items_per_feed: int = 20) -> Dict[str, Any]:
    """Fetch public crypto RSS feeds and compute recency-decayed sentiment & shock flags."""
    now = datetime.now(timezone.utc)
    asset_scores: Dict[str, float] = {s: 0.0 for s in symbols}
    asset_weights: Dict[str, float] = {s: 0.0 for s in symbols}
    asset_shock: Dict[str, bool] = {s: False for s in symbols}
    macro_score_sum = 0.0
    macro_w_sum = 0.0
    macro_shock = False
    headlines: List[Dict[str, Any]] = []
    feeds_ok: List[str] = []

    for feed_name, url in DEFAULT_NEWS_FEEDS:
        try:
            r = requests.get(url, headers=REQ_HEADERS, timeout=8)
            if r.status_code != 200:
                continue
            root = ET.fromstring(r.content)
            items = root.findall(".//item")[:max_items_per_feed]
            if not items:
                continue
            feeds_ok.append(feed_name)
            for item in items:
                title = (item.findtext("title") or "").strip()
                pub_raw = (item.findtext("pubDate") or "").strip()
                link = (item.findtext("link") or "").strip()
                if not title:
                    continue
                age_h = 6.0
                if pub_raw:
                    try:
                        dt = email.utils.parsedate_to_datetime(pub_raw)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        age_h = max(0.0, (now - dt.astimezone(timezone.utc)).total_seconds() / 3600.0)
                    except Exception:
                        age_h = 6.0
                # Ignore stale headlines older than 48h
                if age_h > 48.0:
                    continue
                decay = math.exp(-age_h / 12.0)
                raw_score, is_shock = _score_headline(title)
                if raw_score == 0.0 and not is_shock:
                    continue
                low = title.lower()
                is_macro = any(k in low for k in _MACRO_KW)
                matched_syms = []
                for sym in symbols:
                    kws = _ASSET_KW.get(sym, (sym.replace("USDT", "").lower(),))
                    if any(re.search(rf"\b{re.escape(k)}\b", low) for k in kws):
                        matched_syms.append(sym)
                        asset_scores[sym] += raw_score * decay
                        asset_weights[sym] += decay
                        if is_shock and age_h <= 12.0:
                            asset_shock[sym] = True
                if is_macro:
                    macro_score_sum += raw_score * decay
                    macro_w_sum += decay
                    if is_shock and age_h <= 8.0:
                        macro_shock = True
                headlines.append(
                    {
                        "source": feed_name,
                        "age_hours": round(age_h, 1),
                        "score": round(raw_score, 2),
                        "shock": is_shock,
                        "assets": matched_syms if matched_syms else (["MACRO"] if is_macro else ["GENERAL"]),
                        "title": title[:160],
                        "link": link[:220],
                    }
                )
        except Exception:
            continue

    macro_norm = round(max(-1.0, min(1.0, (macro_score_sum / max(macro_w_sum, 1.0)) / 2.0)), 3)
    per_symbol: Dict[str, Any] = {}
    for sym in symbols:
        s_norm = (asset_scores[sym] / max(asset_weights[sym], 1.0)) / 2.0
        blended = max(-1.0, min(1.0, 0.7 * s_norm + 0.3 * macro_norm))
        # Risk multiplier recommendation for live/paper entries
        if asset_shock[sym]:
            risk_mult = 0.0  # Halt new entries on fresh asset hack/exploit/outage
        elif macro_shock or abs(macro_norm) > 0.65:
            risk_mult = 0.5
        elif blended < -0.55:
            risk_mult = 0.65
        else:
            risk_mult = 1.0
        per_symbol[sym] = {
            "sentiment_score": round(blended, 3),
            "shock_halt": bool(asset_shock[sym]),
            "live_risk_mult": risk_mult,
        }

    headlines.sort(key=lambda x: (-int(x["shock"]), x["age_hours"], -abs(x["score"])))
    return {
        "timestamp_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
        "feeds_ok": feeds_ok,
        "macro_sentiment": macro_norm,
        "macro_shock": macro_shock,
        "per_symbol": per_symbol,
        "top_headlines": headlines[:10],
    }


def fetch_live_intel(symbols: List[str], out_path: Optional[str] = None) -> Dict[str, Any]:
    """Build combined live market + real-time news intelligence packet (NOT fed into historical backtest)."""
    fg_latest = None
    fg_class = "unknown"
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1&format=json", headers=REQ_HEADERS, timeout=8)
        if r.status_code == 200:
            d = r.json().get("data", [])
            if d:
                fg_latest = int(d[0]["value"])
                fg_class = str(d[0].get("value_classification", "unknown"))
    except Exception:
        pass

    intel = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "note": "Strictly live/paper intelligence. Never injected backwards into historical 5y backtests.",
        "fear_greed_live": {"value": fg_latest, "classification": fg_class},
        "market_snapshots": {s: _fetch_live_symbol_snapshot(s) for s in symbols},
        "news_sentiment": fetch_realtime_news_sentiment(symbols),
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(intel, f, indent=2, ensure_ascii=False)
    return intel


def load_aligned_universe(
    symbols: List[str], interval: str, years: int, cache_dir: str
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str], pd.DatetimeIndex]:
    print("[DATA] Fetching historical Crypto Fear & Greed Index (lagged +24h strictly causal)...")
    fg_ser = _fetch_fear_greed_history()
    raw: Dict[str, pd.DataFrame] = {}
    sources: Dict[str, str] = {}
    for sym in symbols:
        df, src = load_symbol_data(sym, interval, years, cache_dir, fg_ser=fg_ser)
        raw[sym] = df
        sources[sym] = src

    common_idx = raw[symbols[0]].index
    for sym in symbols[1:]:
        common_idx = common_idx.intersection(raw[sym].index)
    common_idx = common_idx.sort_values()

    if len(common_idx) < 1000:
        raise RuntimeError(f"Insufficient overlapping timestamps across {symbols}: {len(common_idx)}")

    aligned: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        sub = raw[sym].loc[common_idx].copy()
        aligned[sym] = sub
        _FUND_REGISTRY[_registry_key(sym, common_idx)] = extract_fundamental_dict(sub)

    print(
        f"[DATA] Aligned Futures v2 universe: {len(common_idx):,} shared bars "
        f"({common_idx[0].strftime('%Y-%m-%d')} -> {common_idx[-1].strftime('%Y-%m-%d')})"
    )

    # Optionally capture a live snapshot sidecar report for monitoring (NEVER used in backtest bars)
    if os.getenv("ENABLE_LIVE_INTEL", "true").strip().lower() in ("1", "true", "yes", "on"):
        report_dir = os.getenv("REPORT_DIR", "reports")
        try:
            intel = fetch_live_intel(symbols, out_path=os.path.join(report_dir, "live_market_intel.json"))
            print(
                f"[LIVE] Saved live_market_intel.json | F&G={intel['fear_greed_live']['value']} | "
                f"Feeds={len(intel['news_sentiment']['feeds_ok'])} | "
                f"MacroNews={intel['news_sentiment']['macro_sentiment']:+.2f}"
            )
        except Exception as exc:
            print(f"[LIVE] Skipped live intel snapshot ({exc})")

    return aligned, sources, common_idx


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Live Market & Real-Time News Intelligence CLI")
    ap.add_argument("--live", action="store_true", help="Fetch and display live snapshot + RSS news sentiment")
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT")
    ap.add_argument("--out", default="reports/live_market_intel.json")
    args = ap.parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.live or True:
        pkt = fetch_live_intel(syms, out_path=args.out)
        print(json.dumps(pkt, indent=2, ensure_ascii=False))
