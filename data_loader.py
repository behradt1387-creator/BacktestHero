import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

REQ_HEADERS = {"User-Agent": "ai-crypto-evolution-lab/1.0"}
OHLCV_COLS = ["open", "high", "low", "close", "volume"]


def _detect_ts_unit(series: pd.Series) -> str:
    sample = float(series.dropna().iloc[0])
    if sample > 1e14:
        return "us"
    if sample > 1e11:
        return "ms"
    return "s"


def _parse_binance_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    df_raw = pd.read_csv(io.BytesIO(raw_bytes), header=None)
    if df_raw.empty:
        return pd.DataFrame(columns=OHLCV_COLS)

    # Handle CSV files that include a header row
    first_val = str(df_raw.iloc[0, 0]).strip().lower()
    if not first_val.replace(".", "", 1).isdigit():
        df_raw = df_raw.iloc[1:].reset_index(drop=True)
    if df_raw.empty:
        return pd.DataFrame(columns=OHLCV_COLS)

    ts = pd.to_numeric(df_raw.iloc[:, 0], errors="coerce")
    unit = _detect_ts_unit(ts)
    idx = pd.to_datetime(ts, unit=unit, utc=True)

    df = pd.DataFrame(
        {
            "open": pd.to_numeric(df_raw.iloc[:, 1], errors="coerce").values,
            "high": pd.to_numeric(df_raw.iloc[:, 2], errors="coerce").values,
            "low": pd.to_numeric(df_raw.iloc[:, 3], errors="coerce").values,
            "close": pd.to_numeric(df_raw.iloc[:, 4], errors="coerce").values,
            "volume": pd.to_numeric(df_raw.iloc[:, 5], errors="coerce").values,
        },
        index=idx,
    )
    return _clean_ohlcv(df)


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=OHLCV_COLS)
    df = df.copy()
    df = df[~df.index.isna()]
    for col in OHLCV_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=OHLCV_COLS)
    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    # Ensure structural OHLC validity
    df = df[
        (df["high"] >= df[["open", "close"]].max(axis=1) * 0.9999)
        & (df["low"] <= df[["open", "close"]].min(axis=1) * 1.0001)
    ]
    df["high"] = np.maximum(df["high"], df[["open", "close"]].max(axis=1))
    df["low"] = np.minimum(df["low"], df[["open", "close"]].min(axis=1))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "timestamp"
    return df[OHLCV_COLS]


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


def _fetch_vision_zip(url: str, timeout: int = 20) -> Optional[pd.DataFrame]:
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
                    return _parse_binance_csv_bytes(zf.read(csv_names[0]))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def _fetch_binance_vision(
    symbol: str, interval: str, start_dt: datetime, end_dt: datetime
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    months = _month_list(start_dt, end_dt)
    urls = [
        f"https://data.binance.vision/data/spot/monthly/klines/"
        f"{symbol}/{interval}/{symbol}-{interval}-{y:04d}-{m:02d}.zip"
        for (y, m) in months
    ]

    # Daily tail for current incomplete month
    tail_start = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    cur_day = tail_start
    while cur_day.date() < end_dt.date():
        urls.append(
            f"https://data.binance.vision/data/spot/daily/klines/"
            f"{symbol}/{interval}/{symbol}-{interval}-{cur_day.year:04d}-{cur_day.month:02d}-{cur_day.day:02d}.zip"
        )
        cur_day += timedelta(days=1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_fetch_vision_zip, u) for u in urls]
        for fut in as_completed(futures):
            df = fut.result()
            if df is not None and not df.empty:
                frames.append(df)

    if not frames:
        return pd.DataFrame(columns=OHLCV_COLS)
    merged = _clean_ohlcv(pd.concat(frames))
    return merged.loc[(merged.index >= start_dt) & (merged.index <= end_dt)]


def _fetch_binance_rest(
    base_url: str, symbol: str, interval: str, start_dt: datetime, end_dt: datetime
) -> pd.DataFrame:
    rows = []
    cur_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    while cur_ms < end_ms:
        try:
            r = requests.get(
                f"{base_url}/api/v3/klines",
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
        return pd.DataFrame(columns=OHLCV_COLS)
    df = pd.DataFrame(
        {
            "open": [float(x[1]) for x in rows],
            "high": [float(x[2]) for x in rows],
            "low": [float(x[3]) for x in rows],
            "close": [float(x[4]) for x in rows],
            "volume": [float(x[5]) for x in rows],
        },
        index=pd.to_datetime([int(x[0]) for x in rows], unit="ms", utc=True),
    )
    return _clean_ohlcv(df)


def _fetch_bybit_rest(symbol: str, interval: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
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
                params={
                    "category": "spot",
                    "symbol": symbol,
                    "interval": bybit_iv,
                    "end": cur_end,
                    "limit": 1000,
                },
                headers=REQ_HEADERS,
                timeout=15,
            )
            if r.status_code != 200:
                break
            payload = r.json()
            batch = payload.get("result", {}).get("list", [])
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
        return pd.DataFrame(columns=OHLCV_COLS)
    df = pd.DataFrame(
        {
            "open": [float(x[1]) for x in rows],
            "high": [float(x[2]) for x in rows],
            "low": [float(x[3]) for x in rows],
            "close": [float(x[4]) for x in rows],
            "volume": [float(x[5]) for x in rows],
        },
        index=pd.to_datetime([int(x[0]) for x in rows], unit="ms", utc=True),
    )
    df = _clean_ohlcv(df)
    return df.loc[(df.index >= start_dt) & (df.index <= end_dt)]


def _fetch_kucoin_rest(symbol: str, interval: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    if not symbol.endswith("USDT"):
        return pd.DataFrame(columns=OHLCV_COLS)
    pair = f"{symbol[:-4]}-USDT"
    iv_map = {"15m": ("15min", 900), "30m": ("30min", 1800), "1h": ("1hour", 3600), "2h": ("2hour", 7200), "4h": ("4hour", 14400)}
    kc_iv, sec_step = iv_map.get(interval, ("1hour", 3600))
    rows = []
    cur_end = int(end_dt.timestamp())
    start_s = int(start_dt.timestamp())
    while cur_end > start_s:
        chunk_start = max(start_s, cur_end - 1400 * sec_step)
        try:
            r = requests.get(
                "https://api.kucoin.com/api/v1/market/candles",
                params={"symbol": pair, "type": kc_iv, "startAt": chunk_start, "endAt": cur_end},
                headers=REQ_HEADERS,
                timeout=15,
            )
            if r.status_code != 200:
                break
            batch = r.json().get("data", [])
            if not batch:
                break
            rows.extend(batch)
            cur_end = chunk_start - sec_step
            time.sleep(0.08)
        except Exception:
            break
    if not rows:
        return pd.DataFrame(columns=OHLCV_COLS)
    # KuCoin candle order: [ts_sec, open, close, high, low, volume, turnover]
    df = pd.DataFrame(
        {
            "open": [float(x[1]) for x in rows],
            "high": [float(x[3]) for x in rows],
            "low": [float(x[4]) for x in rows],
            "close": [float(x[2]) for x in rows],
            "volume": [float(x[5]) for x in rows],
        },
        index=pd.to_datetime([int(x[0]) for x in rows], unit="s", utc=True),
    )
    return _clean_ohlcv(df)


def _fetch_okx_rest(symbol: str, interval: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    if not symbol.endswith("USDT"):
        return pd.DataFrame(columns=OHLCV_COLS)
    inst_id = f"{symbol[:-4]}-USDT"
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
        return pd.DataFrame(columns=OHLCV_COLS)
    df = pd.DataFrame(
        {
            "open": [float(x[1]) for x in rows],
            "high": [float(x[2]) for x in rows],
            "low": [float(x[3]) for x in rows],
            "close": [float(x[4]) for x in rows],
            "volume": [float(x[5]) for x in rows],
        },
        index=pd.to_datetime([int(x[0]) for x in rows], unit="ms", utc=True),
    )
    df = _clean_ohlcv(df)
    return df.loc[(df.index >= start_dt) & (df.index <= end_dt)]


def load_symbol_data(
    symbol: str, interval: str, years: int, cache_dir: str
) -> Tuple[pd.DataFrame, str]:
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{symbol}_{interval}_{years}y.csv")

    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=int(years * 365.25))
    min_expected_bars = int(years * 365 * (24 if interval == "1h" else 6) * 0.70)

    if os.path.exists(cache_path):
        age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600.0
        if age_hours < 48.0:
            cached = pd.read_csv(cache_path, index_col="timestamp", parse_dates=True)
            if cached.index.tz is None:
                cached.index = cached.index.tz_localize("UTC")
            cached = _clean_ohlcv(cached)
            if len(cached) >= min_expected_bars:
                print(f"[DATA] Loaded {symbol} from cache ({len(cached):,} bars)")
                return cached, "cache"

    providers = [
        ("data.binance.vision", lambda: _fetch_vision_wrap(symbol, interval, start_dt, end_dt)),
        ("api.binance.com", lambda: _fetch_binance_rest("https://api.binance.com", symbol, interval, start_dt, end_dt)),
        ("api.binance.us", lambda: _fetch_binance_rest("https://api.binance.us", symbol, interval, start_dt, end_dt)),
        ("api.bybit.com", lambda: _fetch_bybit_rest(symbol, interval, start_dt, end_dt)),
        ("api.kucoin.com", lambda: _fetch_kucoin_rest(symbol, interval, start_dt, end_dt)),
        ("api.okx.com", lambda: _fetch_okx_rest(symbol, interval, start_dt, end_dt)),
    ]

    best_df = pd.DataFrame(columns=OHLCV_COLS)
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
        raise RuntimeError(
            f"Could not download sufficient historical data for {symbol} ({len(best_df)} bars from {best_src})."
        )

    best_df.to_csv(cache_path)
    print(
        f"[DATA] {symbol}: {len(best_df):,} bars from {best_src} "
        f"({best_df.index[0].strftime('%Y-%m-%d')} -> {best_df.index[-1].strftime('%Y-%m-%d')})"
    )
    return best_df, best_src


def _fetch_vision_wrap(symbol: str, interval: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    df = _fetch_binance_vision(symbol, interval, start_dt, end_dt)
    # Top up last few hours if daily archive lags behind today
    if not df.empty and (end_dt - df.index[-1]) > timedelta(hours=6):
        tail = _fetch_binance_rest("https://api.binance.com", symbol, interval, df.index[-1] + timedelta(seconds=1), end_dt)
        if not tail.empty:
            df = _clean_ohlcv(pd.concat([df, tail]))
    return df


def load_aligned_universe(
    symbols: List[str], interval: str, years: int, cache_dir: str
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str], pd.DatetimeIndex]:
    raw: Dict[str, pd.DataFrame] = {}
    sources: Dict[str, str] = {}
    for sym in symbols:
        df, src = load_symbol_data(sym, interval, years, cache_dir)
        raw[sym] = df
        sources[sym] = src

    # Common exact UTC timestamp alignment (zero forward/backward leak across symbols)
    common_idx = raw[symbols[0]].index
    for sym in symbols[1:]:
        common_idx = common_idx.intersection(raw[sym].index)
    common_idx = common_idx.sort_values()

    if len(common_idx) < 1000:
        raise RuntimeError(f"Insufficient overlapping timestamps across {symbols}: {len(common_idx)}")

    aligned = {sym: raw[sym].loc[common_idx].copy() for sym in symbols}
    print(
        f"[DATA] Aligned universe: {len(common_idx):,} shared bars "
        f"({common_idx[0].strftime('%Y-%m-%d')} -> {common_idx[-1].strftime('%Y-%m-%d')})"
    )
    return aligned, sources, common_idx
