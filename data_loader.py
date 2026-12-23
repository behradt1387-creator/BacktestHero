import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

REQ_HEADERS = {"User-Agent": "ai-crypto-evolution-lab/2.0"}
OHLCV_COLS = ["open", "high", "low", "close", "volume"]
UTC_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def _ensure_utc_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def _detect_ts_unit(series: pd.Series) -> str:
    clean = series.dropna()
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


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=OHLCV_COLS)
    df = df.copy()
    df = df[~df.index.isna()]
    df.index = _ensure_utc_index(pd.DatetimeIndex(df.index))
    for col in OHLCV_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=OHLCV_COLS)
    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    df["high"] = np.maximum(df["high"], df[["open", "close"]].max(axis=1))
    df["low"] = np.minimum(df["low"], df[["open", "close"]].min(axis=1))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "timestamp"
    return df[OHLCV_COLS]


def _clean_close_series(df: pd.DataFrame, col_name: str = "close") -> pd.Series:
    if df.empty or col_name not in df.columns:
        return pd.Series(dtype=np.float64)
    s = pd.to_numeric(df[col_name], errors="coerce").dropna()
    if s.empty:
        return pd.Series(dtype=np.float64)
    s.index = _ensure_utc_index(pd.DatetimeIndex(s.index))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = "timestamp"
    return s


def _parse_binance_csv_bytes(raw_bytes: bytes, allow_negative: bool = False) -> pd.DataFrame:
    df_raw = pd.read_csv(io.BytesIO(raw_bytes), header=None)
    if df_raw.empty:
        return pd.DataFrame(columns=OHLCV_COLS)
    first_val = str(df_raw.iloc[0, 0]).strip().lower()
    if not first_val.replace(".", "", 1).isdigit():
        df_raw = df_raw.iloc[1:].reset_index(drop=True)
    if df_raw.empty:
        return pd.DataFrame(columns=OHLCV_COLS)

    ts = pd.to_numeric(df_raw.iloc[:, 0], errors="coerce")
    valid = ts.notna()
    df_raw = df_raw.loc[valid].reset_index(drop=True)
    ts = ts.loc[valid].reset_index(drop=True)
    if ts.empty:
        return pd.DataFrame(columns=OHLCV_COLS)

    unit = _detect_ts_unit(ts)
    idx = pd.to_datetime(ts, unit=unit, utc=True)

    df = pd.DataFrame(
        {
            "open": pd.to_numeric(df_raw.iloc[:, 1], errors="coerce").values,
            "high": pd.to_numeric(df_raw.iloc[:, 2], errors="coerce").values,
            "low": pd.to_numeric(df_raw.iloc[:, 3], errors="coerce").values,
            "close": pd.to_numeric(df_raw.iloc[:, 4], errors="coerce").values,
            "volume": pd.to_numeric(df_raw.iloc[:, 5], errors="coerce").fillna(0.0).values,
        },
        index=idx,
    )
    if allow_negative:
        df = df.dropna(subset=["open", "high", "low", "close"])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.index.name = "timestamp"
        return df
    return _clean_ohlcv(df)


def _parse_funding_csv_bytes(raw_bytes: bytes) -> pd.Series:
    """Resiliently parse Binance Vision fundingRate CSVs across schema variations."""
    probe = pd.read_csv(io.BytesIO(raw_bytes), header=None)
    if probe.empty:
        return pd.Series(dtype=np.float64)

    first_cell = str(probe.iloc[0, 0]).strip().lower()
    has_header = not first_cell.replace(".", "", 1).isdigit()
    if has_header:
        df = pd.read_csv(io.BytesIO(raw_bytes))
        if df.empty:
            return pd.Series(dtype=np.float64)
        ts_col = df.columns[0]
        rate_cols = [c for c in df.columns if "rate" in str(c).lower()]
        rate_col = rate_cols[-1] if rate_cols else df.columns[-1]
        ts = pd.to_numeric(df[ts_col], errors="coerce")
        rates = pd.to_numeric(df[rate_col], errors="coerce")
    else:
        ts = pd.to_numeric(probe.iloc[:, 0], errors="coerce")
        chosen_col = probe.shape[1] - 1
        # Avoid accidentally selecting funding_interval_hours (values like 8, 4, 1)
        for ci in range(1, probe.shape[1]):
            cand = pd.to_numeric(probe.iloc[:, ci], errors="coerce").dropna()
            if not cand.empty and cand.abs().median() < 0.05:
                chosen_col = ci
                break
        rates = pd.to_numeric(probe.iloc[:, chosen_col], errors="coerce")

    valid = ts.notna() & rates.notna() & (rates.abs() < 0.15)
    ts = ts.loc[valid]
    rates = rates.loc[valid]
    if ts.empty:
        return pd.Series(dtype=np.float64)

    unit = _detect_ts_unit(ts)
    idx = pd.to_datetime(ts, unit=unit, utc=True)
    s = pd.Series(rates.values.astype(np.float64), index=idx, name="funding_rate")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = "timestamp"
    return s


def _month_list(start_dt: datetime, end_dt: datetime) -> List[Tuple[int, int]]:
    months = []
    cur = datetime(start_dt.year, start_dt.month, 1, tzinfo=timezone.utc)
    limit = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    while cur < limit:
        months.append((cur.year, cur.month))
        cur = datetime(
            cur.year + (1 if cur.month == 12 else 0),
            1 if cur.month == 12 else cur.month + 1,
            1,
            tzinfo=timezone.utc,
        )
    return months


def _fetch_zip_bytes(url: str, timeout: int = 20) -> Optional[bytes]:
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
                    return zf.read(csv_names[0])
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None


def _download_vision_klines(
    symbol: str,
    interval: str,
    start_dt: datetime,
    end_dt: datetime,
    market: str = "futures/um",
    allow_negative: bool = False,
) -> pd.DataFrame:
    base = f"https://data.binance.vision/data/{market}"
    kind = "premiumIndexKlines" if (market == "futures/um" and allow_negative) else "klines"

    urls = [
        f"{base}/monthly/{kind}/{symbol}/{interval}/{symbol}-{interval}-{y:04d}-{m:02d}.zip"
        for (y, m) in _month_list(start_dt, end_dt)
    ]
    tail_start = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    cur_day = tail_start
    while cur_day.date() < end_dt.date():
        urls.append(
            f"{base}/daily/{kind}/{symbol}/{interval}/{symbol}-{interval}-{cur_day.year:04d}-{cur_day.month:02d}-{cur_day.day:02d}.zip"
        )
        cur_day += timedelta(days=1)

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_fetch_zip_bytes, u) for u in urls]
        for fut in as_completed(futures):
            raw = fut.result()
            if raw:
                try:
                    df = _parse_binance_csv_bytes(raw, allow_negative=allow_negative)
                    if not df.empty:
                        frames.append(df)
                except Exception:
                    continue

    if not frames:
        return pd.DataFrame(columns=OHLCV_COLS)
    merged = pd.concat(frames)
    merged.index = _ensure_utc_index(pd.DatetimeIndex(merged.index))
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    if not allow_negative:
        merged = _clean_ohlcv(merged)
    else:
        merged.index.name = "timestamp"
    return merged.loc[(merged.index >= start_dt) & (merged.index <= end_dt)]


def _fetch_vision_funding_history(symbol: str, start_dt: datetime, end_dt: datetime) -> pd.Series:
    urls = [
        f"https://data.binance.vision/data/futures/um/monthly/fundingRate/"
        f"{symbol}/{symbol}-fundingRate-{y:04d}-{m:02d}.zip"
        for (y, m) in _month_list(start_dt, end_dt)
    ]
    parts: List[pd.Series] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_fetch_zip_bytes, u) for u in urls]
        for fut in as_completed(futures):
            raw = fut.result()
            if raw:
                try:
                    s = _parse_funding_csv_bytes(raw)
                    if not s.empty:
                        parts.append(s)
                except Exception:
                    continue

    merged = pd.concat(parts) if parts else pd.Series(dtype=np.float64)
    if not merged.empty:
        merged.index = _ensure_utc_index(pd.DatetimeIndex(merged.index))
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    # Best-effort top-up for the latest incomplete month (fails gracefully if HTTP 451)
    top_start_ms = (
        int((merged.index[-1] + timedelta(seconds=1)).timestamp() * 1000)
        if not merged.empty
        else int(start_dt.timestamp() * 1000)
    )
    try:
        r = requests.get(
            "https://fapi.binance.com/fapi/v1/fundingRate",
            params={"symbol": symbol, "startTime": top_start_ms, "limit": 1000},
            headers=REQ_HEADERS,
            timeout=10,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data:
                idx = pd.to_datetime([int(x["fundingTime"]) for x in data], unit="ms", utc=True)
                vals = [float(x["fundingRate"]) for x in data]
                tail = pd.Series(vals, index=idx, name="funding_rate")
                merged = pd.concat([merged, tail]) if not merged.empty else tail
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    except Exception:
        pass

    if merged.empty:
        return merged
    merged.index.name = "timestamp"
    return merged.loc[(merged.index >= start_dt - timedelta(days=5)) & (merged.index <= end_dt)]


def _fetch_bybit_linear_rest(symbol: str, interval: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    iv_map = {"15m": "15", "30m": "30", "1h": "60", "2h": "120", "4h": "240"}
    bybit_iv = iv_map.get(interval, "240")
    step_ms = int(bybit_iv) * 60 * 1000
    rows = []
    cur_end = int(end_dt.timestamp() * 1000)
    start_ms = int(start_dt.timestamp() * 1000)
    while cur_end > start_ms:
        try:
            r = requests.get(
                "https://api.bybit.com/v5/market/kline",
                params={"category": "linear", "symbol": symbol, "interval": bybit_iv, "end": cur_end, "limit": 1000},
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


def _fetch_okx_swap_rest(symbol: str, interval: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    if not symbol.endswith("USDT"):
        return pd.DataFrame(columns=OHLCV_COLS)
    inst_id = f"{symbol[:-4]}-USDT-SWAP"
    iv_map = {"15m": "15m", "30m": "30m", "1h": "1H", "2h": "2H", "4h": "4H"}
    okx_iv = iv_map.get(interval, "4H")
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
            "volume": [float(x[6]) if len(x) > 6 and x[6] else float(x[5]) for x in rows],
        },
        index=pd.to_datetime([int(x[0]) for x in rows], unit="ms", utc=True),
    )
    df = _clean_ohlcv(df)
    return df.loc[(df.index >= start_dt) & (df.index <= end_dt)]


def _fetch_fng_history_causal(cache_dir: str) -> Tuple[pd.Series, str]:
    """Download Crypto Fear & Greed daily history, shifted +1 day forward for zero lookahead."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "fng_daily.csv")
    if os.path.exists(path) and (time.time() - os.path.getmtime(path)) < 24 * 3600:
        try:
            df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
            s = pd.to_numeric(df["fng_val"], errors="coerce").dropna()
            if not s.empty:
                s.index = _ensure_utc_index(pd.DatetimeIndex(s.index))
                s = s[~s.index.duplicated(keep="last")].sort_index()
                if len(s) > 100:
                    return s, "cache(alternative.me)"
        except Exception:
            pass

    try:
        r = requests.get(
            "https://api.alternative.me/fng/?limit=2500&format=json",
            headers=REQ_HEADERS,
            timeout=15,
        )
        if r.status_code == 200:
            items = r.json().get("data", [])
            if items:
                # Shift +1 full day forward so day D's finalized score is ONLY visible starting day D+1 00:00 UTC!
                idx = (
                    pd.to_datetime([int(x["timestamp"]) for x in items], unit="s", utc=True).normalize()
                    + pd.Timedelta(days=1)
                )
                vals = [float(x["value"]) for x in items]
                s = pd.Series(vals, index=idx, name="fng_val")
                s = s[~s.index.duplicated(keep="last")].sort_index()
                s.index.name = "timestamp"
                s.to_frame().to_csv(path)
                return s, "alternative.me (lag+1d)"
    except Exception:
        pass
    return pd.Series(dtype=np.float64), "unavailable(default=50)"


def _align_news_csv_causal(
    csv_path: str, symbol: str, timestamps: pd.DatetimeIndex, half_life_hours: float = 12.0
) -> Tuple[np.ndarray, int]:
    """Strictly causal exponentially decayed news sentiment using np.searchsorted (zero future peek)."""
    n = len(timestamps)
    zeros = np.zeros(n, dtype=np.float64)
    if not csv_path or not os.path.exists(csv_path):
        return zeros, 0
    try:
        df = pd.read_csv(csv_path)
        if df.empty or "timestamp" not in df.columns or "sentiment" not in df.columns:
            return zeros, 0
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        sent = pd.to_numeric(df["sentiment"], errors="coerce").clip(-1.0, 1.0)
        sym_col = df["symbol"].astype(str).str.upper() if "symbol" in df.columns else pd.Series(["ALL"] * len(df))
        mask = ts.notna() & sent.notna() & ((sym_col == "ALL") | (sym_col == symbol.upper()))
        if not mask.any():
            return zeros, 0

        df_use = pd.DataFrame({"ts": ts[mask], "sent": sent[mask]}).sort_values("ts")
        ts_utc = _ensure_utc_index(timestamps)
        news_sec = ((df_use["ts"] - UTC_EPOCH) // pd.Timedelta("1s")).to_numpy(dtype=np.float64)
        news_val = df_use["sent"].to_numpy(dtype=np.float64)
        bar_sec = ((ts_utc - UTC_EPOCH) // pd.Timedelta("1s")).to_numpy(dtype=np.float64)

        pos = np.searchsorted(news_sec, bar_sec, side="right") - 1
        out = np.zeros(n, dtype=np.float64)
        hl_sec = max(half_life_hours * 3600.0, 60.0)
        for i, p in enumerate(pos):
            if p >= 0:
                age = bar_sec[i] - news_sec[p]
                if 0 <= age <= hl_sec * 6.0:
                    lo = max(0, p - 4)
                    ages = bar_sec[i] - news_sec[lo : p + 1]
                    w = np.exp(-ages / hl_sec)
                    out[i] = float(np.clip(np.sum(w * news_val[lo : p + 1]) / max(np.sum(w), 1e-8), -1.0, 1.0))
        return out, int(len(df_use))
    except Exception:
        return zeros, 0


def _load_symbol_ohlcv(
    symbol: str, interval: str, years: int, cache_dir: str, use_futures: bool
) -> Tuple[pd.DataFrame, str]:
    os.makedirs(cache_dir, exist_ok=True)
    mkt_tag = "fut" if use_futures else "spot"
    cache_path = os.path.join(cache_dir, f"{symbol}_{mkt_tag}_{interval}_{years}y.csv")

    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=int(years * 365.25))
    bpd = {"15m": 96, "30m": 48, "1h": 24, "2h": 12, "4h": 6}.get(interval, 6)
    min_expected = int(years * 365 * bpd * 0.70)

    if os.path.exists(cache_path) and (time.time() - os.path.getmtime(cache_path)) < 48 * 3600:
        try:
            cached = pd.read_csv(cache_path, index_col="timestamp", parse_dates=True)
            cached.index = _ensure_utc_index(pd.DatetimeIndex(cached.index))
            cached = _clean_ohlcv(cached)
            if len(cached) >= min_expected:
                print(f"[DATA] Loaded {symbol} ({mkt_tag}) from cache ({len(cached):,} bars)")
                return cached, f"cache({mkt_tag})"
        except Exception:
            pass

    providers = []
    if use_futures:
        providers += [
            (
                "binance_vision_futures",
                lambda: _download_vision_klines(symbol, interval, start_dt, end_dt, market="futures/um"),
            ),
            ("bybit_linear_futures", lambda: _fetch_bybit_linear_rest(symbol, interval, start_dt, end_dt)),
            ("okx_swap_futures", lambda: _fetch_okx_swap_rest(symbol, interval, start_dt, end_dt)),
        ]
    providers.append(
        ("binance_vision_spot", lambda: _download_vision_klines(symbol, interval, start_dt, end_dt, market="spot"))
    )

    best_df = pd.DataFrame(columns=OHLCV_COLS)
    best_src = "none"
    for name, fn in providers:
        print(f"[DATA] Trying {name} for {symbol} ({interval}, {years}y)...")
        df = fn()
        if len(df) > len(best_df):
            best_df = df
            best_src = name
        if len(df) >= min_expected:
            break

    if len(best_df) < 1000:
        raise RuntimeError(f"Could not load sufficient data for {symbol} ({len(best_df)} bars from {best_src}).")

    best_df.to_csv(cache_path)
    print(
        f"[DATA] {symbol}: {len(best_df):,} bars from {best_src} "
        f"({best_df.index[0].strftime('%Y-%m-%d')} -> {best_df.index[-1].strftime('%Y-%m-%d')})"
    )
    return best_df, best_src


def load_aligned_universe(
    cfg: Any,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Any], pd.DatetimeIndex]:
    """Load strictly point-in-time Futures OHLCV + Funding + Basis + Fear&Greed + Optional News CSV."""
    os.makedirs(cfg.cache_dir, exist_ok=True)
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=int(cfg.years * 365.25))

    raw_ohlcv: Dict[str, pd.DataFrame] = {}
    sources: Dict[str, str] = {}
    for sym in cfg.symbols:
        df, src = _load_symbol_ohlcv(sym, cfg.timeframe, cfg.years, cfg.cache_dir, cfg.use_futures)
        raw_ohlcv[sym] = df
        sources[sym] = src

    common_idx = raw_ohlcv[cfg.symbols[0]].index
    for sym in cfg.symbols[1:]:
        common_idx = common_idx.intersection(raw_ohlcv[sym].index)
    common_idx = _ensure_utc_index(pd.DatetimeIndex(common_idx)).sort_values()
    if len(common_idx) < 1000:
        raise RuntimeError(f"Insufficient overlapping timestamps: {len(common_idx)}")

    aligned_ohlcv = {sym: raw_ohlcv[sym].loc[common_idx].copy() for sym in cfg.symbols}

    # Global daily Fear & Greed (shifted +1 day forward for strict zero lookahead)
    if cfg.include_fng:
        fng_series, fng_src = _fetch_fng_history_causal(cfg.cache_dir)
    else:
        fng_series, fng_src = pd.Series(dtype=np.float64), "disabled"

    fng_reidx = fng_series.reindex(common_idx, method="ffill") if not fng_series.empty else None

    aligned_funds: Dict[str, pd.DataFrame] = {}
    audit_funding: Dict[str, str] = {}
    audit_basis: Dict[str, str] = {}
    audit_news: Dict[str, int] = {}

    for sym in cfg.symbols:
        # 1. Real historical 8h funding rates
        fr_path = os.path.join(cfg.cache_dir, f"{sym}_funding_{cfg.years}y.csv")
        fr_series = pd.Series(dtype=np.float64)
        if cfg.include_funding and cfg.use_futures:
            if os.path.exists(fr_path) and (time.time() - os.path.getmtime(fr_path)) < 48 * 3600:
                try:
                    fdf = pd.read_csv(fr_path, index_col="timestamp", parse_dates=True)
                    cand = pd.to_numeric(fdf["funding_rate"], errors="coerce").dropna()
                    if not cand.empty:
                        cand.index = _ensure_utc_index(pd.DatetimeIndex(cand.index))
                        fr_series = cand[~cand.index.duplicated(keep="last")].sort_index()
                except Exception:
                    pass
            if fr_series.empty:
                print(f"[FUND] Downloading historical funding rates for {sym}...")
                fr_series = _fetch_vision_funding_history(sym, start_dt, end_dt)
                if not fr_series.empty:
                    fr_series.index.name = "timestamp"
                    fr_series.to_frame().to_csv(fr_path)

        if not fr_series.empty:
            fr_reidx = fr_series.reindex(common_idx, method="ffill")
            fr_aligned = fr_reidx.fillna(cfg.fallback_funding_rate_8h).to_numpy(dtype=np.float64)
            cov = 100.0 * float(np.mean(fr_reidx.notna().to_numpy()))
            audit_funding[sym] = f"binance_vision ({len(fr_series):,} prints, {cov:.0f}% cov)"
        else:
            fr_aligned = np.full(len(common_idx), cfg.fallback_funding_rate_8h, dtype=np.float64)
            audit_funding[sym] = f"fallback_const({cfg.fallback_funding_rate_8h})"

        # 2. Real historical Perpetual Premium Index (Futures-Spot basis proxy)
        prem_path = os.path.join(cfg.cache_dir, f"{sym}_premium_{cfg.timeframe}_{cfg.years}y.csv")
        prem_series = pd.Series(dtype=np.float64)
        if cfg.include_premium and cfg.use_futures:
            if os.path.exists(prem_path) and (time.time() - os.path.getmtime(prem_path)) < 48 * 3600:
                try:
                    pdf = pd.read_csv(prem_path, index_col="timestamp", parse_dates=True)
                    prem_series = _clean_close_series(pdf, "close")
                except Exception:
                    pass
            if prem_series.empty:
                print(f"[FUND] Downloading historical premiumIndexKlines (basis) for {sym}...")
                prem_df = _download_vision_klines(
                    sym, cfg.timeframe, start_dt, end_dt, market="futures/um", allow_negative=True
                )
                if not prem_df.empty:
                    prem_series = _clean_close_series(prem_df, "close")
                    if not prem_series.empty:
                        prem_series.index.name = "timestamp"
                        prem_series.to_frame("close").to_csv(prem_path)

        if not prem_series.empty:
            prem_reidx = prem_series.reindex(common_idx, method="ffill")
            basis_aligned = prem_reidx.fillna(0.0).to_numpy(dtype=np.float64)
            cov = 100.0 * float(np.mean(prem_reidx.notna().to_numpy()))
            audit_basis[sym] = f"premiumIndexKlines ({cov:.0f}% cov)"
        else:
            basis_aligned = np.zeros(len(common_idx), dtype=np.float64)
            audit_basis[sym] = "unavailable(default=0)"

        # 3. Fear & Greed Index (already shifted +1d forward)
        if fng_reidx is not None:
            fng_aligned = fng_reidx.fillna(50.0).to_numpy(dtype=np.float64)
        else:
            fng_aligned = np.full(len(common_idx), 50.0, dtype=np.float64)

        # 4. Point-in-time News Sentiment CSV (populated over time by live_radar.py)
        news_arr, news_cnt = _align_news_csv_causal(cfg.news_csv_path, sym, common_idx)
        audit_news[sym] = news_cnt

        aligned_funds[sym] = pd.DataFrame(
            {
                "funding_rate": fr_aligned.astype(np.float64),
                "basis_pct": basis_aligned.astype(np.float64),
                "fng_val": fng_aligned.astype(np.float64),
                "news_sent": news_arr.astype(np.float64),
            },
            index=common_idx,
        )

    fng_cov = 100.0 * float(np.mean(fng_reidx.notna().to_numpy())) if fng_reidx is not None else 0.0

    data_audit = {
        "ohlcv_sources": sources,
        "funding": audit_funding,
        "basis": audit_basis,
        "fng": f"{fng_src} ({fng_cov:.0f}% cov)" if fng_reidx is not None else fng_src,
        "news_rows": audit_news,
    }
    print(f"[DATA] Aligned {len(common_idx):,} shared bars | Funding={audit_funding} | FNG={data_audit['fng']}")
    return aligned_ohlcv, aligned_funds, data_audit, common_idx
