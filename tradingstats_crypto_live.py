import argparse
import io
import math
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

REQ_HEADERS = {"User-Agent": "tradingstats-crypto-live/1.0"}
OHLCV_COLS = ["open", "high", "low", "close", "volume"]
UTC_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


# ---------------------------------------------------------------------------
# 1. Pure-stdlib America/New_York (ET) DST conversion (no tzdata dependency)
# ---------------------------------------------------------------------------
def _us_dst_bounds_utc(year: int) -> Tuple[int, int]:
    """Second Sunday of March 07:00 UTC -> First Sunday of Nov 06:00 UTC."""
    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    mar_first_sun = 1 + (6 - mar1.weekday()) % 7
    dst_start = datetime(year, 3, mar_first_sun + 7, 7, 0, tzinfo=timezone.utc)

    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    nov_first_sun = 1 + (6 - nov1.weekday()) % 7
    dst_end = datetime(year, 11, nov_first_sun, 6, 0, tzinfo=timezone.utc)
    return int(dst_start.timestamp()), int(dst_end.timestamp())


def _utc_index_to_et_arrays(idx_utc: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
    if idx_utc.tz is None:
        idx_utc = idx_utc.tz_localize("UTC")
    else:
        idx_utc = idx_utc.tz_convert("UTC")

    bar_sec = ((idx_utc - UTC_EPOCH) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)
    years = idx_utc.year.to_numpy(dtype=np.int32)
    off_h = np.full(len(idx_utc), -5, dtype=np.int64)
    for y in np.unique(years):
        s_sec, e_sec = _us_dst_bounds_utc(int(y))
        mask = (years == y) & (bar_sec >= s_sec) & (bar_sec < e_sec)
        off_h[mask] = -4

    et_ts = pd.to_datetime(bar_sec + off_h * 3600, unit="s", utc=True)
    p12_ts = et_ts + pd.Timedelta(hours=6)  # 18:00 ET prev day -> next day's P12 block
    iso = et_ts.isocalendar()

    return {
        "et_ts": et_ts,
        "et_date": (et_ts.year * 10000 + et_ts.month * 100 + et_ts.day).to_numpy(dtype=np.int32),
        "p12_date": (p12_ts.year * 10000 + p12_ts.month * 100 + p12_ts.day).to_numpy(dtype=np.int32),
        "et_mod": (et_ts.hour * 60 + et_ts.minute).to_numpy(dtype=np.int32),
        "et_wd": et_ts.weekday.to_numpy(dtype=np.int32),  # Mon=0 .. Sun=6
        "et_week": (iso.year.to_numpy(dtype=np.int32) * 100 + iso.week.to_numpy(dtype=np.int32)),
    }


def _now_et_str() -> str:
    now_u = datetime.now(timezone.utc)
    s_sec, e_sec = _us_dst_bounds_utc(now_u.year)
    off = -4 if s_sec <= int(now_u.timestamp()) < e_sec else -5
    et = now_u + timedelta(hours=off)
    lbl = "EDT" if off == -4 else "EST"
    return et.strftime(f"%Y-%m-%d %H:%M {lbl}")


# ---------------------------------------------------------------------------
# 2. Data Loading: Binance Vision History + Live Bybit/OKX Tail Top-Up
# ---------------------------------------------------------------------------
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
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    for c in OHLCV_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=OHLCV_COLS)
    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    df["high"] = np.maximum(df["high"], df[["open", "close"]].max(axis=1))
    df["low"] = np.minimum(df["low"], df[["open", "close"]].min(axis=1))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "timestamp"
    return df[OHLCV_COLS]


def _month_list(start_dt: datetime, end_dt: datetime) -> List[Tuple[int, int]]:
    out = []
    cur = datetime(start_dt.year, start_dt.month, 1, tzinfo=timezone.utc)
    limit = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    while cur < limit:
        out.append((cur.year, cur.month))
        cur = datetime(cur.year + (1 if cur.month == 12 else 0), 1 if cur.month == 12 else cur.month + 1, 1, tzinfo=timezone.utc)
    return out


def _fetch_zip_csv(url: str, timeout: int = 20) -> Optional[bytes]:
    for att in range(2):
        try:
            r = requests.get(url, headers=REQ_HEADERS, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    names = [n for n in zf.namelist() if n.endswith(".csv")]
                    return zf.read(names[0]) if names else None
        except Exception:
            time.sleep(0.35 * (att + 1))
    return None


def _parse_binance_csv(raw: bytes) -> pd.DataFrame:
    df_raw = pd.read_csv(io.BytesIO(raw), header=None)
    if df_raw.empty:
        return pd.DataFrame(columns=OHLCV_COLS)
    first = str(df_raw.iloc[0, 0]).strip().lower()
    if not first.replace(".", "", 1).isdigit():
        df_raw = df_raw.iloc[1:].reset_index(drop=True)
    if df_raw.empty:
        return pd.DataFrame(columns=OHLCV_COLS)
    ts = pd.to_numeric(df_raw.iloc[:, 0], errors="coerce")
    ok = ts.notna()
    df_raw, ts = df_raw.loc[ok].reset_index(drop=True), ts.loc[ok].reset_index(drop=True)
    if ts.empty:
        return pd.DataFrame(columns=OHLCV_COLS)
    idx = pd.to_datetime(ts, unit=_detect_ts_unit(ts), utc=True)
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
    return _clean_ohlcv(df)


def _fetch_bybit_klines(symbol: str, interval: str, limit: int = 1000, end_ms: Optional[int] = None) -> pd.DataFrame:
    iv_map = {"15m": "15", "30m": "30", "1h": "60"}
    by_iv = iv_map.get(interval, "15")
    params: Dict[str, Any] = {"category": "linear", "symbol": symbol, "interval": by_iv, "limit": limit}
    if end_ms is not None:
        params["end"] = end_ms
    try:
        r = requests.get("https://api.bybit.com/v5/market/kline", params=params, headers=REQ_HEADERS, timeout=15)
        if r.status_code != 200:
            return pd.DataFrame(columns=OHLCV_COLS)
        rows = r.json().get("result", {}).get("list", [])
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
    except Exception:
        return pd.DataFrame(columns=OHLCV_COLS)


def _fetch_okx_klines(symbol: str, interval: str, limit: int = 100) -> pd.DataFrame:
    if not symbol.endswith("USDT"):
        return pd.DataFrame(columns=OHLCV_COLS)
    inst = f"{symbol[:-4]}-USDT-SWAP"
    iv_map = {"15m": "15m", "30m": "30m", "1h": "1H"}
    try:
        r = requests.get(
            "https://www.okx.com/api/v5/market/candles",
            params={"instId": inst, "bar": iv_map.get(interval, "15m"), "limit": str(limit)},
            headers=REQ_HEADERS,
            timeout=15,
        )
        if r.status_code != 200:
            return pd.DataFrame(columns=OHLCV_COLS)
        rows = r.json().get("data", [])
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
    except Exception:
        return pd.DataFrame(columns=OHLCV_COLS)


def load_symbol_data(symbol: str, interval: str, months: int, cache_dir: str) -> Tuple[pd.DataFrame, float]:
    """Downloads monthly+daily Binance Vision futures data, then tops up live candles from Bybit/OKX."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{symbol}_{interval}_{months}m.csv")
    now_dt = datetime.now(timezone.utc)
    start_dt = now_dt - timedelta(days=int(months * 30.5))
    iv_sec = {"15m": 900, "30m": 1800, "1h": 3600}.get(interval, 900)

    df = pd.DataFrame(columns=OHLCV_COLS)
    if os.path.exists(cache_path) and (time.time() - os.path.getmtime(cache_path)) < 24 * 3600:
        try:
            cached = pd.read_csv(cache_path, index_col="timestamp", parse_dates=True)
            df = _clean_ohlcv(cached)
        except Exception:
            df = pd.DataFrame(columns=OHLCV_COLS)

    if df.empty or len(df) < 500:
        base = "https://data.binance.vision/data/futures/um"
        urls = [
            f"{base}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{y:04d}-{m:02d}.zip"
            for (y, m) in _month_list(start_dt, now_dt)
        ]
        cur_day = datetime(now_dt.year, now_dt.month, 1, tzinfo=timezone.utc)
        while cur_day.date() < now_dt.date():
            urls.append(
                f"{base}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{cur_day.year:04d}-{cur_day.month:02d}-{cur_day.day:02d}.zip"
            )
            cur_day += timedelta(days=1)

        parts: List[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_fetch_zip_csv, u) for u in urls]
            for fut in as_completed(futs):
                raw = fut.result()
                if raw:
                    try:
                        p = _parse_binance_csv(raw)
                        if not p.empty:
                            parts.append(p)
                    except Exception:
                        pass
        if parts:
            df = _clean_ohlcv(pd.concat(parts))
            df = df.loc[df.index >= start_dt]
            df.to_csv(cache_path)

    # Fallback if Binance Vision unreachable
    if len(df) < 500:
        print(f"[DATA] Falling back to Bybit REST pagination for {symbol}...")
        end_ms = int(now_dt.timestamp() * 1000)
        start_ms = int(start_dt.timestamp() * 1000)
        chunks = []
        for _ in range(12):
            b = _fetch_bybit_klines(symbol, interval, limit=1000, end_ms=end_ms)
            if b.empty:
                break
            chunks.append(b)
            oldest = int(b.index[0].timestamp() * 1000)
            if oldest <= start_ms or oldest >= end_ms:
                break
            end_ms = oldest - iv_sec * 1000
            time.sleep(0.05)
        if chunks:
            df = _clean_ohlcv(pd.concat(chunks))
            df.to_csv(cache_path)

    if len(df) < 200:
        raise RuntimeError(f"Insufficient data loaded for {symbol} ({len(df)} bars).")

    # Live tail top-up from Bybit (then OKX) to guarantee right-now prices
    tail = _fetch_bybit_klines(symbol, interval, limit=300)
    if tail.empty:
        tail = _fetch_okx_klines(symbol, interval, limit=100)

    live_price = float(df["close"].iloc[-1])
    if not tail.empty:
        live_price = float(tail["close"].iloc[-1])
        # Keep only strictly CLOSED bars for backtest & signal evaluation
        cutoff_open = pd.Timestamp(now_dt - timedelta(seconds=iv_sec))
        tail_closed = tail.loc[tail.index <= cutoff_open]
        if not tail_closed.empty:
            df = _clean_ohlcv(pd.concat([df, tail_closed]))
    return df, live_price


# ---------------------------------------------------------------------------
# 3. Strictly Causal Session Feature Builder (Bar-by-Bar, Zero Future Peek)
# ---------------------------------------------------------------------------
def build_causal_sessions(df: pd.DataFrame, interval: str) -> Dict[str, Any]:
    et = _utc_index_to_et_arrays(df.index)
    n = len(df)
    op = df["open"].to_numpy(dtype=np.float64)
    hi = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    cl = df["close"].to_numpy(dtype=np.float64)

    s_cl = pd.Series(cl)
    s_hi = pd.Series(hi)
    s_lo = pd.Series(lo)
    prev_c = s_cl.shift(1)
    tr = pd.concat([(s_hi - s_lo), (s_hi - prev_c).abs(), (s_lo - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)
    ema20 = s_cl.ewm(span=20, adjust=False).mean().to_numpy(dtype=np.float64)
    ema100 = s_cl.ewm(span=100, adjust=False).mean().to_numpy(dtype=np.float64)

    bpd = {"15m": 96, "30m": 48, "1h": 24}.get(interval, 96)
    min_ld_bars = max(3, int(6 * (bpd / 24) * 0.7))
    min_ib_bars = max(1, int(1 * (bpd / 24)))
    min_mh_bars = max(1, int(1 * (bpd / 24)))
    min_p12_bars = max(6, int(12 * (bpd / 24) * 0.7))

    # Output causal arrays (values at index i are strictly known AT CLOSE of bar i)
    ld_ready = np.zeros(n, dtype=bool)
    ld_hi_a = np.full(n, np.nan)
    ld_lo_a = np.full(n, np.nan)
    ld_mid_a = np.full(n, np.nan)
    ld_bias_a = np.zeros(n, dtype=np.int8)

    ib_ready = np.zeros(n, dtype=bool)
    ib_hi_a = np.full(n, np.nan)
    ib_lo_a = np.full(n, np.nan)
    ib_mid_a = np.full(n, np.nan)
    ib_tier_a = np.full(n, np.nan)
    ib_broke_hi_pre = np.zeros(n, dtype=bool)
    ib_broke_lo_pre = np.zeros(n, dtype=bool)

    mh_ready = np.zeros(n, dtype=bool)
    mh_hi_a = np.full(n, np.nan)
    mh_lo_a = np.full(n, np.nan)
    mh_mid_a = np.full(n, np.nan)

    p12_ready = np.zeros(n, dtype=bool)
    p12_hi_a = np.full(n, np.nan)
    p12_lo_a = np.full(n, np.nan)
    p12_mid_a = np.full(n, np.nan)
    p12_narrow_a = np.zeros(n, dtype=bool)

    wo_ready = np.zeros(n, dtype=bool)
    wo_px_a = np.full(n, np.nan)
    wo_tue_dist_a = np.full(n, np.nan)
    wo_touched_a = np.zeros(n, dtype=bool)

    # Empirical verification trackers (measure actual TradingStats claims on crypto!)
    ld_stats: List[Tuple[int, int, bool]] = []       # (ny_bias, first_side, swept_both)
    p12_stats: List[Tuple[bool, bool]] = []          # (is_narrow, touched_mid)
    ib_stats: List[Tuple[int, bool]] = []            # (c_confirm_dir, hit_100pct_ext)
    mh_stats: List[Tuple[int, bool]] = []            # (broke_dir, reverted_to_mid_3h)
    wo_stats: List[Tuple[float, bool]] = []          # (abs_tue_dist_pct, touched_wo)

    # Daily state
    cur_date = -1
    ld_h, ld_l, ld_cnt, ld_done, ld_m, ld_bias = -math.inf, math.inf, 0, False, math.nan, 0
    ld_first, ld_bh, ld_bl = 0, False, False

    ib_h, ib_l, ib_cnt, ib_done, ib_tier = -math.inf, math.inf, 0, False, math.nan
    ib_bh, ib_bl, ib_c_dir, ib_hit100 = False, False, 0, False

    mh_h, mh_l, mh_cnt, mh_done, mh_m = -math.inf, math.inf, 0, False, math.nan
    mh_bdir, mh_bidx, mh_rev = 0, -1, False

    # P12 state
    cur_p12_date = -1
    p12_h, p12_l, p12_cnt, p12_done, p12_m, p12_narrow, p12_tm = -math.inf, math.inf, 0, False, math.nan, False, False
    p12_hist_rng: List[float] = []

    # Weekly Open state (Monday 09:30 ET)
    cur_week = -1
    wo_px, wo_on, wo_tue_dist, wo_touched = math.nan, False, math.nan, False
    wo_tue_recorded = False

    et_date = et["et_date"]
    p12_date = et["p12_date"]
    et_mod = et["et_mod"]
    et_wd = et["et_wd"]
    et_week = et["et_week"]

    for i in range(n):
        d = int(et_date[i])
        pd_key = int(p12_date[i])
        m = int(et_mod[i])
        wd = int(et_wd[i])
        wk = int(et_week[i])

        # Day rollover
        if d != cur_date:
            if cur_date != -1:
                if ld_done and ld_bias != 0 and ld_first != 0:
                    ld_stats.append((ld_bias, ld_first, ld_bh and ld_bl))
                if ib_done and ib_c_dir != 0:
                    ib_stats.append((ib_c_dir, ib_hit100))
                if mh_done and mh_bdir != 0:
                    mh_stats.append((mh_bdir, mh_rev))
            cur_date = d
            ld_h, ld_l, ld_cnt, ld_done, ld_m, ld_bias = -math.inf, math.inf, 0, False, math.nan, 0
            ld_first, ld_bh, ld_bl = 0, False, False
            ib_h, ib_l, ib_cnt, ib_done, ib_tier = -math.inf, math.inf, 0, False, math.nan
            ib_bh, ib_bl, ib_c_dir, ib_hit100 = False, False, 0, False
            mh_h, mh_l, mh_cnt, mh_done, mh_m = -math.inf, math.inf, 0, False, math.nan
            mh_bdir, mh_bidx, mh_rev = 0, -1, False

        # P12 rollover (18:00 ET starts next session's P12 block)
        if pd_key != cur_p12_date:
            if cur_p12_date != -1 and p12_done:
                p12_stats.append((p12_narrow, p12_tm))
            cur_p12_date = pd_key
            p12_h, p12_l, p12_cnt, p12_done, p12_m, p12_narrow, p12_tm = -math.inf, math.inf, 0, False, math.nan, False, False

        # Week rollover
        if wk != cur_week:
            if cur_week != -1 and wo_on and math.isfinite(wo_tue_dist):
                wo_stats.append((abs(wo_tue_dist) * 100.0, wo_touched))
            cur_week = wk
            wo_px, wo_on, wo_tue_dist, wo_touched = math.nan, False, math.nan, False
            wo_tue_recorded = False

        # --- London (02:00 - 08:00 ET) ---
        if 120 <= m < 480:
            ld_h = max(ld_h, hi[i])
            ld_l = min(ld_l, lo[i])
            ld_cnt += 1
        elif m >= 480:
            if not ld_done and ld_cnt >= min_ld_bars and ld_h > ld_l:
                ld_done = True
                ld_m = 0.5 * (ld_h + ld_l)
                rng = ld_h - ld_l
                if op[i] > ld_m + 0.05 * rng:
                    ld_bias = 1
                elif op[i] < ld_m - 0.05 * rng:
                    ld_bias = -1
            if ld_done and m < 960:  # track up to 16:00 ET
                if hi[i] > ld_h:
                    if ld_first == 0:
                        ld_first = 1
                    ld_bh = True
                if lo[i] < ld_l:
                    if ld_first == 0:
                        ld_first = -1
                    ld_bl = True

        if ld_done:
            ld_ready[i] = True
            ld_hi_a[i], ld_lo_a[i], ld_mid_a[i], ld_bias_a[i] = ld_h, ld_l, ld_m, ld_bias

        # --- Magic Hour (07:00 - 08:00 ET) ---
        if 420 <= m < 480:
            mh_h = max(mh_h, hi[i])
            mh_l = min(mh_l, lo[i])
            mh_cnt += 1
        elif m >= 480:
            if not mh_done and mh_cnt >= min_mh_bars and mh_h > mh_l:
                mh_done = True
                mh_m = 0.5 * (mh_h + mh_l)
            if mh_done:
                mh_ready[i] = True
                mh_hi_a[i], mh_lo_a[i], mh_mid_a[i] = mh_h, mh_l, mh_m
                if mh_bdir == 0 and m < 540:  # breakout in 08:00-09:00 ET
                    if hi[i] > mh_h:
                        mh_bdir, mh_bidx = 1, i
                    elif lo[i] < mh_l:
                        mh_bdir, mh_bidx = -1, i
                elif mh_bdir != 0 and not mh_rev and (i - mh_bidx) <= int(3 * (bpd / 24)):
                    if lo[i] <= mh_m <= hi[i]:
                        mh_rev = True

        # --- Initial Balance (09:30 - 10:30 ET) ---
        if 570 <= m < 630:
            ib_h = max(ib_h, hi[i])
            ib_l = min(ib_l, lo[i])
            ib_cnt += 1
        elif m >= 630:
            if not ib_done and ib_cnt >= min_ib_bars and ib_h > ib_l:
                ib_done = True
                est_d_atr = max(atr14[i] * math.sqrt(bpd), 1e-8)
                ib_tier = (ib_h - ib_l) / est_d_atr
            if ib_done:
                # Save pre-bar breakout status BEFORE updating with bar i
                ib_ready[i] = True
                ib_hi_a[i], ib_lo_a[i], ib_mid_a[i], ib_tier_a[i] = ib_h, ib_l, 0.5 * (ib_h + ib_l), ib_tier
                ib_broke_hi_pre[i] = ib_bh
                ib_broke_lo_pre[i] = ib_bl
                ib_rng = ib_h - ib_l
                if 630 <= m < 660 and ib_c_dir == 0:
                    if cl[i] > ib_h:
                        ib_c_dir = 1
                    elif cl[i] < ib_l:
                        ib_c_dir = -1
                if m < 960 and ib_c_dir == 1 and hi[i] >= ib_h + ib_rng:
                    ib_hit100 = True
                elif m < 960 and ib_c_dir == -1 and lo[i] <= ib_l - ib_rng:
                    ib_hit100 = True
                if hi[i] > ib_h:
                    ib_bh = True
                if lo[i] < ib_l:
                    ib_bl = True

        # --- P12 Block (18:00 ET prev day -> 06:00 ET) ---
        if m >= 1080 or m < 360:
            p12_h = max(p12_h, hi[i])
            p12_l = min(p12_l, lo[i])
            p12_cnt += 1
        else:
            if not p12_done and p12_cnt >= min_p12_bars and p12_h > p12_l:
                p12_done = True
                p12_m = 0.5 * (p12_h + p12_l)
                rng = p12_h - p12_l
                med = float(np.median(p12_hist_rng[-40:])) if len(p12_hist_rng) >= 10 else rng
                p12_narrow = rng <= med
                p12_hist_rng.append(rng)
            if p12_done:
                p12_ready[i] = True
                p12_hi_a[i], p12_lo_a[i], p12_mid_a[i], p12_narrow_a[i] = p12_h, p12_l, p12_m, p12_narrow
                if 360 <= m < 960 and (lo[i] <= p12_m <= hi[i]):
                    p12_tm = True

        # --- Weekly Open (Monday 09:30 ET) ---
        if wd == 0 and m >= 570 and not wo_on:
            wo_px = op[i]
            wo_on = True
        if wo_on:
            if wd == 1 and m >= 570 and not wo_tue_recorded:
                wo_tue_dist = (op[i] - wo_px) / max(wo_px, 1e-8)
                wo_tue_recorded = True
            # Check touch starting Tuesday 09:30 ET through Friday 16:00 ET
            if wo_tue_recorded and ((1 <= wd <= 3) or (wd == 4 and m < 960)):
                if lo[i] <= wo_px <= hi[i]:
                    wo_touched = True
            wo_ready[i] = True
            wo_px_a[i] = wo_px
            wo_tue_dist_a[i] = wo_tue_dist
            wo_touched_a[i] = wo_touched

    return {
        "open": op, "high": hi, "low": lo, "close": cl,
        "atr14": atr14, "ema20": ema20, "ema100": ema100,
        "et": et, "bpd": bpd,
        "ld_ready": ld_ready, "ld_hi": ld_hi_a, "ld_lo": ld_lo_a, "ld_mid": ld_mid_a, "ld_bias": ld_bias_a,
        "ib_ready": ib_ready, "ib_hi": ib_hi_a, "ib_lo": ib_lo_a, "ib_mid": ib_mid_a,
        "ib_tier": ib_tier_a, "ib_broke_hi_pre": ib_broke_hi_pre, "ib_broke_lo_pre": ib_broke_lo_pre,
        "mh_ready": mh_ready, "mh_hi": mh_hi_a, "mh_lo": mh_lo_a, "mh_mid": mh_mid_a,
        "p12_ready": p12_ready, "p12_hi": p12_hi_a, "p12_lo": p12_lo_a, "p12_mid": p12_mid_a, "p12_narrow": p12_narrow_a,
        "wo_ready": wo_ready, "wo_px": wo_px_a, "wo_tue_dist": wo_tue_dist_a, "wo_touched": wo_touched_a,
        "stats": {"ld": ld_stats, "p12": p12_stats, "ib": ib_stats, "mh": mh_stats, "wo": wo_stats},
    }


def print_empirical_verification(sess_map: Dict[str, Dict[str, Any]]) -> None:
    print("\n=== EMPIRICAL CHECK: DO TRADINGSTATS.NET NQ EDGES HOLD ON CRYPTO? ===")
    ld_all, p12_all, ib_all, mh_all, wo_all = [], [], [], [], []
    for d in sess_map.values():
        ld_all.extend(d["stats"]["ld"])
        p12_all.extend(d["stats"]["p12"])
        ib_all.extend(d["stats"]["ib"])
        mh_all.extend(d["stats"]["mh"])
        wo_all.extend(d["stats"]["wo"])

    if ld_all:
        hit = sum(1 for b, f, _ in ld_all if b == f) / len(ld_all) * 100
        swp = sum(1 for _, _, s in ld_all if s) / len(ld_all) * 100
        print(f"London Mid Filter   : {hit:5.1f}% dir match (NQ ref: 82.5%) | Sweep-both: {swp:5.1f}% | n={len(ld_all)}")
    if p12_all:
        tot = sum(1 for _, t in p12_all if t) / len(p12_all) * 100
        nar = [t for nr, t in p12_all if nr]
        wid = [t for nr, t in p12_all if not nr]
        nr_p = (sum(nar) / len(nar) * 100) if nar else 0.0
        wd_p = (sum(wid) / len(wid) * 100) if wid else 0.0
        print(f"P12 Mid Touch Rate  : {tot:5.1f}% all (NQ ref: 82.8%) | Narrow={nr_p:.1f}% vs Wide={wd_p:.1f}% | n={len(p12_all)}")
    if ib_all:
        ext = sum(1 for _, e in ib_all if e) / len(ib_all) * 100
        print(f"IB C-Period 100%Ext : {ext:5.1f}% (ES ref: 45-50%) | n={len(ib_all)}")
    if mh_all:
        rev = sum(1 for _, r in mh_all if r) / len(mh_all) * 100
        print(f"Magic Hr 07:00 Fade : {rev:5.1f}% snap to 50% mid in 3h (NQ ref: 76-83%) | n={len(mh_all)}")
    if wo_all:
        for lo_b, hi_b, lbl in [(0, 0.5, "<0.5%"), (0.5, 1.5, "0.5-1.5%"), (1.5, 3.0, "1.5-3.0%"), (3.0, 999, ">3.0%")]:
            sub = [t for dist, t in wo_all if lo_b <= dist < hi_b]
            if sub:
                print(f"Weekly Open {lbl:8s}: {sum(sub)/len(sub)*100:5.1f}% reverted Tue-Fri | n={len(sub)}")


# ---------------------------------------------------------------------------
# 4. Five TradingStats-Inspired Signal Evaluators (Strictly at sig_idx = t-1)
# ---------------------------------------------------------------------------
def _eval_strategy_entry(
    name: str, s: Dict[str, Any], sig_idx: int, entry_open: float, entry_mod: int, entry_wd: int
) -> Optional[Tuple[int, float, float, int, int]]:
    """
    Returns (side, sl_price, tp_price, exit_mod_et, max_hold_bars) strictly from bar `sig_idx` close.
    """
    if sig_idx < 120:
        return None
    cl1 = float(s["close"][sig_idx])
    cl2 = float(s["close"][sig_idx - 1])
    op1 = float(s["open"][sig_idx])
    lo1 = float(s["low"][sig_idx])
    hi1 = float(s["high"][sig_idx])
    atr = float(s["atr14"][sig_idx])
    if not (math.isfinite(atr) and atr > 0 and entry_open > 0):
        return None

    bpd = s["bpd"]

    if name == "TS1_LondonMidBreakout":
        if not (s["ld_ready"][sig_idx] and 480 <= entry_mod <= 630):
            return None
        bias = int(s["ld_bias"][sig_idx])
        ld_h, ld_l = float(s["ld_hi"][sig_idx]), float(s["ld_lo"][sig_idx])
        rng = ld_h - ld_l
        if bias == 0 or rng <= 0:
            return None
        sl_dist = max(1.0 * atr, min(2.6 * atr, 0.55 * rng))
        if bias == 1 and cl1 > ld_h and cl2 <= ld_h:
            return (1, entry_open - sl_dist, entry_open + 2.0 * sl_dist, 960, int(8 * bpd / 24))
        if bias == -1 and cl1 < ld_l and cl2 >= ld_l:
            return (-1, entry_open + sl_dist, entry_open - 2.0 * sl_dist, 960, int(8 * bpd / 24))

    elif name == "TS2_IB_NarrowCPeriod":
        if not (s["ib_ready"][sig_idx] and 660 <= entry_mod <= 690):
            return None
        tier = float(s["ib_tier"][sig_idx])
        if not (math.isfinite(tier) and 0.05 < tier <= 0.75):
            return None
        ib_h, ib_l, ib_m = float(s["ib_hi"][sig_idx]), float(s["ib_lo"][sig_idx]), float(s["ib_mid"][sig_idx])
        rng = ib_h - ib_l
        if rng <= 0:
            return None
        if cl1 > ib_h and not s["ib_broke_lo_pre"][sig_idx]:
            sl_dist = max(0.8 * atr, min(2.4 * atr, max(entry_open - ib_m, 0.5 * rng)))
            tp_dist = max(1.6 * sl_dist, rng)
            return (1, entry_open - sl_dist, entry_open + tp_dist, 960, int(6 * bpd / 24))
        if cl1 < ib_l and not s["ib_broke_hi_pre"][sig_idx]:
            sl_dist = max(0.8 * atr, min(2.4 * atr, max(ib_m - entry_open, 0.5 * rng)))
            tp_dist = max(1.6 * sl_dist, rng)
            return (-1, entry_open + sl_dist, entry_open - tp_dist, 960, int(6 * bpd / 24))

    elif name == "TS3_P12_MidReversion":
        if not (s["p12_ready"][sig_idx] and s["p12_narrow"][sig_idx] and 360 <= entry_mod <= 630):
            return None
        ph, pl, pm = float(s["p12_hi"][sig_idx]), float(s["p12_lo"][sig_idx]), float(s["p12_mid"][sig_idx])
        rng = ph - pl
        if rng <= 0:
            return None
        if cl1 < pm - 0.30 * rng and lo1 <= pl + 0.15 * rng and cl1 > op1:
            sl_dist = max(0.9 * atr, min(2.5 * atr, max(entry_open - min(lo1, pl) + 0.25 * atr, 0.6 * atr)))
            tp_dist = pm - entry_open
            if tp_dist >= 1.15 * sl_dist:
                return (1, entry_open - sl_dist, pm, 900, int(9 * bpd / 24))
        if cl1 > pm + 0.30 * rng and hi1 >= ph - 0.15 * rng and cl1 < op1:
            sl_dist = max(0.9 * atr, min(2.5 * atr, max(max(hi1, ph) - entry_open + 0.25 * atr, 0.6 * atr)))
            tp_dist = entry_open - pm
            if tp_dist >= 1.15 * sl_dist:
                return (-1, entry_open + sl_dist, pm, 900, int(9 * bpd / 24))

    elif name == "TS4_MagicHourFade":
        if not (s["mh_ready"][sig_idx] and 480 <= entry_mod <= 525):
            return None
        mh_h, mh_l, mh_m = float(s["mh_hi"][sig_idx]), float(s["mh_lo"][sig_idx]), float(s["mh_mid"][sig_idx])
        rng = mh_h - mh_l
        if rng < 0.4 * atr:
            return None
        # Early breakout stall -> fade to 50% midpoint
        if mh_h + 0.10 * rng <= hi1 <= mh_h + 0.90 * rng and cl1 < op1:
            sl_dist = max(0.9 * atr, (hi1 + 0.25 * atr) - entry_open)
            tp_dist = entry_open - mh_m
            if tp_dist >= 1.0 * sl_dist:
                return (-1, entry_open + sl_dist, mh_m, 660, int(3 * bpd / 24))
        if mh_l - 0.90 * rng <= lo1 <= mh_l - 0.10 * rng and cl1 > op1:
            sl_dist = max(0.9 * atr, entry_open - (lo1 - 0.25 * atr))
            tp_dist = mh_m - entry_open
            if tp_dist >= 1.0 * sl_dist:
                return (1, entry_open - sl_dist, mh_m, 660, int(3 * bpd / 24))

    elif name == "TS5_WeeklyOpenMeanRev":
        if not (s["wo_ready"][sig_idx] and not s["wo_touched"][sig_idx]):
            return None
        if not ((entry_wd == 1 and entry_mod >= 585) or (2 <= entry_wd <= 3)):
            return None
        wo = float(s["wo_px"][sig_idx])
        tue_d = float(s["wo_tue_dist"][sig_idx])
        if not (math.isfinite(wo) and math.isfinite(tue_d)):
            return None
        dist_pct = abs(entry_open - wo) / max(wo, 1e-8)
        # TradingStats rule: trade small/medium gap, skip extreme away-trend gap
        if not (0.0035 <= dist_pct <= 0.022):
            return None
        ema20, ema100 = float(s["ema20"][sig_idx]), float(s["ema100"][sig_idx])
        if entry_open < wo and cl1 > op1 and not (ema20 < ema100 * 0.992):
            sl_dist = max(1.1 * atr, min(3.0 * atr, 0.85 * (wo - entry_open)))
            if (wo - entry_open) >= 1.0 * sl_dist:
                return (1, entry_open - sl_dist, wo, 960, int(72 * bpd / 24))
        if entry_open > wo and cl1 < op1 and not (ema20 > ema100 * 1.008):
            sl_dist = max(1.1 * atr, min(3.0 * atr, 0.85 * (entry_open - wo)))
            if (entry_open - wo) >= 1.0 * sl_dist:
                return (-1, entry_open + sl_dist, wo, 960, int(72 * bpd / 24))

    return None


ALL_STRATS = [
    "TS1_LondonMidBreakout",
    "TS2_IB_NarrowCPeriod",
    "TS3_P12_MidReversion",
    "TS4_MagicHourFade",
    "TS5_WeeklyOpenMeanRev",
]


# ---------------------------------------------------------------------------
# 5. Backtest Engine (Strict Causality, Real Fees, Compounding, DD Throttle)
# ---------------------------------------------------------------------------
@dataclass
class Pos:
    symbol: str
    strat: str
    side: int
    entry_idx: int
    entry_date: int
    entry_week: int
    exit_mod: int
    max_hold: int
    entry_px: float
    qty: float
    margin: float
    sl_px: float
    tp_px: float
    sl_dist: float
    entry_fee: float
    liq_px: float


def run_backtest(
    strat_names: List[str],
    sess_map: Dict[str, Dict[str, Any]],
    timestamps: pd.DatetimeIndex,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    symbols = list(sess_map.keys())
    n = len(timestamps)
    warmup = 150
    oos_idx = warmup + int((n - warmup) * (1.0 - args.oos_ratio))

    cash = float(args.capital)
    eq_curve = np.full(n, cash, dtype=np.float64)
    open_pos: Dict[str, Pos] = {}
    trades: List[Tuple[int, float, float, float, str]] = []  # (exit_idx, net_pnl, r_mult, fee, reason)
    fired_key = set()

    peak_eq = cash
    day_key = -1
    day_start_eq = cash
    prev_eq = cash
    busted = False

    for t in range(warmup, n):
        cur_d = int(sess_map[symbols[0]]["et"]["et_date"][t])
        cur_mod = int(sess_map[symbols[0]]["et"]["et_mod"][t])
        cur_wd = int(sess_map[symbols[0]]["et"]["et_wd"][t])
        cur_wk = int(sess_map[symbols[0]]["et"]["et_week"][t])

        if cur_d != day_key:
            day_key = cur_d
            day_start_eq = prev_eq

        daily_halted = ((prev_eq - day_start_eq) / max(day_start_eq, 1e-8)) <= -0.06

        # 1. Exits (worst-case order: LIQ -> SL -> TP -> TIME)
        for sym in list(open_pos.keys()):
            pos = open_pos[sym]
            s = sess_map[sym]
            hi, lo, op_t = float(s["high"][t]), float(s["low"][t]), float(s["open"][t])

            if pos.side > 0:
                hit_liq = lo <= pos.liq_px
                hit_sl = lo <= pos.sl_px
                hit_tp = hi >= pos.tp_px
            else:
                hit_liq = hi >= pos.liq_px
                hit_sl = hi >= pos.sl_px
                hit_tp = lo <= pos.tp_px

            is_time = (
                (t - pos.entry_idx) >= pos.max_hold
                or (pos.strat == "TS5_WeeklyOpenMeanRev" and (cur_wk != pos.entry_week or (cur_wd == 4 and cur_mod >= pos.exit_mod)))
                or (pos.strat != "TS5_WeeklyOpenMeanRev" and (cur_d != pos.entry_date or cur_mod >= pos.exit_mod))
            )

            reason, raw_px = None, op_t
            if hit_liq and (not hit_sl or (pos.side > 0 and pos.liq_px >= pos.sl_px) or (pos.side < 0 and pos.liq_px <= pos.sl_px)):
                reason, raw_px = "LIQ", pos.liq_px
            elif hit_sl:
                reason, raw_px = "SL", pos.sl_px
            elif hit_tp:
                reason, raw_px = "TP", pos.tp_px
            elif is_time:
                reason, raw_px = "TIME", op_t

            if reason is not None:
                if reason == "TP":
                    fill_px = raw_px
                else:
                    fill_px = raw_px * (1.0 - args.slip if pos.side > 0 else 1.0 + args.slip)
                gross = pos.side * pos.qty * (fill_px - pos.entry_px)
                ex_fee = pos.qty * fill_px * args.fee
                net = gross - pos.entry_fee - ex_fee
                cash_delta = gross - ex_fee
                if reason == "LIQ" and net < -pos.margin:
                    cash_delta += (-pos.margin - net)
                    net = -pos.margin
                cash += cash_delta
                r_m = net / max(pos.qty * pos.sl_dist, 1e-8)
                trades.append((t, net, r_m, pos.entry_fee + ex_fee, reason))
                del open_pos[sym]

        # 2. Bust check
        mtm = cash + sum(p.side * p.qty * (float(sess_map[sym]["close"][t]) - p.entry_px) for sym, p in open_pos.items())
        if mtm <= args.bust:
            eq_curve[t:] = max(0.0, mtm)
            busted = True
            break

        # 3. Entries (strictly from sig_idx = t - 1 close, filled at open[t])
        if not daily_halted and len(open_pos) < args.max_pos:
            # Drawdown throttle: cut risk smoothly when down >15% from peak
            dd_now = (peak_eq - prev_eq) / max(peak_eq, 1e-8)
            risk_mult = 0.55 if dd_now >= 0.15 else 1.0
            eff_risk_pct = args.risk_pct * risk_mult

            for sym in symbols:
                if sym in open_pos or len(open_pos) >= args.max_pos:
                    continue
                s = sess_map[sym]
                op_t = float(s["open"][t])
                for sn in strat_names:
                    fkey = (sym, sn, cur_wk if sn == "TS5_WeeklyOpenMeanRev" else cur_d)
                    if fkey in fired_key:
                        continue
                    sig = _eval_strategy_entry(sn, s, t - 1, op_t, cur_mod, cur_wd)
                    if sig is None:
                        continue
                    side, sl_px, tp_px, ex_mod, max_h = sig
                    entry_px = op_t * (1.0 + args.slip if side > 0 else 1.0 - args.slip)
                    sl_dist = side * (entry_px - sl_px)
                    tp_dist = side * (tp_px - entry_px)
                    if sl_dist <= entry_px * 0.0015 or tp_dist <= sl_dist * 0.4:
                        continue

                    sl_pct = sl_dist / entry_px
                    # Cost guard: reject trades where round-trip fee+slip exceeds 25% of SL distance
                    if (2.0 * (args.fee + args.slip)) / sl_pct > 0.25:
                        continue

                    used_m = sum(p.margin for p in open_pos.values())
                    free_eq = max(0.0, prev_eq - used_m)
                    if free_eq < 2.0:
                        continue
                    same_dir = any(p.side == side for p in open_pos.values())
                    corr_m = 0.70 if same_dir else 1.0
                    notional = min((prev_eq * eff_risk_pct * corr_m) / sl_pct, free_eq * args.leverage * 0.92)
                    if notional < args.min_notional:
                        continue

                    qty = notional / entry_px
                    margin = notional / args.leverage
                    en_fee = notional * args.fee
                    cash -= en_fee
                    liq_px = entry_px * (1.0 - 1.0 / args.leverage + 0.005) if side > 0 else entry_px * (1.0 + 1.0 / args.leverage - 0.005)
                    open_pos[sym] = Pos(
                        symbol=sym, strat=sn, side=side, entry_idx=t, entry_date=cur_d, entry_week=cur_wk,
                        exit_mod=ex_mod, max_hold=max_h, entry_px=entry_px, qty=qty, margin=margin,
                        sl_px=sl_px, tp_px=tp_px, sl_dist=sl_dist, entry_fee=en_fee, liq_px=liq_px,
                    )
                    fired_key.add(fkey)
                    break

        eq_end = cash + sum(p.side * p.qty * (float(sess_map[sym]["close"][t]) - p.entry_px) for sym, p in open_pos.items())
        eq_curve[t] = max(0.0, eq_end)
        prev_eq = eq_curve[t]
        peak_eq = max(peak_eq, prev_eq)

    def _slice(tr_list, eq_sl, eq0):
        final_e = float(eq_sl[-1]) if len(eq_sl) else eq0
        pks = np.maximum.accumulate(np.maximum(eq_sl, 1e-8))
        mdd = float(np.max((pks - eq_sl) / pks) * 100.0) if len(eq_sl) else 0.0
        if not tr_list:
            return {"n": 0, "ret": 0.0, "wr": 0.0, "pf": 0.0, "exp_r": 0.0, "mdd": mdd, "eq": final_e, "fees": 0.0}
        pnls = np.array([x[1] for x in tr_list])
        rs = np.array([x[2] for x in tr_list])
        gw, gl = float(pnls[pnls > 0].sum()), float(abs(pnls[pnls < 0].sum()))
        pf = gw / gl if gl > 1e-9 else (99.9 if gw > 0 else 0.0)
        return {
            "n": len(tr_list),
            "ret": (final_e / max(eq0, 1e-8) - 1.0) * 100.0,
            "wr": float(np.mean(pnls >= 0) * 100.0),
            "pf": min(pf, 99.9),
            "exp_r": float(np.mean(rs)),
            "mdd": mdd,
            "eq": final_e,
            "fees": float(sum(x[3] for x in tr_list)),
        }

    full_m = _slice(trades, eq_curve[warmup:], args.capital)
    oos_tr = [x for x in trades if x[0] >= oos_idx]
    oos_m = _slice(oos_tr, eq_curve[oos_idx:], max(float(eq_curve[oos_idx - 1]), 1e-8))
    total_months = max(1.0, (timestamps[-1] - timestamps[warmup]).total_seconds() / (30.44 * 86400.0))
    cagr_m = ((full_m["eq"] / max(args.capital, 1e-8)) ** (1.0 / total_months) - 1.0) * 100.0 if full_m["eq"] > 0 else -100.0
    return {"full": full_m, "oos": oos_m, "monthly_pct": cagr_m, "busted": busted, "oos_start": timestamps[oos_idx].strftime("%Y-%m-%d")}


# ---------------------------------------------------------------------------
# 6. Live Right-Now Scanner & Actionable Levels
# ---------------------------------------------------------------------------
def print_live_scanner(sess_map: Dict[str, Dict[str, Any]], live_prices: Dict[str, float], args: argparse.Namespace) -> None:
    print(f"\n=== LIVE TRADINGSTATS-CRYPTO SCANNER ({_now_et_str()}) ===")
    for sym, s in sess_map.items():
        i = len(s["close"]) - 1
        px = live_prices[sym]
        et_mod = int(s["et"]["et_mod"][i])
        et_wd = int(s["et"]["et_wd"][i])

        ld_str = (
            f"[{s['ld_lo'][i]:.2f} .. {s['ld_hi'][i]:.2f}] mid={s['ld_mid'][i]:.2f} bias={int(s['ld_bias'][i]):+d}"
            if s["ld_ready"][i] else "forming (02:00-08:00 ET)"
        )
        p12_str = (
            f"[{s['p12_lo'][i]:.2f} .. {s['p12_hi'][i]:.2f}] mid={s['p12_mid'][i]:.2f} ({'NARROW' if s['p12_narrow'][i] else 'WIDE'})"
            if s["p12_ready"][i] else "forming (18:00-06:00 ET)"
        )
        wo_str = (
            f"{s['wo_px'][i]:.2f} (dist={(px - s['wo_px'][i]) / s['wo_px'][i] * 100:+.2f}%, touched={bool(s['wo_touched'][i])})"
            if s["wo_ready"][i] else "n/a"
        )
        print(f"\n[{sym}] Live=${px:.2f} | LastClosed={s['et']['et_ts'][i].strftime('%Y-%m-%d %H:%M')} ET")
        print(f"  London : {ld_str}")
        print(f"  P12    : {p12_str}")
        print(f"  WkOpen : {wo_str}")

        fired = False
        for sn in ALL_STRATS:
            sig = _eval_strategy_entry(sn, s, i, px, et_mod, et_wd)
            if sig is not None:
                side, sl_px, tp_px, _, _ = sig
                sl_dist = abs(px - sl_px)
                notional = min(args.capital * args.risk_pct / max(sl_dist / px, 1e-6), args.capital * args.leverage * 0.92)
                print(
                    f"  >>> LIVE SIGNAL [{sn}]: {'LONG' if side > 0 else 'SHORT'} @ ~{px:.2f} | "
                    f"SL={sl_px:.2f} | TP={tp_px:.2f} | Notional=${notional:.2f}"
                )
                fired = True
        if not fired:
            print("  No active entry trigger on last closed bar — watch session levels above.")


def main() -> None:
    ap = argparse.ArgumentParser(description="TradingStats.net strategies adapted & verified live on Crypto Futures")
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT")
    ap.add_argument("--timeframe", default="15m", choices=["15m", "30m", "1h"])
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--capital", type=float, default=50.0)
    ap.add_argument("--risk-pct", type=float, default=0.02)
    ap.add_argument("--leverage", type=float, default=6.0)
    ap.add_argument("--fee", type=float, default=0.0005)
    ap.add_argument("--slip", type=float, default=0.0003)
    ap.add_argument("--min-notional", type=float, default=5.0)
    ap.add_argument("--max-pos", type=int, default=2)
    ap.add_argument("--oos-ratio", type=float, default=0.35)
    ap.add_argument("--bust", type=float, default=10.0)
    ap.add_argument("--cache-dir", default="ts_cache")
    args = ap.parse_args()

    syms = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    print(f"[INIT] Loading {syms} | TF={args.timeframe} | {args.months}m | Capital=${args.capital:.2f} | Risk={args.risk_pct*100:.1f}%")

    raw_map: Dict[str, pd.DataFrame] = {}
    live_prices: Dict[str, float] = {}
    for sym in syms:
        df, lp = load_symbol_data(sym, args.timeframe, args.months, args.cache_dir)
        raw_map[sym] = df
        live_prices[sym] = lp
        print(f"[DATA] {sym}: {len(df):,} closed bars ({df.index[0].strftime('%Y-%m-%d')} -> {df.index[-1].strftime('%Y-%m-%d')}) | Live=${lp:.2f}")

    common = raw_map[syms[0]].index
    for sym in syms[1:]:
        common = common.intersection(raw_map[sym].index)
    common = common.sort_values()
    sess_map = {sym: build_causal_sessions(raw_map[sym].loc[common], args.timeframe) for sym in syms}

    print_empirical_verification(sess_map)

    print(f"\n=== BACKTEST RESULTS (Zero-Lookahead | Fee={args.fee*100:.3f}% Slip={args.slip*100:.3f}%/side) ===")
    print(f"{'Strategy':24s} | {'Eq($)':>8s} | {'Ret%':>7s} | {'Mo%':>6s} | {'WR%':>5s} | {'PF':>4s} | {'DD%':>5s} | {'Tr':>4s} | {'OOS%':>7s} | {'OOS_PF':>6s} | Status")
    print("-" * 112)
    for group_name, s_list in [(sn, [sn]) for sn in ALL_STRATS] + [("PORTFOLIO_ALL_5", ALL_STRATS)]:
        res = run_backtest(s_list, sess_map, common, args)
        fm, om = res["full"], res["oos"]
        st = "BUST" if res["busted"] else "ALIVE"
        print(
            f"{group_name:24s} | {fm['eq']:8.2f} | {fm['ret']:+7.1f} | {res['monthly_pct']:+6.2f} | "
            f"{fm['wr']:5.1f} | {fm['pf']:4.2f} | {fm['mdd']:5.1f} | {fm['n']:4d} | "
            f"{om['ret']:+7.1f} | {om['pf']:6.2f} | {st}"
        )

    print_live_scanner(sess_map, live_prices, args)


if __name__ == "__main__":
    main()
