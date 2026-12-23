from typing import Dict, Optional

import numpy as np
import pandas as pd

REGIME_NAMES = {
    0: "RANGING_LOW_VOL",
    1: "RANGING_HIGH_VOL",
    2: "TREND_UP",
    3: "TREND_DOWN",
    4: "BREAKOUT_VOLATILE",
}
UTC_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def _ensure_utc_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def _supertrend_causal(high: np.ndarray, low: np.ndarray, close: np.ndarray, atr: np.ndarray, mult: float = 3.0):
    n = len(close)
    st_dir = np.ones(n, dtype=np.float64)
    st_val = np.full(n, np.nan, dtype=np.float64)
    final_up = np.full(n, np.nan, dtype=np.float64)
    final_dn = np.full(n, np.nan, dtype=np.float64)
    hl2 = 0.5 * (high + low)
    basic_up = hl2 + mult * atr
    basic_dn = hl2 - mult * atr

    start = 0
    while start < n and not np.isfinite(atr[start]):
        start += 1
    if start >= n:
        return st_dir, st_val

    final_up[start] = basic_up[start]
    final_dn[start] = basic_dn[start]
    st_val[start] = final_dn[start]

    for i in range(start + 1, n):
        if not np.isfinite(atr[i]):
            final_up[i], final_dn[i], st_dir[i], st_val[i] = (
                final_up[i - 1],
                final_dn[i - 1],
                st_dir[i - 1],
                st_val[i - 1],
            )
            continue
        final_up[i] = (
            basic_up[i] if (basic_up[i] < final_up[i - 1] or close[i - 1] > final_up[i - 1]) else final_up[i - 1]
        )
        final_dn[i] = (
            basic_dn[i] if (basic_dn[i] > final_dn[i - 1] or close[i - 1] < final_dn[i - 1]) else final_dn[i - 1]
        )
        prev_d = st_dir[i - 1]
        if prev_d < 0 and close[i] > final_up[i]:
            st_dir[i] = 1.0
        elif prev_d > 0 and close[i] < final_dn[i]:
            st_dir[i] = -1.0
        else:
            st_dir[i] = prev_d
        st_val[i] = final_dn[i] if st_dir[i] > 0 else final_up[i]
    return st_dir, st_val


def _kalman_1d_causal(close: np.ndarray, q: float = 0.002, r: float = 0.15):
    n = len(close)
    level = np.zeros(n, dtype=np.float64)
    vel = np.zeros(n, dtype=np.float64)
    acc = np.zeros(n, dtype=np.float64)
    if n == 0:
        return level, vel, acc

    x0, x1 = float(close[0]), 0.0
    p00, p01, p11 = 1.0, 0.0, 1.0
    level[0] = x0
    for i in range(1, n):
        z = float(close[i])
        scale = max(z * 0.005, 1e-8)
        r_dyn = (r * scale) ** 2
        q_pos = (q * scale) ** 2
        q_vel = (q * scale * 0.35) ** 2

        x0_p, x1_p = x0 + x1, x1
        p00_p = p00 + 2.0 * p01 + p11 + q_pos
        p01_p = p01 + p11
        p11_p = p11 + q_vel

        s = p00_p + r_dyn
        k0, k1 = p00_p / s, p01_p / s
        innov = z - x0_p
        x0, x1 = x0_p + k0 * innov, x1_p + k1 * innov
        p00, p01, p11 = (1.0 - k0) * p00_p, (1.0 - k0) * p01_p, p11_p - k1 * p01_p

        prev_v = vel[i - 1]
        level[i] = x0
        vel[i] = x1 / max(z, 1e-8)
        acc[i] = vel[i] - prev_v
    return level, vel, acc


def _confirmed_rsi_divergences_causal(
    high: np.ndarray, low: np.ndarray, rsi: np.ndarray, left: int = 4, right: int = 4, max_lookback: int = 80
):
    n = len(high)
    bull_div = np.zeros(n, dtype=bool)
    bear_div = np.zeros(n, dtype=bool)
    last_pl_idx, last_pl_p, last_pl_r = -999, np.nan, np.nan
    last_ph_idx, last_ph_p, last_ph_r = -999, np.nan, np.nan
    for t in range(left + right, n):
        p = t - right
        if not np.isfinite(rsi[p]):
            continue
        if low[p] <= np.min(low[p - left : t + 1]) and low[p] < low[p - 1] and low[p] < low[p + 1]:
            if (
                last_pl_idx > 0
                and (p - last_pl_idx) <= max_lookback
                and low[p] < last_pl_p * 0.999
                and rsi[p] > last_pl_r + 2.0
                and last_pl_r < 42.0
            ):
                bull_div[t] = True
            last_pl_idx, last_pl_p, last_pl_r = p, low[p], rsi[p]
        if high[p] >= np.max(high[p - left : t + 1]) and high[p] > high[p - 1] and high[p] > high[p + 1]:
            if (
                last_ph_idx > 0
                and (p - last_ph_idx) <= max_lookback
                and high[p] > last_ph_p * 1.001
                and rsi[p] < last_ph_r - 2.0
                and last_ph_r > 58.0
            ):
                bear_div[t] = True
            last_ph_idx, last_ph_p, last_ph_r = p, high[p], rsi[p]
    return bull_div, bear_div


def _compute_orb_causal(high: np.ndarray, low: np.ndarray, hours: np.ndarray, day_ids: np.ndarray):
    n = len(high)
    orb_high = np.full(n, np.nan, dtype=np.float64)
    orb_low = np.full(n, np.nan, dtype=np.float64)
    orb_active = np.zeros(n, dtype=bool)
    cur_hi, cur_lo, cur_day, session_key, active = np.nan, np.nan, -1, -1, False
    for i in range(n):
        h, d = int(hours[i]), int(day_ids[i])
        if d != cur_day:
            cur_day, cur_hi, cur_lo, session_key, active = d, np.nan, np.nan, -1, False
        if h == 0:
            cur_hi, cur_lo, session_key, active = high[i], low[i], 0, False
        elif h == 4 and session_key == 0:
            cur_hi, cur_lo, active = max(cur_hi, high[i]), min(cur_lo, low[i]), False
        elif h in (7, 8):
            if h == 7 or session_key != 1:
                cur_hi, cur_lo, session_key, active = high[i], low[i], 1, False
            else:
                cur_hi, cur_lo, active = max(cur_hi, high[i]), min(cur_lo, low[i]), False
        elif 9 <= h <= 12 and session_key == 1:
            active = True
        elif h in (12, 13, 14) and session_key != 2:
            cur_hi, cur_lo, session_key, active = high[i], low[i], 2, False
        elif h == 16 and session_key == 2:
            active = True
        elif 15 <= h <= 20 and session_key in (1, 2):
            active = True
        else:
            active = session_key == 0 and h in (8, 12)
        orb_high[i], orb_low[i], orb_active[i] = cur_hi, cur_lo, active
    return orb_high, orb_low, orb_active


def _infer_bars_per_day(idx: pd.DatetimeIndex) -> int:
    if len(idx) < 5:
        return 6
    sample_idx = _ensure_utc_index(idx[: min(len(idx), 200)])
    sec_arr = ((sample_idx - UTC_EPOCH) // pd.Timedelta("1s")).to_numpy(dtype=np.float64)
    med_sec = float(np.median(np.diff(sec_arr)))
    if med_sec <= 0:
        return 6
    return max(1, int(round(86400.0 / med_sec)))


def _rolling_z(s: pd.Series, window: int, min_p: int = 20, clip: float = 5.0) -> np.ndarray:
    m = s.rolling(window, min_periods=min_p).mean()
    sd = s.rolling(window, min_periods=min_p).std().replace(0, np.nan)
    return ((s - m) / sd).fillna(0.0).clip(-clip, clip).to_numpy(dtype=np.float64)


def compute_symbol_indicators(df: pd.DataFrame, fund_df: Optional[pd.DataFrame] = None) -> Dict[str, np.ndarray]:
    """Strictly causal Technical + Contrarian Fundamental indicators."""
    idx = _ensure_utc_index(pd.DatetimeIndex(df.index))
    df_utc = df.copy()
    df_utc.index = idx
    n = len(df_utc)
    bpd = _infer_bars_per_day(idx)

    o = df_utc["open"].astype(np.float64)
    h = df_utc["high"].astype(np.float64)
    l = df_utc["low"].astype(np.float64)
    c = df_utc["close"].astype(np.float64)
    v = df_utc["volume"].astype(np.float64)

    # Moving Averages
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema100 = c.ewm(span=100, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()
    sma20 = c.rolling(20).mean()

    # Volatility & ATR
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    atr_pct = (atr14 / c.replace(0, np.nan)).fillna(0.0)
    atr_pct_rank = atr_pct.rolling(max(120, 40 * bpd), min_periods=40).rank(pct=True).fillna(0.5)

    # RSI 14
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rsi14 = (100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))).fillna(50.0)

    # MACD
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal
    macd_hist_accel = macd_hist.diff().fillna(0.0)

    # Bollinger & Keltner Squeeze
    std20 = c.rolling(20).std().fillna(0.0)
    bb_mid = sma20
    bb_upper = bb_mid + 2.0 * std20
    bb_lower = bb_mid - 2.0 * std20
    kc_upper = ema20 + 1.5 * atr14
    kc_lower = ema20 - 1.5 * atr14
    squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    squeeze_release = (~squeeze_on) & squeeze_on.shift(1, fill_value=False)

    zscore20 = ((c - sma20) / std20.replace(0, np.nan)).fillna(0.0)

    # Donchian (shifted strictly by 1)
    donch_high20 = h.rolling(20).max().shift(1)
    donch_low20 = l.rolling(20).min().shift(1)
    donch_high55 = h.rolling(55).max().shift(1)
    donch_low55 = l.rolling(55).min().shift(1)

    # ADX 14
    up_move, dn_move = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=idx)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=idx)
    atr_safe = atr14.replace(0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_safe
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_safe
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    adx14 = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().fillna(0.0)

    # StochRSI
    rsi_min, rsi_max = rsi14.rolling(14).min(), rsi14.rolling(14).max()
    stoch_raw = ((rsi14 - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)).fillna(0.5) * 100.0
    stoch_rsi_k = stoch_raw.rolling(3).mean().fillna(50.0)
    stoch_rsi_d = stoch_rsi_k.rolling(3).mean().fillna(50.0)

    # SuperTrend & Chandelier
    st_dir, st_val = _supertrend_causal(h.values, l.values, c.values, atr14.values, mult=3.0)
    chand_long = (h.rolling(22).max() - 3.0 * atr14).shift(1)
    chand_short = (l.rolling(22).min() + 3.0 * atr14).shift(1)

    # Higher Timeframe (strictly causal label='right'): 4h -> 1D, 1h -> 4h
    htf_rule = "1D" if bpd <= 8 else "4h"
    htf = (
        df_utc.resample(htf_rule, closed="left", label="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    if len(htf) > 50:
        hc = htf["close"]
        htr = pd.concat(
            [(htf["high"] - htf["low"]), (htf["high"] - hc.shift(1)).abs(), (htf["low"] - hc.shift(1)).abs()],
            axis=1,
        ).max(axis=1)
        hatr = htr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
        hst, _ = _supertrend_causal(htf["high"].values, htf["low"].values, hc.values, hatr.values, mult=2.6)
        htf_aligned = pd.DataFrame(
            {
                "htf_close": hc.values,
                "htf_ema50": hc.ewm(span=50, adjust=False).mean().values,
                "htf_ema200": hc.ewm(span=100, adjust=False).mean().values,
                "htf_st_dir": hst,
            },
            index=htf.index,
        ).reindex(idx, method="ffill")
    else:
        htf_aligned = pd.DataFrame(
            {"htf_close": c.values, "htf_ema50": ema50.values, "htf_ema200": ema200.values, "htf_st_dir": st_dir},
            index=idx,
        )

    # Anchored VWAP (Weekly for 4h so bands don't reset every 6 bars; Daily for 1h)
    anchor_key = idx.tz_convert(None).to_period("W").start_time.to_numpy() if bpd <= 8 else idx.normalize().to_numpy()
    tp = (h + l + c) / 3.0
    cum_v = v.groupby(anchor_key).cumsum().replace(0, np.nan)
    vwap = ((tp * v).groupby(anchor_key).cumsum() / cum_v).fillna(c)
    vwap_var = (((tp ** 2) * v).groupby(anchor_key).cumsum() / cum_v - vwap ** 2).clip(lower=0.0).fillna(0.0)
    vwap_std = np.sqrt(vwap_var)

    # Volume & Candle Geometry
    vol_w = max(24, 4 * bpd)
    vol_z = _rolling_z(v, window=vol_w, min_p=12, clip=8.0)
    bar_rng = (h - l).replace(0, np.nan)
    clv = (((c - l) - (h - c)) / bar_rng).fillna(0.0)
    ker14 = ((c - c.shift(14)).abs() / c.diff().abs().rolling(14).sum().replace(0, np.nan)).fillna(0.0).clip(0.0, 1.0)

    # Causal Kalman & Ichimoku (NO forward shift!)
    kalman_val, kalman_vel, kalman_acc = _kalman_1d_causal(c.values)
    tenkan = 0.5 * (h.rolling(9).max() + l.rolling(9).min())
    kijun = 0.5 * (h.rolling(26).max() + l.rolling(26).min())
    span_a_causal = 0.5 * (tenkan + kijun)
    span_b_causal = 0.5 * (h.rolling(52).max() + l.rolling(52).min())

    # Structure
    rng_s = h - l
    nr7 = (rng_s <= rng_s.rolling(7).min() * 1.00001).fillna(False)
    inside_bar = ((h < h.shift(1)) & (l > l.shift(1))).fillna(False)
    fvg_bull = (l > h.shift(2)).fillna(False) & (c.shift(1) > o.shift(1))
    fvg_bear = (h < l.shift(2)).fillna(False) & (c.shift(1) < o.shift(1))
    sweep_low = (l < donch_low20) & (c > donch_low20) & (c > o)
    sweep_high = (h > donch_high20) & (c < donch_high20) & (c < o)
    rsi_bull_div, rsi_bear_div = _confirmed_rsi_divergences_causal(h.values, l.values, rsi14.values)

    ret_1 = c.pct_change(1).fillna(0.0)
    ret_6 = c.pct_change(6).fillna(0.0)
    ret_24 = c.pct_change(24).fillna(0.0)
    dist_ema50_atr = ((c - ema50) / atr14.replace(0, np.nan)).fillna(0.0).clip(-8.0, 8.0)
    wick_up_ratio = ((h - np.maximum(o, c)) / bar_rng).fillna(0.0)
    wick_dn_ratio = ((np.minimum(o, c) - l) / bar_rng).fillna(0.0)
    body_ratio = ((c - o).abs() / bar_rng).fillna(0.0)

    # Fundamental / Contrarian Positioning Arrays (strictly causal)
    if fund_df is not None and not fund_df.empty:
        fr_s = pd.Series(fund_df["funding_rate"].values, index=idx, dtype=np.float64)
        bs_s = pd.Series(fund_df["basis_pct"].values, index=idx, dtype=np.float64)
        fng_s = pd.Series(fund_df["fng_val"].values, index=idx, dtype=np.float64)
        news_s = pd.Series(fund_df["news_sent"].values, index=idx, dtype=np.float64)
    else:
        fr_s = pd.Series(0.0, index=idx, dtype=np.float64)
        bs_s = pd.Series(0.0, index=idx, dtype=np.float64)
        fng_s = pd.Series(50.0, index=idx, dtype=np.float64)
        news_s = pd.Series(0.0, index=idx, dtype=np.float64)

    win_30d = max(60, 30 * bpd)
    win_20d = max(40, 20 * bpd)
    funding_z = _rolling_z(fr_s, window=win_30d, min_p=24, clip=4.5)
    basis_z = _rolling_z(bs_s, window=win_20d, min_p=24, clip=4.5)
    fng_z = _rolling_z(fng_s, window=win_30d, min_p=24, clip=4.0)

    # Crowding flags (contrarian fuel!)
    funding_crowded_long = (funding_z > 1.25) | (fr_s.values > 0.00045)
    funding_crowded_short = (funding_z < -1.25) | (fr_s.values < -0.00030)
    fng_extreme_fear = fng_s.values <= 28.0
    fng_extreme_greed = fng_s.values >= 72.0
    basis_hot = basis_z > 1.35
    basis_cold = basis_z < -1.35
    news_bull_shock = news_s.values > 0.35
    news_bear_shock = news_s.values < -0.35

    # Market Regime
    adx_arr, vr_arr = adx14.values, atr_pct_rank.values
    e50_arr, e200_arr = ema50.values, ema200.values
    regime = np.zeros(n, dtype=np.int32)
    for i in range(n):
        if vr_arr[i] > 0.85 and vol_z[i] > 1.3:
            regime[i] = 4  # BREAKOUT_VOLATILE
        elif adx_arr[i] >= 22.0 and e50_arr[i] > e200_arr[i]:
            regime[i] = 2  # TREND_UP
        elif adx_arr[i] >= 22.0 and e50_arr[i] < e200_arr[i]:
            regime[i] = 3  # TREND_DOWN
        elif vr_arr[i] >= 0.55:
            regime[i] = 1  # RANGING_HIGH_VOL
        else:
            regime[i] = 0  # RANGING_LOW_VOL

    hours = idx.hour.values.astype(np.int32)
    day_ids = ((idx.normalize() - UTC_EPOCH) // pd.Timedelta("1D")).to_numpy(dtype=np.int64)
    orb_high, orb_low, orb_active = _compute_orb_causal(h.values, l.values, hours, day_ids)

    return {
        "open": o.values, "high": h.values, "low": l.values, "close": c.values, "volume": v.values,
        "ema9": ema9.values, "ema20": ema20.values, "ema21": ema21.values,
        "ema50": e50_arr, "ema100": ema100.values, "ema200": e200_arr, "sma20": sma20.values,
        "atr14": atr14.values, "atr_pct": atr_pct.values, "atr_pct_rank": vr_arr,
        "rsi14": rsi14.values, "rsi_bull_div": rsi_bull_div, "rsi_bear_div": rsi_bear_div,
        "macd": macd.values, "macd_signal": macd_signal.values,
        "macd_hist": macd_hist.values, "macd_hist_accel": macd_hist_accel.values,
        "bb_mid": bb_mid.values, "bb_upper": bb_upper.values, "bb_lower": bb_lower.values,
        "squeeze_on": squeeze_on.values.astype(bool), "squeeze_release": squeeze_release.values.astype(bool),
        "zscore20": zscore20.values,
        "donch_high20": donch_high20.values, "donch_low20": donch_low20.values,
        "donch_high55": donch_high55.values, "donch_low55": donch_low55.values,
        "adx14": adx_arr, "plus_di": plus_di.fillna(0.0).values, "minus_di": minus_di.fillna(0.0).values,
        "stoch_rsi_k": stoch_rsi_k.values, "stoch_rsi_d": stoch_rsi_d.values,
        "supertrend_dir": st_dir, "supertrend_val": st_val,
        "chand_long": chand_long.values, "chand_short": chand_short.values,
        "htf_close": htf_aligned["htf_close"].fillna(c).values,
        "htf_ema50": htf_aligned["htf_ema50"].fillna(ema50).values,
        "htf_ema200": htf_aligned["htf_ema200"].fillna(ema200).values,
        "htf_st_dir": htf_aligned["htf_st_dir"].fillna(1.0).values,
        "vwap": vwap.values, "vwap_std": vwap_std.values,
        "vol_z": vol_z, "clv": clv.values, "ker14": ker14.values,
        "kalman_val": kalman_val, "kalman_vel": kalman_vel, "kalman_acc": kalman_acc,
        "ichi_tenkan": tenkan.values, "ichi_kijun": kijun.values,
        "ichi_span_a": span_a_causal.values, "ichi_span_b": span_b_causal.values,
        "nr7": nr7.values.astype(bool), "inside_bar": inside_bar.values.astype(bool),
        "fvg_bull": fvg_bull.values.astype(bool), "fvg_bear": fvg_bear.values.astype(bool),
        "sweep_low": sweep_low.values.astype(bool), "sweep_high": sweep_high.values.astype(bool),
        "orb_high": orb_high, "orb_low": orb_low, "orb_active": orb_active,
        "ret_1": ret_1.values, "ret_6": ret_6.values, "ret_24": ret_24.values,
        "dist_ema50_atr": dist_ema50_atr.values,
        "wick_up_ratio": wick_up_ratio.values, "wick_dn_ratio": wick_dn_ratio.values, "body_ratio": body_ratio.values,
        # Fundamentals & Contrarian Positioning
        "funding_rate": fr_s.values, "funding_z": funding_z,
        "funding_crowded_long": funding_crowded_long.astype(bool),
        "funding_crowded_short": funding_crowded_short.astype(bool),
        "basis_pct": bs_s.values, "basis_z": basis_z,
        "basis_hot": basis_hot.astype(bool), "basis_cold": basis_cold.astype(bool),
        "fng_val": fng_s.values, "fng_z": fng_z,
        "fng_extreme_fear": fng_extreme_fear.astype(bool),
        "fng_extreme_greed": fng_extreme_greed.astype(bool),
        "news_sent": news_s.values,
        "news_bull_shock": news_bull_shock.astype(bool),
        "news_bear_shock": news_bear_shock.astype(bool),
        "regime": regime, "hour_utc": hours, "day_id": day_ids,
    }


def build_universe_indicators(
    aligned_ohlcv: Dict[str, pd.DataFrame],
    aligned_funds: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    ind_map = {
        sym: compute_symbol_indicators(df, aligned_funds.get(sym) if aligned_funds else None)
        for sym, df in aligned_ohlcv.items()
    }
    leader_sym = "BTCUSDT" if "BTCUSDT" in ind_map else list(ind_map.keys())[0]
    btc = ind_map[leader_sym]
    btc_trend = np.where(btc["ema50"] > btc["ema200"], 1.0, np.where(btc["ema50"] < btc["ema200"], -1.0, 0.0))
    btc_close = pd.Series(btc["close"], index=aligned_ohlcv[leader_sym].index)

    for sym, ind in ind_map.items():
        ind["btc_trend"] = btc_trend.copy()
        ind["btc_ret_6"] = btc["ret_6"].copy()
        ind["btc_funding_z"] = btc["funding_z"].copy()
        if sym == leader_sym:
            cs = pd.Series(ind["close"])
            ema120 = cs.ewm(span=120, adjust=False).mean()
            diff = cs / ema120.replace(0, np.nan) - 1.0
            ind["ratio_z_vs_btc"] = _rolling_z(diff, window=120, min_p=30, clip=4.5)
        else:
            ratio = pd.Series(ind["close"], index=aligned_ohlcv[sym].index) / btc_close.replace(0, np.nan)
            ind["ratio_z_vs_btc"] = _rolling_z(ratio, window=120, min_p=30, clip=4.5)
    return ind_map
