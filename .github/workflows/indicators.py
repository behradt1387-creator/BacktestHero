from typing import Dict

import numpy as np
import pandas as pd

REGIME_NAMES = {
    0: "RANGING_LOW_VOL",
    1: "RANGING_HIGH_VOL",
    2: "TREND_UP",
    3: "TREND_DOWN",
    4: "BREAKOUT_VOLATILE",
}


def _supertrend_causal(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, atr: np.ndarray, mult: float = 3.0
):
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
    st_dir[start] = 1.0
    st_val[start] = final_dn[start]

    for i in range(start + 1, n):
        if not np.isfinite(atr[i]):
            final_up[i] = final_up[i - 1]
            final_dn[i] = final_dn[i - 1]
            st_dir[i] = st_dir[i - 1]
            st_val[i] = st_val[i - 1]
            continue

        if basic_up[i] < final_up[i - 1] or close[i - 1] > final_up[i - 1]:
            final_up[i] = basic_up[i]
        else:
            final_up[i] = final_up[i - 1]

        if basic_dn[i] > final_dn[i - 1] or close[i - 1] < final_dn[i - 1]:
            final_dn[i] = basic_dn[i]
        else:
            final_dn[i] = final_dn[i - 1]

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
    """Lightweight causal 1D constant-velocity Kalman filter."""
    n = len(close)
    level = np.zeros(n, dtype=np.float64)
    vel = np.zeros(n, dtype=np.float64)
    acc = np.zeros(n, dtype=np.float64)
    if n == 0:
        return level, vel, acc

    x0 = float(close[0])
    x1 = 0.0
    p00, p01, p11 = 1.0, 0.0, 1.0
    level[0] = x0

    for i in range(1, n):
        # Adapt observation noise to price scale so filter is coin-agnostic
        z = float(close[i])
        scale = max(z * 0.005, 1e-8)
        r_dyn = (r * scale) ** 2
        q_pos = (q * scale) ** 2
        q_vel = (q * scale * 0.35) ** 2

        # Predict
        x0_p = x0 + x1
        x1_p = x1
        p00_p = p00 + 2.0 * p01 + p11 + q_pos
        p01_p = p01 + p11
        p11_p = p11 + q_vel

        # Update
        s = p00_p + r_dyn
        k0 = p00_p / s
        k1 = p01_p / s
        innov = z - x0_p
        x0 = x0_p + k0 * innov
        x1 = x1_p + k1 * innov

        p00 = (1.0 - k0) * p00_p
        p01 = (1.0 - k0) * p01_p
        p11 = p11_p - k1 * p01_p

        prev_v = vel[i - 1]
        level[i] = x0
        vel[i] = x1 / max(z, 1e-8)
        acc[i] = vel[i] - prev_v

    return level, vel, acc


def _confirmed_rsi_divergences_causal(
    high: np.ndarray,
    low: np.ndarray,
    rsi: np.ndarray,
    left: int = 4,
    right: int = 4,
    max_lookback: int = 80,
):
    """Pivots are emitted ONLY at bar t = pivot_idx + right (zero future peek)."""
    n = len(high)
    bull_div = np.zeros(n, dtype=bool)
    bear_div = np.zeros(n, dtype=bool)

    last_pl_idx, last_pl_price, last_pl_rsi = -999, np.nan, np.nan
    last_ph_idx, last_ph_price, last_ph_rsi = -999, np.nan, np.nan

    for t in range(left + right, n):
        p = t - right
        if not np.isfinite(rsi[p]):
            continue

        win_low = low[p - left : t + 1]
        if low[p] <= np.min(win_low) and low[p] < low[p - 1] and low[p] < low[p + 1]:
            if (
                last_pl_idx > 0
                and (p - last_pl_idx) <= max_lookback
                and low[p] < last_pl_price * 0.999
                and rsi[p] > last_pl_rsi + 2.0
                and last_pl_rsi < 42.0
            ):
                bull_div[t] = True
            last_pl_idx = p
            last_pl_price = low[p]
            last_pl_rsi = rsi[p]

        win_high = high[p - left : t + 1]
        if high[p] >= np.max(win_high) and high[p] > high[p - 1] and high[p] > high[p + 1]:
            if (
                last_ph_idx > 0
                and (p - last_ph_idx) <= max_lookback
                and high[p] > last_ph_price * 1.001
                and rsi[p] < last_ph_rsi - 2.0
                and last_ph_rsi > 58.0
            ):
                bear_div[t] = True
            last_ph_idx = p
            last_ph_price = high[p]
            last_ph_rsi = rsi[p]

    return bull_div, bear_div


def _compute_orb_causal(high: np.ndarray, low: np.ndarray, hours: np.ndarray, day_ids: np.ndarray):
    """Causal London (07-08 UTC) & NY (13-14 UTC) opening range breakout bounds."""
    n = len(high)
    orb_high = np.full(n, np.nan, dtype=np.float64)
    orb_low = np.full(n, np.nan, dtype=np.float64)
    orb_active = np.zeros(n, dtype=bool)

    cur_hi = np.nan
    cur_lo = np.nan
    cur_day = -1
    session_key = -1
    active = False

    for i in range(n):
        h = int(hours[i])
        d = int(day_ids[i])
        if d != cur_day:
            cur_day = d
            cur_hi = np.nan
            cur_lo = np.nan
            session_key = -1
            active = False

        if h == 7:
            cur_hi, cur_lo, session_key, active = high[i], low[i], 1, False
        elif h == 8 and session_key == 1:
            cur_hi, cur_lo, active = max(cur_hi, high[i]), min(cur_lo, low[i]), False
        elif 9 <= h <= 12 and session_key == 1:
            active = True
        elif h == 13:
            cur_hi, cur_lo, session_key, active = high[i], low[i], 2, False
        elif h == 14 and session_key == 2:
            cur_hi, cur_lo, active = max(cur_hi, high[i]), min(cur_lo, low[i]), False
        elif 15 <= h <= 20 and session_key == 2:
            active = True
        else:
            active = False

        orb_high[i] = cur_hi
        orb_low[i] = cur_lo
        orb_active[i] = active

    return orb_high, orb_low, orb_active


def compute_symbol_indicators(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Compute strictly causal technical indicators (zero future peeking)."""
    idx = df.index
    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    c = df["close"].astype(np.float64)
    v = df["volume"].astype(np.float64)

    # Moving averages
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema100 = c.ewm(span=100, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()

    # True Range & ATR (Wilder RMA)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    atr_pct = (atr14 / c.replace(0, np.nan)).fillna(0.0)
    atr_pct_rank = atr_pct.rolling(500, min_periods=50).rank(pct=True).fillna(0.5)

    # RSI 14 (Wilder)
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi14 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal
    macd_hist_accel = macd_hist.diff().fillna(0.0)

    # Bollinger & Keltner Squeeze
    std20 = c.rolling(20).std().fillna(0.0)
    bb_mid = sma20
    bb_upper = bb_mid + 2.0 * std20
    bb_lower = bb_mid - 2.0 * std20
    bb_width = ((bb_upper - bb_lower) / bb_mid.replace(0, np.nan)).fillna(0.0)
    bb_width_pct_rank = bb_width.rolling(240, min_periods=40).rank(pct=True).fillna(0.5)

    kc_mid = ema20 = c.ewm(span=20, adjust=False).mean()
    kc_upper = kc_mid + 1.5 * atr14
    kc_lower = kc_mid - 1.5 * atr14
    squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    squeeze_release = (~squeeze_on) & squeeze_on.shift(1, fill_value=False)

    # Z-score
    zscore20 = ((c - sma20) / std20.replace(0, np.nan)).fillna(0.0)

    # Donchian Channels (strictly shifted by 1 so breakout compares against PRIOR bars)
    donch_high10 = h.rolling(10).max().shift(1)
    donch_low10 = l.rolling(10).min().shift(1)
    donch_high20 = h.rolling(20).max().shift(1)
    donch_low20 = l.rolling(20).min().shift(1)
    donch_high55 = h.rolling(55).max().shift(1)
    donch_low55 = l.rolling(55).min().shift(1)

    # ADX 14
    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=idx)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=idx)
    atr_safe = atr14.replace(0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_safe
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_safe
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    adx14 = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().fillna(0.0)

    # StochRSI
    rsi_min = rsi14.rolling(14).min()
    rsi_max = rsi14.rolling(14).max()
    stoch_raw = ((rsi14 - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)).fillna(0.5) * 100.0
    stoch_rsi_k = stoch_raw.rolling(3).mean().fillna(50.0)
    stoch_rsi_d = stoch_rsi_k.rolling(3).mean().fillna(50.0)

    # SuperTrend 1h
    st_dir, st_val = _supertrend_causal(h.values, l.values, c.values, atr14.values, mult=3.0)

    # Chandelier Exit bands (shifted by 1 for trailing reference)
    chand_long = (h.rolling(22).max() - 3.0 * atr14).shift(1)
    chand_short = (l.rolling(22).min() + 3.0 * atr14).shift(1)

    # Strictly Causal Higher-Timeframe (4h): label='right' guarantees a bucket is visible
    # ONLY once its entire 4h window has completely elapsed!
    htf = (
        df.resample("4h", closed="left", label="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    if len(htf) > 50:
        htf_c = htf["close"]
        htf_prev_c = htf_c.shift(1)
        htf_tr = pd.concat(
            [(htf["high"] - htf["low"]), (htf["high"] - htf_prev_c).abs(), (htf["low"] - htf_prev_c).abs()],
            axis=1,
        ).max(axis=1)
        htf_atr = htf_tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
        htf_st_dir, _ = _supertrend_causal(
            htf["high"].values, htf["low"].values, htf_c.values, htf_atr.values, mult=2.8
        )
        htf_df = pd.DataFrame(
            {
                "htf_close": htf_c.values,
                "htf_ema50": htf_c.ewm(span=50, adjust=False).mean().values,
                "htf_ema200": htf_c.ewm(span=200, adjust=False).mean().values,
                "htf_st_dir": htf_st_dir,
            },
            index=htf.index,
        )
        htf_aligned = htf_df.reindex(idx, method="ffill")
    else:
        htf_aligned = pd.DataFrame(
            {"htf_close": c.values, "htf_ema50": ema200.values, "htf_ema200": ema200.values, "htf_st_dir": st_dir},
            index=idx,
        )

    # Daily UTC anchored cumulative VWAP & causal running std
    day_key = idx.normalize()
    tp = (h + l + c) / 3.0
    cum_v = v.groupby(day_key).cumsum().replace(0, np.nan)
    cum_tpv = (tp * v).groupby(day_key).cumsum()
    cum_tp2v = ((tp ** 2) * v).groupby(day_key).cumsum()
    vwap = (cum_tpv / cum_v).fillna(c)
    vwap_var = ((cum_tp2v / cum_v) - (vwap ** 2)).clip(lower=0.0).fillna(0.0)
    vwap_std = np.sqrt(vwap_var)

    # Volume z-score & Close Location Value (buying/selling pressure proxy)
    vol_mean = v.rolling(48).mean()
    vol_std = v.rolling(48).std().replace(0, np.nan)
    vol_z = ((v - vol_mean) / vol_std).fillna(0.0).clip(-5.0, 8.0)
    bar_rng = (h - l).replace(0, np.nan)
    clv = (((c - l) - (h - c)) / bar_rng).fillna(0.0)

    # Kaufman Efficiency Ratio (14)
    net_chg = (c - c.shift(14)).abs()
    tot_chg = c.diff().abs().rolling(14).sum().replace(0, np.nan)
    ker14 = (net_chg / tot_chg).fillna(0.0).clip(0.0, 1.0)

    # Causal 1D Kalman Filter
    kalman_val, kalman_vel, kalman_acc = _kalman_1d_causal(c.values)

    # Causal Ichimoku (NO forward displacement!)
    tenkan = 0.5 * (h.rolling(9).max() + l.rolling(9).min())
    kijun = 0.5 * (h.rolling(26).max() + l.rolling(26).min())
    span_a_causal = 0.5 * (tenkan + kijun)
    span_b_causal = 0.5 * (h.rolling(52).max() + l.rolling(52).min())

    # NR7 & Inside Bar
    rng_s = h - l
    nr7 = (rng_s <= rng_s.rolling(7).min() * 1.00001).fillna(False)
    inside_bar = ((h < h.shift(1)) & (l > l.shift(1))).fillna(False)

    # Fair Value Gap (3-bar causal imbalance confirmed at bar t)
    fvg_bull = (l > h.shift(2)).fillna(False) & (c.shift(1) > o.shift(1))
    fvg_bear = (h < l.shift(2)).fillna(False) & (c.shift(1) < o.shift(1))

    # Liquidity Sweep (wick takes prior 20-bar high/low and closes back inside)
    sweep_low = (l < donch_low20) & (c > donch_low20) & (c > o)
    sweep_high = (h > donch_high20) & (c < donch_high20) & (c < o)

    # Confirmed RSI divergences (delayed strictly by right=4 bars)
    rsi_bull_div, rsi_bear_div = _confirmed_rsi_divergences_causal(h.values, l.values, rsi14.values)

    # Returns & candle geometry
    ret_1 = c.pct_change(1).fillna(0.0)
    ret_6 = c.pct_change(6).fillna(0.0)
    ret_24 = c.pct_change(24).fillna(0.0)
    dist_ema50_atr = ((c - ema50) / atr14.replace(0, np.nan)).fillna(0.0).clip(-8.0, 8.0)
    wick_up_ratio = ((h - np.maximum(o, c)) / bar_rng).fillna(0.0)
    wick_dn_ratio = ((np.minimum(o, c) - l) / bar_rng).fillna(0.0)
    body_ratio = ((c - o).abs() / bar_rng).fillna(0.0)

    # Market Regime (causal classification using ONLY past/current bar)
    adx_arr = adx14.values
    vr_arr = atr_pct_rank.values
    ema50_arr = ema50.values
    ema200_arr = ema200.values
    vz_arr = vol_z.values
    n = len(df)
    regime = np.zeros(n, dtype=np.int32)
    for i in range(n):
        if vr_arr[i] > 0.85 and vz_arr[i] > 1.5:
            regime[i] = 4  # BREAKOUT_VOLATILE
        elif adx_arr[i] >= 24.0 and ema50_arr[i] > ema200_arr[i]:
            regime[i] = 2  # TREND_UP
        elif adx_arr[i] >= 24.0 and ema50_arr[i] < ema200_arr[i]:
            regime[i] = 3  # TREND_DOWN
        elif vr_arr[i] >= 0.55:
            regime[i] = 1  # RANGING_HIGH_VOL
        else:
            regime[i] = 0  # RANGING_LOW_VOL

    hours = idx.hour.values.astype(np.int32)
    day_of_week = idx.dayofweek.values.astype(np.int32)
    day_ids = (idx.normalize().asi8 // 86_400_000_000_000).astype(np.int64)
    orb_high, orb_low, orb_active = _compute_orb_causal(h.values, l.values, hours, day_ids)

    return {
        "open": o.values,
        "high": h.values,
        "low": l.values,
        "close": c.values,
        "volume": v.values,
        "ema9": ema9.values,
        "ema20": ema20.values,
        "ema21": ema21.values,
        "ema50": ema50.values,
        "ema100": ema100.values,
        "ema200": ema200.values,
        "sma20": sma20.values,
        "sma50": sma50.values,
        "atr14": atr14.values,
        "atr_pct": atr_pct.values,
        "atr_pct_rank": vr_arr,
        "rsi14": rsi14.values,
        "rsi_bull_div": rsi_bull_div,
        "rsi_bear_div": rsi_bear_div,
        "macd": macd.values,
        "macd_signal": macd_signal.values,
        "macd_hist": macd_hist.values,
        "macd_hist_accel": macd_hist_accel.values,
        "bb_mid": bb_mid.values,
        "bb_upper": bb_upper.values,
        "bb_lower": bb_lower.values,
        "bb_width": bb_width.values,
        "bb_width_pct_rank": bb_width_pct_rank.values,
        "kc_upper": kc_upper.values,
        "kc_lower": kc_lower.values,
        "squeeze_on": squeeze_on.values.astype(bool),
        "squeeze_release": squeeze_release.values.astype(bool),
        "zscore20": zscore20.values,
        "donch_high10": donch_high10.values,
        "donch_low10": donch_low10.values,
        "donch_high20": donch_high20.values,
        "donch_low20": donch_low20.values,
        "donch_high55": donch_high55.values,
        "donch_low55": donch_low55.values,
        "adx14": adx_arr,
        "plus_di": plus_di.fillna(0.0).values,
        "minus_di": minus_di.fillna(0.0).values,
        "stoch_rsi_k": stoch_rsi_k.values,
        "stoch_rsi_d": stoch_rsi_d.values,
        "supertrend_dir": st_dir,
        "supertrend_val": st_val,
        "chand_long": chand_long.values,
        "chand_short": chand_short.values,
        "htf_close": htf_aligned["htf_close"].fillna(c).values,
        "htf_ema50": htf_aligned["htf_ema50"].fillna(ema50).values,
        "htf_ema200": htf_aligned["htf_ema200"].fillna(ema200).values,
        "htf_st_dir": htf_aligned["htf_st_dir"].fillna(1.0).values,
        "vwap": vwap.values,
        "vwap_std": vwap_std.values,
        "vol_z": vz_arr,
        "clv": clv.values,
        "ker14": ker14.values,
        "kalman_val": kalman_val,
        "kalman_vel": kalman_vel,
        "kalman_acc": kalman_acc,
        "ichi_tenkan": tenkan.values,
        "ichi_kijun": kijun.values,
        "ichi_span_a": span_a_causal.values,
        "ichi_span_b": span_b_causal.values,
        "nr7": nr7.values.astype(bool),
        "inside_bar": inside_bar.values.astype(bool),
        "fvg_bull": fvg_bull.values.astype(bool),
        "fvg_bear": fvg_bear.values.astype(bool),
        "sweep_low": sweep_low.values.astype(bool),
        "sweep_high": sweep_high.values.astype(bool),
        "orb_high": orb_high,
        "orb_low": orb_low,
        "orb_active": orb_active,
        "ret_1": ret_1.values,
        "ret_6": ret_6.values,
        "ret_24": ret_24.values,
        "dist_ema50_atr": dist_ema50_atr.values,
        "wick_up_ratio": wick_up_ratio.values,
        "wick_dn_ratio": wick_dn_ratio.values,
        "body_ratio": body_ratio.values,
        "regime": regime,
        "hour_utc": hours,
        "day_of_week": day_of_week,
    }


def build_universe_indicators(aligned_dfs: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute indicators + causal cross-asset BTC leader telemetry for every symbol."""
    ind_map = {sym: compute_symbol_indicators(df) for sym, df in aligned_dfs.items()}
    leader_sym = "BTCUSDT" if "BTCUSDT" in ind_map else list(ind_map.keys())[0]
    btc = ind_map[leader_sym]

    btc_trend = np.where(
        btc["ema50"] > btc["ema200"],
        1.0,
        np.where(btc["ema50"] < btc["ema200"], -1.0, 0.0),
    )
    btc_ret_6 = btc["ret_6"]
    btc_ret_24 = btc["ret_24"]
    btc_vol_rank = btc["atr_pct_rank"]
    btc_close = pd.Series(btc["close"], index=aligned_dfs[leader_sym].index)

    for sym, ind in ind_map.items():
        ind["btc_trend"] = btc_trend.copy()
        ind["btc_ret_6"] = btc_ret_6.copy()
        ind["btc_ret_24"] = btc_ret_24.copy()
        ind["btc_vol_rank"] = btc_vol_rank.copy()
        if sym == leader_sym:
            # Self-ratio z-score vs EMA120 for leader symbol
            cs = pd.Series(ind["close"])
            ema120 = cs.ewm(span=120, adjust=False).mean()
            diff = cs / ema120.replace(0, np.nan) - 1.0
            ind["ratio_z_vs_btc"] = (
                (diff - diff.rolling(120).mean()) / diff.rolling(120).std().replace(0, np.nan)
            ).fillna(0.0).values
        else:
            ratio = pd.Series(ind["close"], index=aligned_dfs[sym].index) / btc_close.replace(0, np.nan)
            ind["ratio_z_vs_btc"] = (
                (ratio - ratio.rolling(120).mean()) / ratio.rolling(120).std().replace(0, np.nan)
            ).fillna(0.0).values

    return ind_map
