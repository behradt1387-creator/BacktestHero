from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class SignalPack:
    long_sig: np.ndarray
    short_sig: np.ndarray
    base_sl_atr: float
    base_tp_rr: float
    tag: str


def _shift_bool(arr: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.zeros_like(arr, dtype=bool)
    if k < len(arr):
        out[k:] = arr[:-k]
    return out


def _shift_float(arr: np.ndarray, k: int = 1, fill: float = np.nan) -> np.ndarray:
    out = np.full_like(arr, fill, dtype=np.float64)
    if k < len(arr):
        out[k:] = arr[:-k]
    return out


def _cross_above(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a > b) & (_shift_float(a) <= _shift_float(b))


def _cross_below(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a < b) & (_shift_float(a) >= _shift_float(b))


class StrategyBase:
    name: str = "BASE"
    family: str = "Generic"
    base_sl_atr: float = 1.8
    base_tp_rr: float = 2.2

    def generate(self, ind: Dict[str, np.ndarray], symbol: str, warmup: int) -> SignalPack:
        raise NotImplementedError

    def _finalize(self, long_s: np.ndarray, short_s: np.ndarray, warmup: int) -> SignalPack:
        ls = np.nan_to_num(long_s, nan=False).astype(bool)
        ss = np.nan_to_num(short_s, nan=False).astype(bool)
        # Mutual exclusion safety
        both = ls & ss
        ls[both] = False
        ss[both] = False
        ls[:warmup] = False
        ss[:warmup] = False
        return SignalPack(ls, ss, self.base_sl_atr, self.base_tp_rr, self.name)


class S01_AdaptiveDonchianBreakout(StrategyBase):
    name = "S01_AdaptiveDonchianBreakout"
    family = "Breakout"
    base_sl_atr = 1.8
    base_tp_rr = 2.6

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        lg = (c > ind["donch_high20"]) & (ind["adx14"] > 18) & (ind["ema50"] > ind["ema200"]) & (ind["vol_z"] > 0.2)
        sh = (c < ind["donch_low20"]) & (ind["adx14"] > 18) & (ind["ema50"] < ind["ema200"]) & (ind["vol_z"] > 0.2)
        return self._finalize(lg, sh, warmup)


class S02_ZScoreMeanReversion(StrategyBase):
    name = "S02_ZScoreMeanReversion"
    family = "MeanReversion"
    base_sl_atr = 1.5
    base_tp_rr = 1.9

    def generate(self, ind, symbol, warmup):
        z = ind["zscore20"]
        prev_z = _shift_float(z, 1, 0.0)
        lg = (prev_z < -2.1) & (z > prev_z) & (ind["rsi14"] < 36) & (ind["adx14"] < 32)
        sh = (prev_z > 2.1) & (z < prev_z) & (ind["rsi14"] > 64) & (ind["adx14"] < 32)
        return self._finalize(lg, sh, warmup)


class S03_SuperTrendCascade(StrategyBase):
    name = "S03_SuperTrendCascade"
    family = "Trend"
    base_sl_atr = 2.0
    base_tp_rr = 2.8

    def generate(self, ind, symbol, warmup):
        st = ind["supertrend_dir"]
        prev_st = _shift_float(st, 1, 0.0)
        lg = (st > 0) & (prev_st < 0) & (ind["htf_st_dir"] > 0)
        sh = (st < 0) & (prev_st > 0) & (ind["htf_st_dir"] < 0)
        return self._finalize(lg, sh, warmup)


class S04_RSIDivergenceHunter(StrategyBase):
    name = "S04_RSIDivergenceHunter"
    family = "Divergence"
    base_sl_atr = 1.7
    base_tp_rr = 2.4

    def generate(self, ind, symbol, warmup):
        lg = ind["rsi_bull_div"] & (ind["close"] > ind["open"])
        sh = ind["rsi_bear_div"] & (ind["close"] < ind["open"])
        return self._finalize(lg, sh, warmup)


class S05_OrderBlockFVG(StrategyBase):
    name = "S05_OrderBlockFVG"
    family = "Structure"
    base_sl_atr = 1.6
    base_tp_rr = 2.4

    def generate(self, ind, symbol, warmup):
        lg = ind["fvg_bull"] & (ind["vol_z"] > 0.3) & (ind["close"] > ind["ema50"]) & (ind["body_ratio"] > 0.5)
        sh = ind["fvg_bear"] & (ind["vol_z"] > 0.3) & (ind["close"] < ind["ema50"]) & (ind["body_ratio"] > 0.5)
        return self._finalize(lg, sh, warmup)


class S06_VolatilitySqueezeIgnition(StrategyBase):
    name = "S06_VolatilitySqueezeIgnition"
    family = "Volatility"
    base_sl_atr = 1.8
    base_tp_rr = 2.8

    def generate(self, ind, symbol, warmup):
        lg = ind["squeeze_release"] & (ind["macd_hist"] > 0) & (ind["macd_hist_accel"] > 0) & (ind["close"] > ind["bb_mid"])
        sh = ind["squeeze_release"] & (ind["macd_hist"] < 0) & (ind["macd_hist_accel"] < 0) & (ind["close"] < ind["bb_mid"])
        return self._finalize(lg, sh, warmup)


class S07_VWAPBandReclaim(StrategyBase):
    name = "S07_VWAPBandReclaim"
    family = "MeanReversion"
    base_sl_atr = 1.5
    base_tp_rr = 2.0

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        prev_c = _shift_float(c)
        lo_band = ind["vwap"] - 1.8 * ind["vwap_std"]
        hi_band = ind["vwap"] + 1.8 * ind["vwap_std"]
        valid = ind["vwap_std"] > 0
        lg = valid & (prev_c < lo_band) & (c > lo_band) & (ind["clv"] > 0.2)
        sh = valid & (prev_c > hi_band) & (c < hi_band) & (ind["clv"] < -0.2)
        return self._finalize(lg, sh, warmup)


class S08_EMARibbonPullback(StrategyBase):
    name = "S08_EMARibbonPullback"
    family = "Trend"
    base_sl_atr = 1.6
    base_tp_rr = 2.5

    def generate(self, ind, symbol, warmup):
        c, l, h = ind["close"], ind["low"], ind["high"]
        up_fan = (ind["ema21"] > ind["ema50"]) & (ind["ema50"] > ind["ema200"])
        dn_fan = (ind["ema21"] < ind["ema50"]) & (ind["ema50"] < ind["ema200"])
        lg = up_fan & (l <= ind["ema21"]) & (c > ind["ema21"]) & (ind["rsi14"] > 42) & (ind["rsi14"] < 66)
        sh = dn_fan & (h >= ind["ema21"]) & (c < ind["ema21"]) & (ind["rsi14"] < 58) & (ind["rsi14"] > 34)
        return self._finalize(lg, sh, warmup)


class S09_LiquiditySweepTrap(StrategyBase):
    name = "S09_LiquiditySweepTrap"
    family = "Structure"
    base_sl_atr = 1.4
    base_tp_rr = 2.5

    def generate(self, ind, symbol, warmup):
        lg = ind["sweep_low"] & (ind["wick_dn_ratio"] > 0.42) & (ind["vol_z"] > 0.1)
        sh = ind["sweep_high"] & (ind["wick_up_ratio"] > 0.42) & (ind["vol_z"] > 0.1)
        return self._finalize(lg, sh, warmup)


class S10_BTCLedAltLag(StrategyBase):
    name = "S10_BTCLedAltLag"
    family = "CrossAsset"
    base_sl_atr = 1.8
    base_tp_rr = 2.4

    def generate(self, ind, symbol, warmup):
        if symbol == "BTCUSDT":
            lg = (ind["ret_6"] > 0.022) & (ind["vol_z"] > 0.8) & (ind["ema21"] > ind["ema50"])
            sh = (ind["ret_6"] < -0.022) & (ind["vol_z"] > 0.8) & (ind["ema21"] < ind["ema50"])
        else:
            # BTC moves sharply while ETH/SOL has not fully caught up yet
            lg = (ind["btc_ret_6"] > 0.018) & (ind["ret_6"] < ind["btc_ret_6"] * 0.65) & (ind["close"] > ind["ema21"])
            sh = (ind["btc_ret_6"] < -0.018) & (ind["ret_6"] > ind["btc_ret_6"] * 0.65) & (ind["close"] < ind["ema21"])
        return self._finalize(lg, sh, warmup)


class S11_KalmanTrendSlope(StrategyBase):
    name = "S11_KalmanTrendSlope"
    family = "Quant"
    base_sl_atr = 1.9
    base_tp_rr = 2.6

    def generate(self, ind, symbol, warmup):
        kv = ind["kalman_vel"]
        prev_kv = _shift_float(kv, 1, 0.0)
        lg = (kv > 0.0005) & (prev_kv <= 0.0005) & (ind["kalman_acc"] > 0) & (ind["htf_close"] > ind["htf_ema50"])
        sh = (kv < -0.0005) & (prev_kv >= -0.0005) & (ind["kalman_acc"] < 0) & (ind["htf_close"] < ind["htf_ema50"])
        return self._finalize(lg, sh, warmup)


class S12_IchimokuCloudBreak(StrategyBase):
    name = "S12_IchimokuCloudBreak"
    family = "Trend"
    base_sl_atr = 2.0
    base_tp_rr = 2.7

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        top = np.maximum(ind["ichi_span_a"], ind["ichi_span_b"])
        bot = np.minimum(ind["ichi_span_a"], ind["ichi_span_b"])
        lg = _cross_above(c, top) & (ind["ichi_tenkan"] > ind["ichi_kijun"])
        sh = _cross_below(c, bot) & (ind["ichi_tenkan"] < ind["ichi_kijun"])
        return self._finalize(lg, sh, warmup)


class S13_VolumeProfileSpike(StrategyBase):
    name = "S13_VolumeProfileSpike"
    family = "Volume"
    base_sl_atr = 1.7
    base_tp_rr = 2.3

    def generate(self, ind, symbol, warmup):
        lg = (ind["vol_z"] > 1.7) & (ind["clv"] > 0.55) & (ind["close"] > ind["ema21"]) & (ind["ret_1"] > 0.004)
        sh = (ind["vol_z"] > 1.7) & (ind["clv"] < -0.55) & (ind["close"] < ind["ema21"]) & (ind["ret_1"] < -0.004)
        return self._finalize(lg, sh, warmup)


class S14_SessionMomentumUTC(StrategyBase):
    name = "S14_SessionMomentumUTC"
    family = "Session"
    base_sl_atr = 1.6
    base_tp_rr = 2.2

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        prev_c = _shift_float(c)
        act = ind["orb_active"]
        lg = act & (prev_c <= ind["orb_high"]) & (c > ind["orb_high"]) & (ind["vol_z"] > 0.0)
        sh = act & (prev_c >= ind["orb_low"]) & (c < ind["orb_low"]) & (ind["vol_z"] > 0.0)
        return self._finalize(lg, sh, warmup)


class S15_StochRSICrossover(StrategyBase):
    name = "S15_StochRSICrossover"
    family = "Momentum"
    base_sl_atr = 1.5
    base_tp_rr = 2.1

    def generate(self, ind, symbol, warmup):
        k, d = ind["stoch_rsi_k"], ind["stoch_rsi_d"]
        lg = _cross_above(k, d) & (k < 25) & (ind["htf_close"] > ind["htf_ema200"])
        sh = _cross_below(k, d) & (k > 75) & (ind["htf_close"] < ind["htf_ema200"])
        return self._finalize(lg, sh, warmup)


class S16_MacdHistogramAccel(StrategyBase):
    name = "S16_MacdHistogramAccel"
    family = "Momentum"
    base_sl_atr = 1.7
    base_tp_rr = 2.4

    def generate(self, ind, symbol, warmup):
        mh, acc = ind["macd_hist"], ind["macd_hist_accel"]
        prev_acc = _shift_float(acc, 1, 0.0)
        lg = (mh < 0) & (acc > 0) & (prev_acc <= 0) & (ind["close"] > ind["ema100"])
        sh = (mh > 0) & (acc < 0) & (prev_acc >= 0) & (ind["close"] < ind["ema100"])
        return self._finalize(lg, sh, warmup)


class S17_ChandelierTrendRider(StrategyBase):
    name = "S17_ChandelierTrendRider"
    family = "Trend"
    base_sl_atr = 2.1
    base_tp_rr = 3.0

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        lg = _cross_above(c, ind["chand_short"]) & (ind["ker14"] > 0.32) & (ind["ema50"] > ind["ema200"])
        sh = _cross_below(c, ind["chand_long"]) & (ind["ker14"] > 0.32) & (ind["ema50"] < ind["ema200"])
        return self._finalize(lg, sh, warmup)


class S18_InsideBarNR7Break(StrategyBase):
    name = "S18_InsideBarNR7Break"
    family = "Breakout"
    base_sl_atr = 1.5
    base_tp_rr = 2.5

    def generate(self, ind, symbol, warmup):
        comp = _shift_bool(ind["nr7"] | ind["inside_bar"], 1)
        prev_h = _shift_float(ind["high"], 1)
        prev_l = _shift_float(ind["low"], 1)
        lg = comp & (ind["close"] > prev_h) & (ind["ema21"] > ind["ema50"])
        sh = comp & (ind["close"] < prev_l) & (ind["ema21"] < ind["ema50"])
        return self._finalize(lg, sh, warmup)


class S19_MeanReversionPairs(StrategyBase):
    name = "S19_MeanReversionPairs"
    family = "CrossAsset"
    base_sl_atr = 1.6
    base_tp_rr = 2.1

    def generate(self, ind, symbol, warmup):
        rz = ind["ratio_z_vs_btc"]
        prev_rz = _shift_float(rz, 1, 0.0)
        lg = (prev_rz < -2.0) & (rz > prev_rz) & (ind["rsi14"] < 42)
        sh = (prev_rz > 2.0) & (rz < prev_rz) & (ind["rsi14"] > 58)
        return self._finalize(lg, sh, warmup)


class S20_EnsembleMetaVote(StrategyBase):
    """Causal dynamic meta-voter weighting S01..S19 strictly by lagged pseudo-returns."""
    name = "S20_EnsembleMetaVote"
    family = "MetaAI"
    base_sl_atr = 1.8
    base_tp_rr = 2.6

    def __init__(self, sub_strategies: List[StrategyBase]):
        # Defensive snapshot prevents self-reference if caller mutates list afterwards
        self.sub_strategies = list(sub_strategies)

    def generate(self, ind, symbol, warmup):
        n = len(ind["close"])
        ret_1 = ind["ret_1"]
        score_sum = np.zeros(n, dtype=np.float64)
        w_sum = np.zeros(n, dtype=np.float64)

        for strat in self.sub_strategies:
            if strat is self or isinstance(strat, S20_EnsembleMetaVote):
                continue
            sp = strat.generate(ind, symbol, warmup)
            sig = np.where(sp.long_sig, 1.0, np.where(sp.short_sig, -1.0, 0.0))
            # Strictly causal lagged signal return: signal[t-1] earned ret_1[t]
            sig_lag1 = _shift_float(sig, 1, 0.0)
            sig_lag2 = _shift_float(sig, 2, 0.0)
            churn_cost = np.where(sig_lag1 != sig_lag2, 0.0010, 0.0)
            bar_pnl = sig_lag1 * ret_1 - churn_cost
            # Rolling 168-bar (1-week) causal sum via cumsum difference
            csum = np.cumsum(bar_pnl)
            roll_ret = np.zeros(n, dtype=np.float64)
            win = 168
            if n > win:
                roll_ret[win:] = csum[win:] - csum[:-win]
            w = np.clip(roll_ret * 20.0 + 0.5, 0.1, 2.5)
            score_sum += sig * w
            w_sum += np.abs(w)

        norm_vote = score_sum / np.maximum(w_sum, 1e-8)
        lg = (norm_vote > 0.16) & (ind["vol_z"] > -0.5)
        sh = (norm_vote < -0.16) & (ind["vol_z"] > -0.5)
        return self._finalize(lg, sh, warmup)


def build_all_strategies() -> List[StrategyBase]:
    base = [
        S01_AdaptiveDonchianBreakout(),
        S02_ZScoreMeanReversion(),
        S03_SuperTrendCascade(),
        S04_RSIDivergenceHunter(),
        S05_OrderBlockFVG(),
        S06_VolatilitySqueezeIgnition(),
        S07_VWAPBandReclaim(),
        S08_EMARibbonPullback(),
        S09_LiquiditySweepTrap(),
        S10_BTCLedAltLag(),
        S11_KalmanTrendSlope(),
        S12_IchimokuCloudBreak(),
        S13_VolumeProfileSpike(),
        S14_SessionMomentumUTC(),
        S15_StochRSICrossover(),
        S16_MacdHistogramAccel(),
        S17_ChandelierTrendRider(),
        S18_InsideBarNR7Break(),
        S19_MeanReversionPairs(),
    ]
    base.append(S20_EnsembleMetaVote(list(base)))
    return base
