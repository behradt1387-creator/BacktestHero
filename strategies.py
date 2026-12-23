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
    base_sl_atr: float = 2.0
    base_tp_rr: float = 2.8

    def generate(self, ind: Dict[str, np.ndarray], symbol: str, warmup: int) -> SignalPack:
        raise NotImplementedError

    def _finalize(self, long_s: np.ndarray, short_s: np.ndarray, warmup: int) -> SignalPack:
        ls = np.nan_to_num(long_s, nan=False).astype(bool)
        ss = np.nan_to_num(short_s, nan=False).astype(bool)
        both = ls & ss
        ls[both] = False
        ss[both] = False
        ls[:warmup] = False
        ss[:warmup] = False
        return SignalPack(ls, ss, self.base_sl_atr, self.base_tp_rr, self.name)


class S01_FundingSqueezeContrarian(StrategyBase):
    """Fade overcrowded funding ONLY when price structure confirms reversal."""
    name = "S01_FundingSqueezeContrarian"
    family = "Fundamental"
    base_sl_atr = 1.9
    base_tp_rr = 3.0

    def generate(self, ind, symbol, warmup):
        lg = (ind["funding_crowded_short"] | (ind["funding_z"] < -1.1)) & (ind["close"] > ind["open"]) & (ind["rsi14"] < 48) & (ind["clv"] > 0.15)
        sh = (ind["funding_crowded_long"] | (ind["funding_z"] > 1.1)) & (ind["close"] < ind["open"]) & (ind["rsi14"] > 52) & (ind["clv"] < -0.15)
        return self._finalize(lg, sh, warmup)


class S02_FearGreedContrarianTrend(StrategyBase):
    """Buy extreme fear reversals with momentum; short extreme greed failures."""
    name = "S02_FearGreedContrarianTrend"
    family = "Fundamental"
    base_sl_atr = 2.1
    base_tp_rr = 3.2

    def generate(self, ind, symbol, warmup):
        lg = ind["fng_extreme_fear"] & _cross_above(ind["close"], ind["ema21"]) & (ind["vol_z"] > 0.2)
        sh = ind["fng_extreme_greed"] & _cross_below(ind["close"], ind["ema21"]) & (ind["vol_z"] > 0.2)
        return self._finalize(lg, sh, warmup)


class S03_BasisDislocationReversion(StrategyBase):
    """Contrarianperp premium/discount extremes vs price rejection."""
    name = "S03_BasisDislocationReversion"
    family = "Fundamental"
    base_sl_atr = 1.8
    base_tp_rr = 2.7

    def generate(self, ind, symbol, warmup):
        lg = ind["basis_cold"] & (ind["close"] > ind["open"]) & (ind["wick_dn_ratio"] > 0.30) & (ind["rsi14"] < 45)
        sh = ind["basis_hot"] & (ind["close"] < ind["open"]) & (ind["wick_up_ratio"] > 0.30) & (ind["rsi14"] > 55)
        return self._finalize(lg, sh, warmup)


class S04_FundamentalBreakout55(StrategyBase):
    """Turtle 55-bar breakout gated by NON-crowded funding + strong volume."""
    name = "S04_FundamentalBreakout55"
    family = "MultiFactor"
    base_sl_atr = 2.2
    base_tp_rr = 3.4

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        lg = (c > ind["donch_high55"]) & (~ind["funding_crowded_long"]) & (ind["vol_z"] > 0.6) & (ind["htf_close"] > ind["htf_ema50"])
        sh = (c < ind["donch_low55"]) & (~ind["funding_crowded_short"]) & (ind["vol_z"] > 0.6) & (ind["htf_close"] < ind["htf_ema50"])
        return self._finalize(lg, sh, warmup)


class S05_SuperTrendFundingFilter(StrategyBase):
    """HTF-aligned SuperTrend flip filtered against crowded leverage."""
    name = "S05_SuperTrendFundingFilter"
    family = "MultiFactor"
    base_sl_atr = 2.1
    base_tp_rr = 3.0

    def generate(self, ind, symbol, warmup):
        st, pst = ind["supertrend_dir"], _shift_float(ind["supertrend_dir"], 1, 0.0)
        lg = (st > 0) & (pst < 0) & (ind["htf_st_dir"] > 0) & (ind["funding_z"] < 1.8) & (ind["adx14"] > 18)
        sh = (st < 0) & (pst > 0) & (ind["htf_st_dir"] < 0) & (ind["funding_z"] > -1.8) & (ind["adx14"] > 18)
        return self._finalize(lg, sh, warmup)


class S06_ChandelierConfluence(StrategyBase):
    """Upgraded Chandelier breakout + KER efficiency + anti-overheated funding."""
    name = "S06_ChandelierConfluence"
    family = "MultiFactor"
    base_sl_atr = 2.2
    base_tp_rr = 3.2

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        lg = _cross_above(c, ind["chand_short"]) & (ind["ker14"] > 0.30) & (ind["ema50"] > ind["ema200"]) & (~ind["funding_crowded_long"])
        sh = _cross_below(c, ind["chand_long"]) & (ind["ker14"] > 0.30) & (ind["ema50"] < ind["ema200"]) & (~ind["funding_crowded_short"])
        return self._finalize(lg, sh, warmup)


class S07_VolatilitySqueezeExplosion(StrategyBase):
    """Bollinger/Keltner squeeze firing into high volume breakout (best historical regime)."""
    name = "S07_VolatilitySqueezeExplosion"
    family = "Volatility"
    base_sl_atr = 2.0
    base_tp_rr = 3.3

    def generate(self, ind, symbol, warmup):
        lg = ind["squeeze_release"] & (ind["macd_hist"] > 0) & (ind["vol_z"] > 0.7) & (ind["close"] > ind["ema50"]) & (~ind["funding_crowded_long"])
        sh = ind["squeeze_release"] & (ind["macd_hist"] < 0) & (ind["vol_z"] > 0.7) & (ind["close"] < ind["ema50"]) & (~ind["funding_crowded_short"])
        return self._finalize(lg, sh, warmup)


class S08_WeeklyVWAPExtremeFade(StrategyBase):
    """Upgraded S07 (highest PF=0.98 in v1!) with contrarian funding/basis edge."""
    name = "S08_WeeklyVWAPExtremeFade"
    family = "MeanReversion"
    base_sl_atr = 1.8
    base_tp_rr = 2.4

    def generate(self, ind, symbol, warmup):
        c, pc = ind["close"], _shift_float(ind["close"])
        lo_b = ind["vwap"] - 2.0 * ind["vwap_std"]
        hi_b = ind["vwap"] + 2.0 * ind["vwap_std"]
        valid = ind["vwap_std"] > 0
        lg = valid & (pc < lo_b) & (c > lo_b) & (ind["clv"] > 0.25) & (ind["funding_z"] < 0.8)
        sh = valid & (pc > hi_b) & (c < hi_b) & (ind["clv"] < -0.25) & (ind["funding_z"] > -0.8)
        return self._finalize(lg, sh, warmup)


class S09_LiquiditySweepPlusFunding(StrategyBase):
    """Stop-hunt sweep of 20-bar extremes reinforced by trapped retail funding."""
    name = "S09_LiquiditySweepPlusFunding"
    family = "Structure"
    base_sl_atr = 1.6
    base_tp_rr = 2.9

    def generate(self, ind, symbol, warmup):
        lg = ind["sweep_low"] & (ind["wick_dn_ratio"] > 0.38) & (ind["vol_z"] > 0.3) & (ind["funding_z"] < 0.6)
        sh = ind["sweep_high"] & (ind["wick_up_ratio"] > 0.38) & (ind["vol_z"] > 0.3) & (ind["funding_z"] > -0.6)
        return self._finalize(lg, sh, warmup)


class S10_NewsOrShockBreakout(StrategyBase):
    """Follows real news shocks from news_sentiment.csv, or volume-ATR shock proxy if CSV absent."""
    name = "S10_NewsOrShockBreakout"
    family = "EventNews"
    base_sl_atr = 2.0
    base_tp_rr = 3.0

    def generate(self, ind, symbol, warmup):
        proxy_bull = (ind["vol_z"] > 2.2) & (ind["ret_1"] > ind["atr_pct"] * 1.4) & (ind["clv"] > 0.50)
        proxy_bear = (ind["vol_z"] > 2.2) & (ind["ret_1"] < -ind["atr_pct"] * 1.4) & (ind["clv"] < -0.50)
        lg = (ind["news_bull_shock"] & (ind["close"] > ind["open"])) | (proxy_bull & (~ind["funding_crowded_long"]))
        sh = (ind["news_bear_shock"] & (ind["close"] < ind["open"])) | (proxy_bear & (~ind["funding_crowded_short"]))
        return self._finalize(lg, sh, warmup)


class S11_ContrarianExhaustionFade(StrategyBase):
    """Fades extreme overextension vs EMA50 when volume climaxes & funding agrees."""
    name = "S11_ContrarianExhaustionFade"
    family = "Contrarian"
    base_sl_atr = 1.7
    base_tp_rr = 2.5

    def generate(self, ind, symbol, warmup):
        lg = (ind["dist_ema50_atr"] < -2.6) & (ind["vol_z"] > 1.2) & (ind["wick_dn_ratio"] > 0.35) & (ind["rsi14"] < 34) & (ind["funding_z"] < 0.2)
        sh = (ind["dist_ema50_atr"] > 2.6) & (ind["vol_z"] > 1.2) & (ind["wick_up_ratio"] > 0.35) & (ind["rsi14"] > 66) & (ind["funding_z"] > -0.2)
        return self._finalize(lg, sh, warmup)


class S12_BTCLedAltRotation(StrategyBase):
    """Trades BTC momentum lead & ETH/SOL catch-up filtered by BTC funding."""
    name = "S12_BTCLedAltRotation"
    family = "CrossAsset"
    base_sl_atr = 2.0
    base_tp_rr = 2.8

    def generate(self, ind, symbol, warmup):
        if symbol == "BTCUSDT":
            lg = (ind["ret_6"] > 0.03) & (ind["vol_z"] > 0.8) & (ind["ema21"] > ind["ema50"]) & (~ind["funding_crowded_long"])
            sh = (ind["ret_6"] < -0.03) & (ind["vol_z"] > 0.8) & (ind["ema21"] < ind["ema50"]) & (~ind["funding_crowded_short"])
        else:
            lg = (ind["btc_ret_6"] > 0.025) & (ind["ret_6"] < ind["btc_ret_6"] * 0.7) & (ind["close"] > ind["ema21"]) & (ind["btc_funding_z"] < 1.5)
            sh = (ind["btc_ret_6"] < -0.025) & (ind["ret_6"] > ind["btc_ret_6"] * 0.7) & (ind["close"] < ind["ema21"]) & (ind["btc_funding_z"] > -1.5)
        return self._finalize(lg, sh, warmup)


class S13_KalmanHTFRegime(StrategyBase):
    """Kalman trend velocity cross aligned to HTF EMA50 & non-extreme Fear/Greed."""
    name = "S13_KalmanHTFRegime"
    family = "Quant"
    base_sl_atr = 2.0
    base_tp_rr = 3.0

    def generate(self, ind, symbol, warmup):
        kv, pkv = ind["kalman_vel"], _shift_float(ind["kalman_vel"], 1, 0.0)
        lg = (kv > 0.0006) & (pkv <= 0.0006) & (ind["kalman_acc"] > 0) & (ind["htf_close"] > ind["htf_ema50"]) & (ind["fng_val"] < 78)
        sh = (kv < -0.0006) & (pkv >= -0.0006) & (ind["kalman_acc"] < 0) & (ind["htf_close"] < ind["htf_ema50"]) & (ind["fng_val"] > 22)
        return self._finalize(lg, sh, warmup)


class S14_PairsRatioReversion(StrategyBase):
    """Mean reversion on ALT/BTC ratio z-score paired with RSI & funding alignment."""
    name = "S14_PairsRatioReversion"
    family = "CrossAsset"
    base_sl_atr = 1.9
    base_tp_rr = 2.5

    def generate(self, ind, symbol, warmup):
        rz, prz = ind["ratio_z_vs_btc"], _shift_float(ind["ratio_z_vs_btc"], 1, 0.0)
        lg = (prz < -2.1) & (rz > prz) & (ind["rsi14"] < 42) & (ind["funding_z"] < 0.8)
        sh = (prz > 2.1) & (rz < prz) & (ind["rsi14"] > 58) & (ind["funding_z"] > -0.8)
        return self._finalize(lg, sh, warmup)


class S15_FVGInstitutionalImpulse(StrategyBase):
    """Fair Value Gap impulse backed by volume spike & HTF trend."""
    name = "S15_FVGInstitutionalImpulse"
    family = "Structure"
    base_sl_atr = 1.9
    base_tp_rr = 2.8

    def generate(self, ind, symbol, warmup):
        lg = ind["fvg_bull"] & (ind["vol_z"] > 0.6) & (ind["body_ratio"] > 0.52) & (ind["htf_st_dir"] > 0) & (~ind["funding_crowded_long"])
        sh = ind["fvg_bear"] & (ind["vol_z"] > 0.6) & (ind["body_ratio"] > 0.52) & (ind["htf_st_dir"] < 0) & (~ind["funding_crowded_short"])
        return self._finalize(lg, sh, warmup)


class S16_CompositeScoreTrend(StrategyBase):
    """Weighted multi-factor score combining Trend + HTF + Funding + Basis + FNG + Volume."""
    name = "S16_CompositeScoreTrend"
    family = "MultiFactor"
    base_sl_atr = 2.1
    base_tp_rr = 3.1

    def generate(self, ind, symbol, warmup):
        trend = np.where(ind["ema21"] > ind["ema50"], 1.0, -1.0)
        htf = np.where(ind["htf_st_dir"] > 0, 1.0, -1.0)
        vol_ok = np.where(ind["vol_z"] > 0.4, 1.0, 0.0)
        # Contrarian fundamental points
        fund_bull = np.where(ind["funding_z"] < -0.5, 1.0, 0.0) + np.where(ind["fng_val"] < 38, 0.8, 0.0) + np.where(ind["basis_z"] < -0.5, 0.7, 0.0)
        fund_bear = np.where(ind["funding_z"] > 0.5, 1.0, 0.0) + np.where(ind["fng_val"] > 62, 0.8, 0.0) + np.where(ind["basis_z"] > 0.5, 0.7, 0.0)
        bull_score = np.where(trend > 0, 1.2, 0.0) + np.where(htf > 0, 1.2, 0.0) + vol_ok + fund_bull + np.where(ind["news_sent"] > 0.15, 0.8, 0.0)
        bear_score = np.where(trend < 0, 1.2, 0.0) + np.where(htf < 0, 1.2, 0.0) + vol_ok + fund_bear + np.where(ind["news_sent"] < -0.15, 0.8, 0.0)
        pbull = _shift_float(bull_score, 1, 0.0)
        pbear = _shift_float(bear_score, 1, 0.0)
        lg = (bull_score >= 3.8) & (pbull < 3.8) & (ind["rsi14"] > 45) & (ind["rsi14"] < 70)
        sh = (bear_score >= 3.8) & (pbear < 3.8) & (ind["rsi14"] < 55) & (ind["rsi14"] > 30)
        return self._finalize(lg, sh, warmup)


class S17_ShortBiasBreakdown(StrategyBase):
    """Specialized crypto breakdown hunter (capitalizes on sharp downtrend cascades)."""
    name = "S17_ShortBiasBreakdown"
    family = "Asymmetric"
    base_sl_atr = 2.0
    base_tp_rr = 3.2

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        # Long only on strong capitulation reclaim; short on confirmed high-vol breakdowns
        lg = ind["fng_extreme_fear"] & ind["sweep_low"] & (ind["vol_z"] > 0.8) & (ind["funding_z"] < -0.3)
        sh = (c < ind["donch_low20"]) & (ind["ema50"] < ind["ema200"]) & (ind["htf_st_dir"] < 0) & (ind["vol_z"] > 0.5) & (~ind["funding_crowded_short"])
        return self._finalize(lg, sh, warmup)


class S18_IchimokuContrarianCloud(StrategyBase):
    """Causal Ichimoku breakout filtered by non-overcrowded basis & funding."""
    name = "S18_IchimokuContrarianCloud"
    family = "Trend"
    base_sl_atr = 2.1
    base_tp_rr = 3.0

    def generate(self, ind, symbol, warmup):
        c = ind["close"]
        top = np.maximum(ind["ichi_span_a"], ind["ichi_span_b"])
        bot = np.minimum(ind["ichi_span_a"], ind["ichi_span_b"])
        lg = _cross_above(c, top) & (ind["ichi_tenkan"] > ind["ichi_kijun"]) & (ind["basis_z"] < 1.2) & (ind["adx14"] > 18)
        sh = _cross_below(c, bot) & (ind["ichi_tenkan"] < ind["ichi_kijun"]) & (ind["basis_z"] > -1.2) & (ind["adx14"] > 18)
        return self._finalize(lg, sh, warmup)


class S19_VolatilityRegimeSniper(StrategyBase):
    """Trades ONLY inside high-energy BREAKOUT_VOLATILE regime (only positive regime in v1!)."""
    name = "S19_VolatilityRegimeSniper"
    family = "Volatility"
    base_sl_atr = 2.1
    base_tp_rr = 3.4

    def generate(self, ind, symbol, warmup):
        in_brk = ind["regime"] == 4
        lg = in_brk & (ind["close"] > ind["ema21"]) & (ind["clv"] > 0.35) & (ind["ret_1"] > 0) & (~ind["funding_crowded_long"])
        sh = in_brk & (ind["close"] < ind["ema21"]) & (ind["clv"] < -0.35) & (ind["ret_1"] < 0) & (~ind["funding_crowded_short"])
        return self._finalize(lg, sh, warmup)


class S20_MetaFundamentalEnsemble(StrategyBase):
    """Non-recursive causal meta-voter over S01..S19 weighted by lagged 2-week net pseudo-return."""
    name = "S20_MetaFundamentalEnsemble"
    family = "MetaAI"
    base_sl_atr = 2.0
    base_tp_rr = 3.0

    def __init__(self, sub_strategies: List[StrategyBase]):
        self.sub_strategies = list(sub_strategies)

    def generate(self, ind, symbol, warmup):
        n = len(ind["close"])
        ret_1 = ind["ret_1"]
        score_sum = np.zeros(n, dtype=np.float64)
        w_sum = np.zeros(n, dtype=np.float64)
        win = 100

        for strat in self.sub_strategies:
            if strat is self or isinstance(strat, S20_MetaFundamentalEnsemble):
                continue
            sp = strat.generate(ind, symbol, warmup)
            sig = np.where(sp.long_sig, 1.0, np.where(sp.short_sig, -1.0, 0.0))
            sl1 = _shift_float(sig, 1, 0.0)
            sl2 = _shift_float(sig, 2, 0.0)
            bar_pnl = sl1 * ret_1 - np.where(sl1 != sl2, 0.0014, 0.0)
            cs = np.cumsum(bar_pnl)
            rr = np.zeros(n, dtype=np.float64)
            if n > win:
                rr[win:] = cs[win:] - cs[:-win]
            w = np.clip(rr * 22.0 + 0.5, 0.1, 2.5)
            score_sum += sig * w
            w_sum += np.abs(w)

        vote = score_sum / np.maximum(w_sum, 1e-8)
        lg = (vote > 0.15) & (~ind["funding_crowded_long"]) & (~ind["news_bear_shock"])
        sh = (vote < -0.15) & (~ind["funding_crowded_short"]) & (~ind["news_bull_shock"])
        return self._finalize(lg, sh, warmup)


def build_all_strategies() -> List[StrategyBase]:
    base = [
        S01_FundingSqueezeContrarian(),
        S02_FearGreedContrarianTrend(),
        S03_BasisDislocationReversion(),
        S04_FundamentalBreakout55(),
        S05_SuperTrendFundingFilter(),
        S06_ChandelierConfluence(),
        S07_VolatilitySqueezeExplosion(),
        S08_WeeklyVWAPExtremeFade(),
        S09_LiquiditySweepPlusFunding(),
        S10_NewsOrShockBreakout(),
        S11_ContrarianExhaustionFade(),
        S12_BTCLedAltRotation(),
        S13_KalmanHTFRegime(),
        S14_PairsRatioReversion(),
        S15_FVGInstitutionalImpulse(),
        S16_CompositeScoreTrend(),
        S17_ShortBiasBreakdown(),
        S18_IchimokuContrarianCloud(),
        S19_VolatilityRegimeSniper(),
    ]
    base.append(S20_MetaFundamentalEnsemble(list(base)))
    return base
