import copy
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import requests

from indicators import REGIME_NAMES

FEATURE_DIM = 14


@dataclass
class TradeEpisode:
    trade_id: int
    symbol: str
    strategy_name: str
    side: int  # +1 long, -1 short
    entry_idx: int
    exit_idx: int
    entry_time: str
    exit_time: str
    month: str
    entry_price: float
    exit_price: float
    sl_price: float
    tp_price: float
    notional: float
    margin: float
    risk_dollars: float
    risk_pct_used: float
    net_pnl: float
    fees_paid: float
    funding_paid: float
    r_multiple: float
    mae_r: float
    mfe_r: float
    exit_reason: str
    regime: int
    btc_trend: float
    hour_utc: int
    features: np.ndarray
    diagnosis: str = "WIN"
    entry_reason: str = ""
    equity_after: float = 0.0


@dataclass
class AdaptiveParams:
    sl_atr_mult: float = 2.0
    tp_rr: float = 2.8
    risk_pct: float = 0.022
    be_trigger_r: float = 1.75      # Raised floor stops choking winners!
    trail_start_r: float = 2.40
    trail_atr_mult: float = 1.85
    min_adx: float = 0.0
    block_counter_btc: bool = False


class OnlineRLSScorer:
    """Strictly causal Recursive Least Squares with conservative L2 & longer regime memory."""

    def __init__(self, dim: int = FEATURE_DIM, lam: float = 0.996, l2_reg: float = 6.0):
        self.dim = dim
        self.lam = lam
        self.w = np.zeros(dim, dtype=np.float64)
        self.P = (1.0 / l2_reg) * np.eye(dim, dtype=np.float64)
        self.updates = 0

    def predict(self, x: np.ndarray) -> float:
        return float(np.dot(self.w, x))

    def update(self, x: np.ndarray, target_r: float) -> None:
        y = float(np.clip(target_r, -2.5, 4.5))
        Px = self.P @ x
        denom = self.lam + float(np.dot(x, Px))
        if denom <= 1e-9:
            return
        k = Px / denom
        err = y - float(np.dot(self.w, x))
        self.w = self.w + k * err
        self.P = (self.P - np.outer(k, Px)) / self.lam
        self.P = 0.5 * (self.P + self.P.T)
        tr = float(np.trace(self.P))
        if tr > 500.0:
            self.P *= 500.0 / tr
        self.w = np.clip(self.w, -2.0, 2.0)
        self.updates += 1


def extract_context_features(ind: Dict[str, np.ndarray], t: int, side: int) -> np.ndarray:
    """14-dim strictly causal context vector: Technicals + Contrarian Fundamentals + News."""
    s = float(side)
    rsi_norm = ((float(ind["rsi14"][t]) - 50.0) / 25.0) * s
    adx_norm = (float(ind["adx14"][t]) - 25.0) / 15.0
    atr_rank_norm = (float(ind["atr_pct_rank"][t]) - 0.5) * 2.0
    vol_z = float(ind["vol_z"][t]) / 2.5
    trend_align = (1.0 if float(ind["ema50"][t]) > float(ind["ema200"][t]) else -1.0) * s
    htf_align = float(ind["htf_st_dir"][t]) * s
    btc_align = float(ind["btc_trend"][t]) * s
    dist_ema = (float(ind["dist_ema50_atr"][t]) / 3.0) * s
    wick_adv = float(ind["wick_up_ratio"][t]) if side > 0 else float(ind["wick_dn_ratio"][t])
    wick_adv_norm = (wick_adv - 0.3) * 2.0

    # Contrarian positioning fundamentals (positive when crowd is crowded AGAINST our side!)
    funding_contrarian = -(float(ind["funding_z"][t]) / 2.5) * s
    basis_contrarian = -(float(ind["basis_z"][t]) / 2.5) * s
    fng_contrarian = -((float(ind["fng_val"][t]) - 50.0) / 25.0) * s
    news_align = float(ind["news_sent"][t]) * s

    x = np.array(
        [
            1.0, rsi_norm, adx_norm, atr_rank_norm, vol_z,
            trend_align, htf_align, btc_align, dist_ema, wick_adv_norm,
            funding_contrarian, basis_contrarian, fng_contrarian, news_align,
        ],
        dtype=np.float64,
    )
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -3.0, 3.0)


def diagnose_loss(ep: TradeEpisode, ind: Dict[str, np.ndarray], bar_idx: int) -> str:
    if ep.net_pnl >= 0:
        return "WIN"
    if ep.exit_reason == "LIQUIDATION":
        return "EXCESS_LEVERAGE_LIQ"
    if ep.mfe_r >= 1.55:
        return "PROFIT_GIVEBACK_NO_TRAIL"
    if (ep.side > 0 and bool(ind["funding_crowded_long"][bar_idx])) or (
        ep.side < 0 and bool(ind["funding_crowded_short"][bar_idx])
    ):
        return "CROWDED_FUNDING_TRAP"
    if (ep.side > 0 and bool(ind["fng_extreme_greed"][bar_idx])) or (
        ep.side < 0 and bool(ind["fng_extreme_fear"][bar_idx])
    ):
        return "CONTRARIAN_FNG_FIGHT"
    if (ep.side > 0 and bool(ind["news_bear_shock"][bar_idx])) or (
        ep.side < 0 and bool(ind["news_bull_shock"][bar_idx])
    ):
        return "ADVERSE_NEWS_SHOCK"
    if ep.btc_trend != 0 and ep.btc_trend != ep.side:
        return "BTC_LEADER_DIVERGENCE"
    if ep.regime == 0:
        return "LOW_VOL_CHOP_WHIPSAW"
    if ep.regime == 4:
        return "HIGH_VOL_STOP_HUNT"
    if abs(float(ind["dist_ema50_atr"][bar_idx])) > 2.4:
        return "EXHAUSTION_CHASE_ENTRY"
    return "BAD_TIMING_OR_SL_TIGHT"


class AdaptiveStrategyBrain:
    """Dual-Side (Separate LONG & SHORT) Mistake-Driven Quant-AI Brain."""

    def __init__(
        self,
        strategy_name: str,
        base_risk_pct: float,
        base_sl_atr: float,
        base_tp_rr: float,
        min_trades_per_evolution: int = 15,
        enabled: bool = True,
        seed: int = 42,
        llm_advisor: Optional["OptionalLLMAdvisor"] = None,
    ):
        self.strategy_name = strategy_name
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)
        self.llm_advisor = llm_advisor
        self.min_trades_evo = min_trades_per_evolution

        self.params_by_side: Dict[int, AdaptiveParams] = {
            1: AdaptiveParams(
                sl_atr_mult=base_sl_atr,
                tp_rr=base_tp_rr,
                risk_pct=base_risk_pct,
                trail_atr_mult=max(1.5, round(0.90 * base_sl_atr, 2)),
            ),
            -1: AdaptiveParams(
                sl_atr_mult=base_sl_atr,
                tp_rr=base_tp_rr,
                risk_pct=base_risk_pct,
                trail_atr_mult=max(1.5, round(0.90 * base_sl_atr, 2)),
            ),
        }
        self.scorers: Dict[int, OnlineRLSScorer] = {
            1: OnlineRLSScorer(dim=FEATURE_DIM),
            -1: OnlineRLSScorer(dim=FEATURE_DIM),
        }
        self.memory: Deque[TradeEpisode] = deque(maxlen=400)
        self.pending_evo_buf: Dict[int, List[TradeEpisode]] = {1: [], -1: []}

        # Separate (side, regime) expectancy trackers!
        self.regime_ewma_r: Dict[Tuple[int, int], float] = {(s, r): 0.0 for s in (1, -1) for r in range(5)}
        self.regime_counts: Dict[Tuple[int, int], int] = {(s, r): 0 for s in (1, -1) for r in range(5)}
        self.hour_losses: Counter = Counter()
        self.hour_trades: Counter = Counter()
        self.cause_counts: Counter = Counter()

        self.equity_ema: Optional[float] = None
        self.loss_streak: int = 0
        self.win_streak: int = 0
        self.veto_count: int = 0
        self.probe_count: int = 0
        self.cooldown_until_bar: int = -1
        self.evolution_log: List[Dict[str, Any]] = []
        self.llm_notes: List[str] = []

    def clone_frozen(self) -> "AdaptiveStrategyBrain":
        cloned = copy.deepcopy(self)
        cloned.veto_count = 0
        cloned.probe_count = 0
        cloned.cooldown_until_bar = -1
        cloned.llm_advisor = None
        return cloned

    def get_params(self, side: int) -> AdaptiveParams:
        return self.params_by_side[1 if side >= 0 else -1]

    def snapshot_state(self) -> Dict[str, Any]:
        lp = self.params_by_side[1]
        sp = self.params_by_side[-1]
        return {
            "long": {
                "sl_atr_mult": round(lp.sl_atr_mult, 4),
                "tp_rr": round(lp.tp_rr, 4),
                "risk_pct": round(lp.risk_pct, 4),
                "be_trigger_r": round(lp.be_trigger_r, 4),
                "trail_start_r": round(lp.trail_start_r, 4),
                "trail_atr_mult": round(lp.trail_atr_mult, 4),
                "min_adx": round(lp.min_adx, 2),
                "block_counter_btc": lp.block_counter_btc,
            },
            "short": {
                "sl_atr_mult": round(sp.sl_atr_mult, 4),
                "tp_rr": round(sp.tp_rr, 4),
                "risk_pct": round(sp.risk_pct, 4),
                "be_trigger_r": round(sp.be_trigger_r, 4),
                "trail_start_r": round(sp.trail_start_r, 4),
                "trail_atr_mult": round(sp.trail_atr_mult, 4),
                "min_adx": round(sp.min_adx, 2),
                "block_counter_btc": sp.block_counter_btc,
            },
            "risk_pct": round(0.5 * (lp.risk_pct + sp.risk_pct), 4),
            "rls_updates_long": self.scorers[1].updates,
            "rls_updates_short": self.scorers[-1].updates,
            "rls_updates": self.scorers[1].updates + self.scorers[-1].updates,
            "veto_count": self.veto_count,
        }

    def _knn_similarity_check(self, x: np.ndarray, side: int, regime: int) -> Tuple[bool, float]:
        if len(self.memory) < 22:
            return False, 0.0
        xn = float(np.linalg.norm(x))
        if xn < 1e-8:
            return False, 0.0
        sims = []
        for ep in self.memory:
            if ep.side != side:
                continue
            fn = float(np.linalg.norm(ep.features))
            if fn < 1e-8:
                continue
            sim = float(np.dot(x, ep.features) / (xn * fn))
            if sim >= 0.75:
                w = sim * (1.25 if ep.regime == regime else 0.85)
                sims.append((w, ep.r_multiple))
        if len(sims) < 5:
            return False, 0.0
        sims.sort(key=lambda t: t[0], reverse=True)
        top = sims[:8]
        mean_r = sum(w * r for w, r in top) / max(sum(w for w, _ in top), 1e-8)
        return mean_r < -0.35, mean_r

    def evaluate_entry(
        self,
        ind: Dict[str, np.ndarray],
        bar_idx: int,
        side: int,
        regime: int,
        btc_trend: float,
        hour_utc: int,
        equity: float,
        x: np.ndarray,
        freeze_learning: bool = False,
    ) -> Tuple[bool, float, str]:
        if not self.enabled:
            return True, 1.0, "BASELINE"

        p = self.get_params(side)
        allow_probe = not freeze_learning

        if bar_idx < self.cooldown_until_bar:
            self.veto_count += 1
            return False, 0.0, "COOLDOWN"

        if float(ind["adx14"][bar_idx]) < p.min_adx:
            self.veto_count += 1
            return False, 0.0, "ADX_FLOOR_VETO"

        if p.block_counter_btc and btc_trend != 0 and btc_trend != side:
            if allow_probe and self.rng.random() < 0.08:
                self.probe_count += 1
                return True, 0.45, "PROBE_COUNTER_BTC"
            self.veto_count += 1
            return False, 0.0, "BTC_DIVERGENCE_VETO"

        # Side-specific Regime Gate
        key = (side, regime)
        if self.regime_counts[key] >= 14 and self.regime_ewma_r[key] < -0.22:
            if allow_probe and self.rng.random() < 0.08:
                self.probe_count += 1
                return True, 0.45, f"PROBE_{'L' if side > 0 else 'S'}_{REGIME_NAMES[regime]}"
            self.veto_count += 1
            return False, 0.0, f"REGIME_GATE_{REGIME_NAMES[regime]}"

        # Hard news shock veto (if live/historical news archive has adverse shock)
        if (side > 0 and bool(ind["news_bear_shock"][bar_idx])) or (side < 0 and bool(ind["news_bull_shock"][bar_idx])):
            self.veto_count += 1
            return False, 0.0, "ADVERSE_NEWS_VETO"

        # Separate Long / Short RLS expected-R score
        scorer = self.scorers[side]
        rls_mult = 1.0
        if scorer.updates >= 18:
            pred_r = scorer.predict(x)
            if pred_r < -0.30:
                if allow_probe and self.rng.random() < 0.08:
                    self.probe_count += 1
                    return True, 0.45, "PROBE_LOW_RLS"
                self.veto_count += 1
                return False, 0.0, f"RLS_VETO({pred_r:.2f})"
            elif pred_r > 0.40:
                rls_mult = 1.15
            elif pred_r < 0.0:
                rls_mult = 0.80

        # KNN failure-cluster guard
        bad_cluster, cluster_r = self._knn_similarity_check(x, side, regime)
        if bad_cluster:
            if allow_probe and self.rng.random() < 0.06:
                self.probe_count += 1
                return True, 0.40, f"PROBE_KNN({cluster_r:.2f})"
            self.veto_count += 1
            return False, 0.0, f"KNN_CLUSTER_VETO({cluster_r:.2f})"

        # Soft UTC hour penalty
        hr_mult = 1.0
        if self.hour_trades[hour_utc] >= 12 and (self.hour_losses[hour_utc] / self.hour_trades[hour_utc]) > 0.78:
            hr_mult = 0.65

        # Gentle anti-tilt multiplier (keeps R-expectancy & dollar PnL tightly aligned!)
        tilt_mult = 0.82 if self.loss_streak >= 3 else (1.08 if self.win_streak >= 3 else 1.0)
        final_mult = float(np.clip(hr_mult * rls_mult * tilt_mult, 0.55, 1.20))
        return True, final_mult, "AI_APPROVED"

    def on_trade_closed(self, ep: TradeEpisode, entry_ind: Dict[str, np.ndarray], freeze_learning: bool = False) -> None:
        ep.diagnosis = diagnose_loss(ep, entry_ind, ep.entry_idx)
        if freeze_learning:
            return
        self.memory.append(ep)
        self.equity_ema = ep.equity_after if self.equity_ema is None else (0.90 * self.equity_ema + 0.10 * ep.equity_after)
        if not self.enabled:
            return

        self.scorers[ep.side].update(ep.features, ep.r_multiple)
        key = (ep.side, ep.regime)
        rc = self.regime_counts[key]
        alpha = max(0.10, 1.0 / (rc + 3.0))
        self.regime_ewma_r[key] = (1.0 - alpha) * self.regime_ewma_r[key] + alpha * ep.r_multiple
        self.regime_counts[key] = rc + 1

        self.hour_trades[ep.hour_utc] += 1
        if ep.net_pnl < 0:
            self.hour_losses[ep.hour_utc] += 1
            self.cause_counts[ep.diagnosis] += 1
            self.loss_streak += 1
            self.win_streak = 0
            if self.loss_streak >= 4:
                self.cooldown_until_bar = max(self.cooldown_until_bar, ep.exit_idx + 6)
        else:
            self.loss_streak = 0
            self.win_streak += 1

        self.pending_evo_buf[ep.side].append(ep)

    def evolve_checkpoint(self, month_label: str, current_equity: float, freeze_learning: bool = False) -> None:
        """Evolve LONG and SHORT parameters separately once >= min_trades_evo accumulated."""
        if not self.enabled or freeze_learning:
            return

        for side in (1, -1):
            buf = self.pending_evo_buf[side]
            if len(buf) < self.min_trades_evo:
                continue

            p = self.params_by_side[side]
            side_lbl = "LONG" if side > 0 else "SHORT"
            losses = [e for e in buf if e.net_pnl < 0]
            wins = [e for e in buf if e.net_pnl >= 0]
            causes = Counter(e.diagnosis for e in losses)
            wr = len(wins) / len(buf)
            avg_r = float(np.mean([e.r_multiple for e in buf]))
            changes = []

            # 1. Profit giveback fix with SAFE R:R-preserving floors (BE >= 1.45R, Trail >= 2.10R)
            if len(losses) >= 5 and causes["PROFIT_GIVEBACK_NO_TRAIL"] / len(losses) >= 0.35:
                old_be = p.be_trigger_r
                new_be = max(1.45, round(old_be - 0.15, 2))
                if new_be != old_be:
                    p.be_trigger_r = new_be
                    changes.append(f"BE {old_be:.2f}->{new_be:.2f}R")
                old_tr = p.trail_start_r
                new_tr = max(2.10, round(old_tr - 0.20, 2))
                if new_tr != old_tr:
                    p.trail_start_r = new_tr
                    changes.append(f"Trail {old_tr:.2f}->{new_tr:.2f}R")

            # 2. Stop-hunt widen SL slightly & keep trail proportional
            if len(losses) >= 5 and (causes["HIGH_VOL_STOP_HUNT"] + causes["BAD_TIMING_OR_SL_TIGHT"]) / len(losses) >= 0.55 and wr < 0.38:
                old_sl = p.sl_atr_mult
                new_sl = min(3.4, round(old_sl + 0.15, 2))
                if new_sl != old_sl:
                    p.sl_atr_mult = new_sl
                    p.trail_atr_mult = max(1.5, round(0.90 * new_sl, 2))
                    changes.append(f"SL {old_sl:.2f}->{new_sl:.2f}xATR")

            # 3. TP adaptation from winners' MFE (only widen or trim meaningfully)
            if len(wins) >= 5:
                p75 = float(np.percentile([e.mfe_r for e in wins], 75))
                old_tp = p.tp_rr
                if p75 > old_tp + 0.70:
                    new_tp = min(5.0, round(old_tp + 0.30, 2))
                    if new_tp != old_tp:
                        p.tp_rr = new_tp
                        changes.append(f"TP {old_tp:.2f}->{new_tp:.2f}R")
                elif p75 < old_tp - 0.75 and wr < 0.40:
                    new_tp = max(1.8, round(old_tp - 0.20, 2))
                    if new_tp != old_tp:
                        p.tp_rr = new_tp
                        changes.append(f"TP {old_tp:.2f}->{new_tp:.2f}R")

            # 4. BTC Leader Divergence gate
            if len(losses) >= 5 and causes["BTC_LEADER_DIVERGENCE"] / len(losses) >= 0.45 and not p.block_counter_btc:
                p.block_counter_btc = True
                changes.append("BTC_FILTER ON")
            elif p.block_counter_btc and wr >= 0.52 and avg_r > 0.35:
                p.block_counter_btc = False
                changes.append("BTC_FILTER OFF")

            # 5. Low-vol chop ADX floor
            if len(losses) >= 5 and causes["LOW_VOL_CHOP_WHIPSAW"] / len(losses) >= 0.35:
                old_a = p.min_adx
                new_a = min(24.0, round(old_a + 2.5, 1))
                if new_a != old_a:
                    p.min_adx = new_a
                    changes.append(f"minADX {old_a:.1f}->{new_a:.1f}")
            elif avg_r > 0.35 and p.min_adx > 0:
                old_a = p.min_adx
                new_a = max(0.0, round(old_a - 1.5, 1))
                if new_a != old_a:
                    p.min_adx = new_a
                    changes.append(f"minADX {old_a:.1f}->{new_a:.1f}")

            # 6. Tightly bounded Quarter-Kelly risk (prevents huge sizing mismatch!)
            if len(wins) >= 3 and len(losses) >= 3:
                aw = float(np.mean([e.r_multiple for e in wins]))
                al = abs(float(np.mean([e.r_multiple for e in losses])))
                if al > 1e-6 and aw > 0:
                    b = aw / al
                    kelly = (wr * b - (1.0 - wr)) / b
                    tgt = float(np.clip(0.25 * kelly, 0.010, 0.032)) if kelly > 0 else 0.012
                    old_rk = p.risk_pct
                    new_rk = round(0.70 * old_rk + 0.30 * tgt, 4)
                    if abs(new_rk - old_rk) >= 0.0025:
                        p.risk_pct = new_rk
                        changes.append(f"Risk {old_rk*100:.2f}%->{new_rk*100:.2f}%")

            if changes:
                self.evolution_log.append(
                    {
                        "month": month_label,
                        "side": side_lbl,
                        "equity": round(current_equity, 2),
                        "trades": len(buf),
                        "win_rate": round(wr * 100.0, 1),
                        "avg_r": round(avg_r, 3),
                        "top_mistake": causes.most_common(1)[0][0] if causes else "NONE",
                        "changes": changes,
                    }
                )
            self.pending_evo_buf[side] = []


class OptionalLLMAdvisor:
    def __init__(self, enabled: bool, api_key: str, base_url: str, model: str):
        self.active = bool(enabled and api_key)
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.calls = 0

    def reflect(self, *args, **kwargs) -> Optional[Dict[str, Any]]:
        return None


def aggregate_hive_mind(all_ai_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    cause_totals: Counter = Counter()
    hour_totals: Counter = Counter()
    hour_losses: Counter = Counter()
    regime_r_sum: Dict[str, float] = defaultdict(float)
    regime_n: Dict[str, int] = defaultdict(int)
    symbol_pnl: Dict[str, float] = defaultdict(float)
    symbol_trades: Dict[str, int] = defaultdict(int)
    symbol_wins: Dict[str, int] = defaultdict(int)

    for res in all_ai_results:
        for ep in res["trades"]:
            if ep.net_pnl < 0:
                cause_totals[ep.diagnosis] += 1
                hour_losses[ep.hour_utc] += 1
            hour_totals[ep.hour_utc] += 1
            rkey = f"{'LONG' if ep.side > 0 else 'SHORT'} | {REGIME_NAMES[ep.regime]}"
            regime_r_sum[rkey] += ep.r_multiple
            regime_n[rkey] += 1
            symbol_pnl[ep.symbol] += ep.net_pnl
            symbol_trades[ep.symbol] += 1
            if ep.net_pnl >= 0:
                symbol_wins[ep.symbol] += 1

    worst_hours = sorted(
        [(h, hour_losses[h] / hour_totals[h], hour_totals[h]) for h in range(24) if hour_totals[h] >= 15],
        key=lambda x: x[1],
        reverse=True,
    )
    regime_summary = sorted(
        [{"regime": k, "trades": n, "avg_r": round(regime_r_sum[k] / n, 3)} for k, n in regime_n.items() if n > 0],
        key=lambda x: x["avg_r"],
    )
    coin_stats = {
        sym: {
            "trades": n,
            "win_rate_pct": round(100.0 * symbol_wins[sym] / max(n, 1), 1),
            "total_pnl": round(symbol_pnl[sym], 2),
        }
        for sym, n in symbol_trades.items()
    }
    return {
        "top_mistake_causes": cause_totals.most_common(10),
        "worst_utc_hours": [{"hour_utc": h, "loss_rate_pct": round(lr * 100.0, 1), "trades": n} for h, lr, n in worst_hours[:5]],
        "regime_expectancy": regime_summary,
        "coin_breakdown": coin_stats,
    }
