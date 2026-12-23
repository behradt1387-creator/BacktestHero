import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import requests

from indicators import REGIME_NAMES

FEATURE_DIM = 10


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
    net_pnl: float
    fees_paid: float
    funding_paid: float
    r_multiple: float
    mae_r: float  # Maximum Adverse Excursion in R (<= 0)
    mfe_r: float  # Maximum Favorable Excursion in R (>= 0)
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
    sl_atr_mult: float = 1.8
    tp_rr: float = 2.2
    risk_pct: float = 0.03
    be_trigger_r: float = 1.35      # Move SL to breakeven after reaching this R
    trail_start_r: float = 2.1      # Start ATR trailing stop after this R
    trail_atr_mult: float = 1.6
    min_adx: float = 0.0            # Learned filter floor
    min_vol_z: float = -3.0         # Learned volume filter floor
    block_counter_btc: bool = False


class OnlineRLSScorer:
    """Strictly causal Recursive Least Squares with exponential forgetting."""

    def __init__(self, dim: int = FEATURE_DIM, lam: float = 0.992, l2_reg: float = 4.0):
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
        # Numerical stability guards
        self.P = 0.5 * (self.P + self.P.T)
        tr = float(np.trace(self.P))
        if tr > 500.0:
            self.P *= 500.0 / tr
        self.w = np.clip(self.w, -2.5, 2.5)
        self.updates += 1


def extract_context_features(ind: Dict[str, np.ndarray], t: int, side: int) -> np.ndarray:
    """Build strictly causal normalized context vector (aligned to trade side)."""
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
    x = np.array(
        [1.0, rsi_norm, adx_norm, atr_rank_norm, vol_z, trend_align, htf_align, btc_align, dist_ema, wick_adv_norm],
        dtype=np.float64,
    )
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -3.0, 3.0)


def diagnose_loss(ep: TradeEpisode, ind: Dict[str, np.ndarray], bar_idx: int) -> str:
    """Root-cause diagnosis of a losing trade using only observed entry/excursion data."""
    if ep.net_pnl >= 0:
        return "WIN"
    if ep.exit_reason == "LIQUIDATION":
        return "EXCESS_LEVERAGE_LIQ"
    if ep.mfe_r >= 1.15:
        return "PROFIT_GIVEBACK_NO_TRAIL"
    if ep.btc_trend != 0 and ep.btc_trend != ep.side:
        return "BTC_LEADER_DIVERGENCE"
    if ep.regime == 0:
        return "LOW_VOL_CHOP_WHIPSAW"
    if ep.regime == 4:
        return "HIGH_VOL_STOP_HUNT"
    if (ep.side > 0 and ind["ema50"][bar_idx] < ind["ema200"][bar_idx]) or (
        ep.side < 0 and ind["ema50"][bar_idx] > ind["ema200"][bar_idx]
    ):
        return "COUNTER_TREND_FIGHT"
    if abs(float(ind["dist_ema50_atr"][bar_idx])) > 2.4:
        return "EXHAUSTION_CHASE_ENTRY"
    return "BAD_TIMING_OR_SL_TIGHT"


class AdaptiveStrategyBrain:
    """Mistake-driven online learning core with memory, bandit scoring & MAE/MFE tuning."""

    def __init__(
        self,
        strategy_name: str,
        base_risk_pct: float,
        base_sl_atr: float,
        base_tp_rr: float,
        enabled: bool = True,
        seed: int = 42,
        llm_advisor: Optional["OptionalLLMAdvisor"] = None,
    ):
        self.strategy_name = strategy_name
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)
        self.llm_advisor = llm_advisor

        self.params = AdaptiveParams(
            sl_atr_mult=base_sl_atr,
            tp_rr=base_tp_rr,
            risk_pct=base_risk_pct,
        )
        self.base_risk_pct = base_risk_pct
        self.scorer = OnlineRLSScorer()
        self.memory: Deque[TradeEpisode] = deque(maxlen=400)

        self.regime_ewma_r: Dict[int, float] = {r: 0.0 for r in range(5)}
        self.regime_counts: Dict[int, int] = {r: 0 for r in range(5)}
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

    def snapshot_state(self) -> Dict[str, Any]:
        return {
            "sl_atr_mult": round(self.params.sl_atr_mult, 6),
            "tp_rr": round(self.params.tp_rr, 6),
            "risk_pct": round(self.params.risk_pct, 6),
            "be_trigger_r": round(self.params.be_trigger_r, 6),
            "trail_start_r": round(self.params.trail_start_r, 6),
            "min_adx": round(self.params.min_adx, 6),
            "min_vol_z": round(self.params.min_vol_z, 6),
            "block_counter_btc": self.params.block_counter_btc,
            "rls_updates": self.scorer.updates,
            "veto_count": self.veto_count,
        }

    def _knn_similarity_check(self, x: np.ndarray, side: int, regime: int) -> Tuple[bool, float]:
        """Check cosine similarity against recent SAME-SIDE closed trades."""
        if len(self.memory) < 18:
            return False, 0.0
        x_norm = float(np.linalg.norm(x))
        if x_norm < 1e-8:
            return False, 0.0

        sims = []
        for ep in self.memory:
            if ep.side != side:
                continue
            fn = float(np.linalg.norm(ep.features))
            if fn < 1e-8:
                continue
            sim = float(np.dot(x, ep.features) / (x_norm * fn))
            if sim >= 0.72:
                weight = sim * (1.25 if ep.regime == regime else 0.85)
                sims.append((weight, ep.r_multiple))

        if len(sims) < 4:
            return False, 0.0
        sims.sort(key=lambda t: t[0], reverse=True)
        top = sims[:7]
        w_sum = sum(t[0] for t in top)
        mean_r = sum(t[0] * t[1] for t in top) / max(w_sum, 1e-8)
        return mean_r < -0.32, mean_r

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
    ) -> Tuple[bool, float, str]:
        """Return (allow_entry, risk_multiplier, decision_note)."""
        if not self.enabled:
            return True, 1.0, "BASELINE"

        if bar_idx < self.cooldown_until_bar:
            self.veto_count += 1
            return False, 0.0, "COOLDOWN_AFTER_STREAK"

        # Dynamic structural filters evolved from failures
        if float(ind["adx14"][bar_idx]) < self.params.min_adx:
            self.veto_count += 1
            return False, 0.0, "ADX_FLOOR_VETO"
        if float(ind["vol_z"][bar_idx]) < self.params.min_vol_z:
            self.veto_count += 1
            return False, 0.0, "VOL_FLOOR_VETO"
        if self.params.block_counter_btc and btc_trend != 0 and btc_trend != side:
            # Small probe so AI can detect if decoupling happens later
            if self.rng.random() < 0.08:
                self.probe_count += 1
                return True, 0.35, "PROBE_COUNTER_BTC"
            self.veto_count += 1
            return False, 0.0, "BTC_DIVERGENCE_VETO"

        # Regime gate: pause regimes with proven negative rolling expectancy
        if self.regime_counts[regime] >= 12 and self.regime_ewma_r[regime] < -0.25:
            if self.rng.random() < 0.10:
                self.probe_count += 1
                return True, 0.35, f"PROBE_{REGIME_NAMES[regime]}"
            self.veto_count += 1
            return False, 0.0, f"REGIME_GATE_{REGIME_NAMES[regime]}"

        # Worst UTC hour soft penalty if strongly losing historically
        hr_n = self.hour_trades[hour_utc]
        hr_mult = 1.0
        if hr_n >= 10:
            hr_loss_rate = self.hour_losses[hour_utc] / hr_n
            if hr_loss_rate > 0.78:
                hr_mult = 0.50

        # Online RLS expected-R prediction
        rls_mult = 1.0
        if self.scorer.updates >= 20:
            pred_r = self.scorer.predict(x)
            if pred_r < -0.35:
                if self.rng.random() < 0.09:
                    self.probe_count += 1
                    return True, 0.35, "PROBE_LOW_RLS"
                self.veto_count += 1
                return False, 0.0, f"RLS_VETO({pred_r:.2f})"
            elif pred_r > 0.45:
                rls_mult = 1.25
            elif pred_r < 0.0:
                rls_mult = 0.72

        # Causal KNN failure-cluster guard
        is_bad_cluster, cluster_r = self._knn_similarity_check(x, side, regime)
        if is_bad_cluster:
            if self.rng.random() < 0.08:
                self.probe_count += 1
                return True, 0.30, f"PROBE_KNN({cluster_r:.2f})"
            self.veto_count += 1
            return False, 0.0, f"KNN_CLUSTER_VETO({cluster_r:.2f})"

        # Equity-curve & anti-tilt risk multiplier
        if self.equity_ema is None:
            self.equity_ema = equity
        tilt_mult = 1.0
        if self.loss_streak >= 2:
            tilt_mult = max(0.35, 0.78 ** (self.loss_streak - 1))
        elif self.win_streak >= 2 and equity > self.equity_ema:
            tilt_mult = min(1.30, 1.0 + 0.08 * min(self.win_streak, 4))

        eq_mult = 1.0
        if equity < self.equity_ema * 0.85:
            eq_mult = 0.65

        final_mult = float(np.clip(hr_mult * rls_mult * tilt_mult * eq_mult, 0.25, 1.35))
        return True, final_mult, "AI_APPROVED"

    def on_trade_closed(self, ep: TradeEpisode, entry_ind: Dict[str, np.ndarray]) -> None:
        ep.diagnosis = diagnose_loss(ep, entry_ind, ep.entry_idx)
        self.memory.append(ep)

        if self.equity_ema is None:
            self.equity_ema = ep.equity_after
        else:
            self.equity_ema = 0.88 * self.equity_ema + 0.12 * ep.equity_after

        if not self.enabled:
            return

        # Update online predictors strictly AFTER trade closes
        self.scorer.update(ep.features, ep.r_multiple)

        rc = self.regime_counts[ep.regime]
        alpha = max(0.12, 1.0 / (rc + 2.0))
        self.regime_ewma_r[ep.regime] = (1.0 - alpha) * self.regime_ewma_r[ep.regime] + alpha * ep.r_multiple
        self.regime_counts[ep.regime] = rc + 1

        self.hour_trades[ep.hour_utc] += 1
        if ep.net_pnl < 0:
            self.hour_losses[ep.hour_utc] += 1
            self.cause_counts[ep.diagnosis] += 1
            self.loss_streak += 1
            self.win_streak = 0
            # Anti-tilt short cooldown after severe loss streak
            if self.loss_streak >= 4:
                self.cooldown_until_bar = max(self.cooldown_until_bar, ep.exit_idx + 12)
        else:
            self.loss_streak = 0
            self.win_streak += 1

    def evolve_checkpoint(
        self, month_label: str, recent_eps: List[TradeEpisode], current_equity: float
    ) -> None:
        """Self-update parameters from past completed month's trades (MAE/MFE + root causes)."""
        if not self.enabled or len(recent_eps) < 6:
            return

        changes = []
        losses = [e for e in recent_eps if e.net_pnl < 0]
        wins = [e for e in recent_eps if e.net_pnl >= 0]
        loss_causes = Counter(e.diagnosis for e in losses)
        win_rate = len(wins) / len(recent_eps)
        avg_r = float(np.mean([e.r_multiple for e in recent_eps]))

        # 1. Profit giveback fix -> tighten breakeven & trailing stop
        if len(losses) >= 3 and loss_causes["PROFIT_GIVEBACK_NO_TRAIL"] / len(losses) >= 0.30:
            old_be = self.params.be_trigger_r
            self.params.be_trigger_r = max(0.8, round(old_be - 0.15, 2))
            self.params.trail_start_r = max(1.25, round(self.params.trail_start_r - 0.2, 2))
            changes.append(f"BE {old_be:.2f}->{self.params.be_trigger_r:.2f}R (giveback)")

        # 2. Tight stop-outs -> nudge SL ATR wider slightly (position sizing shrinks automatically)
        if len(losses) >= 4 and (
            loss_causes["HIGH_VOL_STOP_HUNT"] + loss_causes["BAD_TIMING_OR_SL_TIGHT"]
        ) / len(losses) >= 0.55:
            if win_rate < 0.38:
                old_sl = self.params.sl_atr_mult
                self.params.sl_atr_mult = min(3.4, round(old_sl + 0.15, 2))
                changes.append(f"SL {old_sl:.2f}->{self.params.sl_atr_mult:.2f}xATR (stop-hunt)")

        # 3. TP R:R adaptation from realized winner MFE distribution
        if len(wins) >= 4:
            p75_mfe = float(np.percentile([e.mfe_r for e in wins], 75))
            old_tp = self.params.tp_rr
            if p75_mfe > old_tp + 0.65:
                self.params.tp_rr = min(4.8, round(old_tp + 0.25, 2))
                changes.append(f"TP {old_tp:.2f}->{self.params.tp_rr:.2f}R (let winners run)")
            elif p75_mfe < old_tp - 0.6 and win_rate < 0.42:
                self.params.tp_rr = max(1.4, round(old_tp - 0.20, 2))
                changes.append(f"TP {old_tp:.2f}->{self.params.tp_rr:.2f}R (bank realistic target)")

        # 4. BTC leader divergence protection
        if len(losses) >= 4 and loss_causes["BTC_LEADER_DIVERGENCE"] / len(losses) >= 0.45:
            if not self.params.block_counter_btc:
                self.params.block_counter_btc = True
                changes.append("BTC_FILTER ON (leader divergence)")
        elif self.params.block_counter_btc and win_rate > 0.55 and avg_r > 0.5:
            self.params.block_counter_btc = False
            changes.append("BTC_FILTER RELAXED")

        # 5. Low-vol chop -> nudge ADX floor slightly higher
        if len(losses) >= 4 and loss_causes["LOW_VOL_CHOP_WHIPSAW"] / len(losses) >= 0.35:
            old_adx = self.params.min_adx
            self.params.min_adx = min(26.0, round(old_adx + 3.0, 1))
            changes.append(f"minADX {old_adx:.1f}->{self.params.min_adx:.1f}")
        elif avg_r > 0.4 and self.params.min_adx > 0:
            self.params.min_adx = max(0.0, round(self.params.min_adx - 1.5, 1))

        # 6. Capped Fractional Kelly risk tuning
        if len(recent_eps) >= 10 and len(wins) >= 2 and len(losses) >= 2:
            avg_win_r = float(np.mean([e.r_multiple for e in wins]))
            avg_loss_r = abs(float(np.mean([e.r_multiple for e in losses])))
            if avg_loss_r > 1e-6 and avg_win_r > 0:
                b = avg_win_r / avg_loss_r
                kelly = (win_rate * b - (1.0 - win_rate)) / b
                # Quarter-Kelly capped conservatively for survival from $50
                target_risk = float(np.clip(0.25 * kelly, 0.012, 0.055))
                if kelly <= 0:
                    target_risk = max(0.012, self.params.risk_pct * 0.80)
                old_rk = self.params.risk_pct
                self.params.risk_pct = round(0.65 * old_rk + 0.35 * target_risk, 4)
                if abs(self.params.risk_pct - old_rk) >= 0.004:
                    changes.append(f"Risk {old_rk*100:.2f}%->{self.params.risk_pct*100:.2f}%")

        # Optional LLM reflection nudge (no-op if disabled/missing API key)
        if self.llm_advisor is not None and len(recent_eps) >= 12 and avg_r < 0.05:
            advice = self.llm_advisor.reflect(
                strategy_name=self.strategy_name,
                month_label=month_label,
                win_rate=win_rate,
                avg_r=avg_r,
                loss_causes=dict(loss_causes),
                current_params=self.snapshot_state(),
            )
            if advice:
                changes.extend(self._apply_llm_advice(advice))

        if changes:
            self.evolution_log.append(
                {
                    "month": month_label,
                    "equity": round(current_equity, 2),
                    "trades": len(recent_eps),
                    "win_rate": round(win_rate * 100.0, 1),
                    "avg_r": round(avg_r, 3),
                    "top_mistake": loss_causes.most_common(1)[0][0] if loss_causes else "NONE",
                    "changes": changes,
                }
            )

    def _apply_llm_advice(self, advice: Dict[str, Any]) -> List[str]:
        applied = []
        note = advice.get("note")
        if isinstance(note, str) and note.strip():
            self.llm_notes.append(note.strip()[:240])
        if "sl_atr_delta" in advice:
            d = float(np.clip(float(advice["sl_atr_delta"]), -0.25, 0.25))
            if abs(d) >= 0.05:
                self.params.sl_atr_mult = float(np.clip(self.params.sl_atr_mult + d, 1.0, 3.6))
                applied.append(f"LLM SL {d:+.2f}")
        if "tp_rr_delta" in advice:
            d = float(np.clip(float(advice["tp_rr_delta"]), -0.35, 0.35))
            if abs(d) >= 0.05:
                self.params.tp_rr = float(np.clip(self.params.tp_rr + d, 1.3, 5.0))
                applied.append(f"LLM TP {d:+.2f}")
        return applied


class OptionalLLMAdvisor:
    """Optional plug-in for any OpenAI-compatible reflection endpoint."""

    def __init__(self, enabled: bool, api_key: str, base_url: str, model: str):
        self.active = bool(enabled and api_key)
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.calls = 0

    def reflect(
        self,
        strategy_name: str,
        month_label: str,
        win_rate: float,
        avg_r: float,
        loss_causes: Dict[str, int],
        current_params: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not self.active or self.calls >= 30:
            return None
        self.calls += 1
        prompt = (
            "You are a quantitative risk optimizer. Return ONLY valid JSON with keys "
            "sl_atr_delta (float in [-0.25,0.25]), tp_rr_delta (float in [-0.35,0.35]), "
            "and note (short string). Stats:\n"
            + json.dumps(
                {
                    "strategy": strategy_name,
                    "month": month_label,
                    "win_rate": round(win_rate, 3),
                    "avg_r": round(avg_r, 3),
                    "loss_causes": loss_causes,
                    "params": current_params,
                }
            )
        )
        try:
            r = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 180,
                },
                timeout=15,
            )
            if r.status_code != 200:
                return None
            content = r.json()["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                content = content.strip("`").replace("json", "", 1).strip()
            return json.loads(content)
        except Exception:
            return None


def aggregate_hive_mind(all_ai_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract universal market mistakes & lessons learned across all 20 strategies."""
    cause_totals: Counter = Counter()
    hour_totals: Counter = Counter()
    hour_losses: Counter = Counter()
    regime_r_sum: Dict[int, float] = defaultdict(float)
    regime_n: Dict[int, int] = defaultdict(int)
    symbol_pnl: Dict[str, float] = defaultdict(float)
    symbol_trades: Dict[str, int] = defaultdict(int)
    symbol_wins: Dict[str, int] = defaultdict(int)

    for res in all_ai_results:
        for ep in res["trades"]:
            if ep.net_pnl < 0:
                cause_totals[ep.diagnosis] += 1
                hour_losses[ep.hour_utc] += 1
            hour_totals[ep.hour_utc] += 1
            regime_r_sum[ep.regime] += ep.r_multiple
            regime_n[ep.regime] += 1
            symbol_pnl[ep.symbol] += ep.net_pnl
            symbol_trades[ep.symbol] += 1
            if ep.net_pnl >= 0:
                symbol_wins[ep.symbol] += 1

    worst_hours = []
    for hr in range(24):
        n = hour_totals[hr]
        if n >= 20:
            worst_hours.append((hr, hour_losses[hr] / n, n))
    worst_hours.sort(key=lambda x: x[1], reverse=True)

    regime_summary = []
    for r, n in regime_n.items():
        if n > 0:
            regime_summary.append(
                {
                    "regime": REGIME_NAMES[r],
                    "trades": n,
                    "avg_r": round(regime_r_sum[r] / n, 3),
                }
            )
    regime_summary.sort(key=lambda x: x["avg_r"])

    coin_stats = {}
    for sym, n in symbol_trades.items():
        coin_stats[sym] = {
            "trades": n,
            "win_rate_pct": round(100.0 * symbol_wins[sym] / max(n, 1), 1),
            "total_pnl": round(symbol_pnl[sym], 2),
        }

    return {
        "top_mistake_causes": cause_totals.most_common(8),
        "worst_utc_hours": [
            {"hour_utc": h, "loss_rate_pct": round(lr * 100.0, 1), "trades": n}
            for h, lr, n in worst_hours[:5]
        ],
        "regime_expectancy": regime_summary,
        "coin_breakdown": coin_stats,
    }
