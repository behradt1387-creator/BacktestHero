from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ai_core import (
    AdaptiveStrategyBrain,
    OptionalLLMAdvisor,
    TradeEpisode,
    extract_context_features,
)
from config import BotConfig
from indicators import build_universe_indicators
from strategies import StrategyBase


@dataclass
class OpenPosition:
    trade_id: int
    symbol: str
    side: int
    entry_idx: int
    entry_time: str
    entry_price: float
    sl_price: float
    tp_price: float
    init_sl_dist: float
    qty: float
    notional: float
    margin: float
    risk_dollars: float
    entry_fee: float
    liq_price: float
    regime: int
    btc_trend: float
    hour_utc: int
    features: np.ndarray
    entry_reason: str
    funding_paid: float = 0.0
    mae_r: float = 0.0
    mfe_r: float = 0.0
    be_moved: bool = False


@dataclass
class PendingOrder:
    symbol: str
    side: int
    signal_idx: int
    risk_mult: float
    sl_atr_mult: float
    tp_rr: float
    regime: int
    btc_trend: float
    hour_utc: int
    features: np.ndarray
    reason: str


def _calc_metrics(
    trades: List[TradeEpisode],
    monthly_pnl: Dict[str, float],
    initial_capital: float,
    final_equity: float,
    busted: bool,
    daily_equity: List[float],
    target_monthly_profit: float,
) -> Dict[str, Any]:
    n = len(trades)
    wins = [t for t in trades if t.net_pnl >= 0]
    losses = [t for t in trades if t.net_pnl < 0]
    win_rate = (len(wins) / n * 100.0) if n > 0 else 0.0
    avg_win = float(np.mean([t.net_pnl for t in wins])) if wins else 0.0
    avg_loss = abs(float(np.mean([t.net_pnl for t in losses]))) if losses else 0.0
    realized_rr = (avg_win / avg_loss) if avg_loss > 1e-9 else (avg_win if avg_win > 0 else 0.0)
    gross_win = sum(t.net_pnl for t in wins)
    gross_loss = abs(sum(t.net_pnl for t in losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
    expectancy_r = float(np.mean([t.r_multiple for t in trades])) if n > 0 else 0.0

    # Max drawdown on daily equity curve
    eq = np.array(daily_equity, dtype=np.float64) if daily_equity else np.array([initial_capital])
    peak = np.maximum.accumulate(eq)
    dd = np.where(peak > 0, (eq - peak) / peak, 0.0)
    max_dd_pct = abs(float(np.min(dd))) * 100.0

    # Daily Sharpe / Sortino approximation
    if len(eq) > 10:
        rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
        std = float(np.std(rets))
        sharpe = (float(np.mean(rets)) / std * np.sqrt(365.0)) if std > 1e-12 else 0.0
        neg = rets[rets < 0]
        dstd = float(np.std(neg)) if len(neg) > 2 else 0.0
        sortino = (float(np.mean(rets)) / dstd * np.sqrt(365.0)) if dstd > 1e-12 else 0.0
    else:
        sharpe, sortino = 0.0, 0.0

    months = list(monthly_pnl.values())
    n_months = max(len(months), 1)
    avg_monthly_pnl = float(np.mean(months)) if months else 0.0
    best_monthly_pnl = float(np.max(months)) if months else 0.0
    months_over_target = sum(1 for m in months if m >= target_monthly_profit)
    trades_per_month = n / n_months

    # Statistical significance t-stat of R-multiples
    if n >= 5:
        r_arr = np.array([t.r_multiple for t in trades], dtype=np.float64)
        r_std = float(np.std(r_arr, ddof=1))
        t_stat = float(np.mean(r_arr) / (r_std / np.sqrt(n))) if r_std > 1e-9 else 0.0
    else:
        t_stat = 0.0

    total_ret_pct = (final_equity - initial_capital) / initial_capital * 100.0

    return {
        "trades": n,
        "trades_per_month": round(trades_per_month, 1),
        "win_rate_pct": round(win_rate, 2),
        "realized_rr": round(realized_rr, 2),
        "profit_factor": round(min(profit_factor, 99.0), 2),
        "expectancy_r": round(expectancy_r, 3),
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_ret_pct, 1),
        "peak_equity": round(float(np.max(eq)), 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "t_stat": round(t_stat, 2),
        "avg_monthly_pnl": round(avg_monthly_pnl, 2),
        "best_monthly_pnl": round(best_monthly_pnl, 2),
        "months_over_1000": months_over_target,
        "total_months": len(months),
        "busted": busted,
    }


def simulate_strategy(
    strategy: StrategyBase,
    ind_map: Dict[str, Dict[str, np.ndarray]],
    timestamps: pd.DatetimeIndex,
    cfg: BotConfig,
    ai_enabled: bool = True,
    llm_advisor: Optional[OptionalLLMAdvisor] = None,
    capture_bar_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """Strictly zero-lookahead bar-by-bar portfolio backtest across BTC, ETH, SOL."""
    symbols = list(ind_map.keys())
    n_bars = len(timestamps)
    if n_bars <= cfg.warmup_bars + 5:
        raise ValueError("Not enough bars after warmup.")

    # Precompute strictly causal signals per symbol
    signals = {sym: strategy.generate(ind_map[sym], sym, cfg.warmup_bars) for sym in symbols}

    brain = AdaptiveStrategyBrain(
        strategy_name=strategy.name,
        base_risk_pct=cfg.base_risk_pct,
        base_sl_atr=strategy.base_sl_atr,
        base_tp_rr=strategy.base_tp_rr,
        enabled=ai_enabled,
        seed=cfg.random_seed + sum(ord(c) for c in strategy.name),
        llm_advisor=llm_advisor if ai_enabled else None,
    )

    realized_cash = float(cfg.initial_capital)
    open_positions: Dict[str, OpenPosition] = {}
    pending_orders: List[PendingOrder] = []
    closed_trades: List[TradeEpisode] = []
    monthly_pnl: Dict[str, float] = defaultdict(float)
    month_trades_buf: List[TradeEpisode] = []

    busted = False
    bust_date = ""
    bust_bar = -1
    trade_counter = 0

    daily_equity: List[float] = []
    daily_dates: List[str] = []
    bar_snapshot: Optional[Dict[str, Any]] = None

    ts_iso = timestamps.strftime("%Y-%m-%d %H:%M").to_list()
    ts_month = timestamps.strftime("%Y-%m").to_list()
    ts_date = timestamps.strftime("%Y-%m-%d").to_list()
    hours_ref = ind_map[symbols[0]]["hour_utc"]

    prev_month = ts_month[cfg.warmup_bars]

    def _close_position(
        pos: OpenPosition, exit_idx: int, raw_exit_price: float, reason: str, force_equity: Optional[float] = None
    ) -> None:
        nonlocal realized_cash
        # Adverse exit slippage
        slip = cfg.slippage_rate
        exec_exit = raw_exit_price * (1.0 - slip) if pos.side > 0 else raw_exit_price * (1.0 + slip)
        exec_exit = max(exec_exit, 1e-8)

        gross_pnl = pos.side * pos.qty * (exec_exit - pos.entry_price)
        exit_fee = pos.qty * exec_exit * cfg.fee_rate
        if reason == "LIQUIDATION":
            # Isolated margin loss capped at allocated margin
            net_pnl = -pos.margin - pos.funding_paid
            realized_cash -= max(0.0, pos.margin - pos.entry_fee)
        else:
            realized_cash += gross_pnl - exit_fee
            net_pnl = gross_pnl - pos.entry_fee - exit_fee - pos.funding_paid

        if force_equity is not None and realized_cash < 0:
            realized_cash = 0.0

        r_mult = net_pnl / max(pos.risk_dollars, 1e-6)
        month_key = ts_month[exit_idx]
        monthly_pnl[month_key] += net_pnl

        # Estimate equity after close (including any remaining open positions)
        rem_unreal = 0.0
        for osym, opos in open_positions.items():
            if osym != pos.symbol:
                rem_unreal += opos.side * opos.qty * (ind_map[osym]["close"][exit_idx] - opos.entry_price)
        eq_after = realized_cash + rem_unreal

        ep = TradeEpisode(
            trade_id=pos.trade_id,
            symbol=pos.symbol,
            strategy_name=strategy.name,
            side=pos.side,
            entry_idx=pos.entry_idx,
            exit_idx=exit_idx,
            entry_time=pos.entry_time,
            exit_time=ts_iso[exit_idx],
            month=month_key,
            entry_price=pos.entry_price,
            exit_price=exec_exit,
            sl_price=pos.sl_price,
            tp_price=pos.tp_price,
            notional=pos.notional,
            margin=pos.margin,
            risk_dollars=pos.risk_dollars,
            net_pnl=net_pnl,
            fees_paid=pos.entry_fee + exit_fee,
            funding_paid=pos.funding_paid,
            r_multiple=r_mult,
            mae_r=pos.mae_r,
            mfe_r=pos.mfe_r,
            exit_reason=reason,
            regime=pos.regime,
            btc_trend=pos.btc_trend,
            hour_utc=pos.hour_utc,
            features=pos.features,
            entry_reason=pos.entry_reason,
            equity_after=eq_after,
        )
        closed_trades.append(ep)
        month_trades_buf.append(ep)
        brain.on_trade_closed(ep, ind_map[pos.symbol])

    for t in range(cfg.warmup_bars, n_bars):
        # 1. Execute orders generated at CLOSE of bar t-1 using OPEN of bar t (zero lookahead!)
        if pending_orders and not busted:
            for order in pending_orders:
                if order.symbol in open_positions or len(open_positions) >= cfg.max_open_positions:
                    continue
                sym_ind = ind_map[order.symbol]
                raw_open = float(sym_ind["open"][t])
                atr_prev = float(sym_ind["atr14"][t - 1])
                if not np.isfinite(raw_open) or raw_open <= 0 or not np.isfinite(atr_prev) or atr_prev <= 0:
                    continue

                slip = cfg.slippage_rate
                exec_entry = raw_open * (1.0 + slip) if order.side > 0 else raw_open * (1.0 - slip)
                sl_dist = max(atr_prev * order.sl_atr_mult, exec_entry * 0.004)
                tp_dist = sl_dist * order.tp_rr

                sl_price = exec_entry - sl_dist if order.side > 0 else exec_entry + sl_dist
                tp_price = exec_entry + tp_dist if order.side > 0 else exec_entry - tp_dist

                # Mark-to-market equity for sizing
                unreal = sum(
                    p.side * p.qty * (float(ind_map[s]["open"][t]) - p.entry_price)
                    for s, p in open_positions.items()
                )
                mtm = realized_cash + unreal
                used_margin = sum(p.margin for p in open_positions.values())
                free_margin = max(0.0, mtm - used_margin)

                risk_dollars = max(0.0, mtm * brain.params.risk_pct * order.risk_mult)
                eff_loss_frac = (sl_dist / exec_entry) + 2.0 * (cfg.fee_rate + cfg.slippage_rate)
                desired_notional = risk_dollars / max(eff_loss_frac, 1e-6)
                max_notional = free_margin * cfg.max_leverage * 0.90
                notional = min(desired_notional, max_notional)

                if notional < cfg.min_notional:
                    continue

                actual_risk = notional * eff_loss_frac
                qty = notional / exec_entry
                margin = notional / cfg.max_leverage
                entry_fee = notional * cfg.fee_rate
                realized_cash -= entry_fee

                eff_lev = max(1.0, notional / max(margin, 1e-6))
                if order.side > 0:
                    liq_price = exec_entry * max(0.01, 1.0 - (1.0 / eff_lev) + cfg.maintenance_margin_rate)
                else:
                    liq_price = exec_entry * (1.0 + (1.0 / eff_lev) - cfg.maintenance_margin_rate)

                trade_counter += 1
                open_positions[order.symbol] = OpenPosition(
                    trade_id=trade_counter,
                    symbol=order.symbol,
                    side=order.side,
                    entry_idx=t,
                    entry_time=ts_iso[t],
                    entry_price=exec_entry,
                    sl_price=sl_price,
                    tp_price=tp_price,
                    init_sl_dist=sl_dist,
                    qty=qty,
                    notional=notional,
                    margin=margin,
                    risk_dollars=actual_risk,
                    entry_fee=entry_fee,
                    liq_price=liq_price,
                    regime=order.regime,
                    btc_trend=order.btc_trend,
                    hour_utc=order.hour_utc,
                    features=order.features,
                    entry_reason=order.reason,
                )
            pending_orders = []

        # 2. Funding rate drag every 8 hours UTC
        if open_positions and int(hours_ref[t]) % 8 == 0:
            for pos in open_positions.values():
                f_cost = pos.notional * cfg.funding_rate_8h
                realized_cash -= f_cost
                pos.funding_paid += f_cost

        # 3. Manage open positions (conservative worst-case SL/Liquidation before TP!)
        to_close: List[Tuple[str, float, str]] = []
        for sym, pos in open_positions.items():
            si = ind_map[sym]
            bo = float(si["open"][t])
            bh = float(si["high"][t])
            bl = float(si["low"][t])
            bc = float(si["close"][t])
            atr_now = float(si["atr14"][t])

            # Track MAE / MFE in R-units
            if pos.side > 0:
                adv_r = (bl - pos.entry_price) / max(pos.init_sl_dist, 1e-8)
                fav_r = (bh - pos.entry_price) / max(pos.init_sl_dist, 1e-8)
            else:
                adv_r = (pos.entry_price - bh) / max(pos.init_sl_dist, 1e-8)
                fav_r = (pos.entry_price - bl) / max(pos.init_sl_dist, 1e-8)
            pos.mae_r = min(pos.mae_r, adv_r)
            pos.mfe_r = max(pos.mfe_r, fav_r)

            if pos.side > 0:
                if bl <= pos.liq_price:
                    to_close.append((sym, pos.liq_price, "LIQUIDATION"))
                    continue
                if bo <= pos.sl_price:
                    to_close.append((sym, bo, "GAP_SL"))
                    continue
                if bl <= pos.sl_price:
                    to_close.append((sym, pos.sl_price, "SL"))
                    continue
                if bh >= pos.tp_price:
                    to_close.append((sym, pos.tp_price, "TP"))
                    continue
            else:
                if bh >= pos.liq_price:
                    to_close.append((sym, pos.liq_price, "LIQUIDATION"))
                    continue
                if bo >= pos.sl_price:
                    to_close.append((sym, bo, "GAP_SL"))
                    continue
                if bh >= pos.sl_price:
                    to_close.append((sym, pos.sl_price, "SL"))
                    continue
                if bl <= pos.tp_price:
                    to_close.append((sym, pos.tp_price, "TP"))
                    continue

            # AI-tuned Breakeven & Trailing Stop (takes effect starting NEXT bar t+1!)
            if ai_enabled and np.isfinite(atr_now) and atr_now > 0:
                close_r = (
                    (bc - pos.entry_price) / max(pos.init_sl_dist, 1e-8)
                    if pos.side > 0
                    else (pos.entry_price - bc) / max(pos.init_sl_dist, 1e-8)
                )
                if not pos.be_moved and close_r >= brain.params.be_trigger_r:
                    offset = pos.entry_price * (2.0 * cfg.fee_rate + 0.0005)
                    new_sl = pos.entry_price + offset if pos.side > 0 else pos.entry_price - offset
                    if (pos.side > 0 and new_sl > pos.sl_price) or (pos.side < 0 and new_sl < pos.sl_price):
                        pos.sl_price = new_sl
                        pos.be_moved = True
                if close_r >= brain.params.trail_start_r:
                    trail_dist = atr_now * brain.params.trail_atr_mult
                    cand_sl = bc - trail_dist if pos.side > 0 else bc + trail_dist
                    if (pos.side > 0 and cand_sl > pos.sl_price) or (pos.side < 0 and cand_sl < pos.sl_price):
                        pos.sl_price = cand_sl

        for sym, px, rsn in to_close:
            pos = open_positions.pop(sym)
            _close_position(pos, t, px, rsn)

        # 4. Compute mark-to-market equity at bar close & enforce $10 Bust Floor
        unreal = sum(
            p.side * p.qty * (float(ind_map[s]["close"][t]) - p.entry_price)
            for s, p in open_positions.items()
        )
        mtm_equity = realized_cash + unreal

        if mtm_equity <= cfg.bust_threshold:
            for sym in list(open_positions.keys()):
                pos = open_positions.pop(sym)
                _close_position(pos, t, float(ind_map[sym]["close"][t]), "BUST_CLOSE", force_equity=True)
            mtm_equity = max(0.0, realized_cash)
            busted = True
            bust_date = ts_iso[t]
            bust_bar = t
            daily_equity.append(mtm_equity)
            daily_dates.append(ts_date[t])
            break

        # 5. Record daily equity curve snapshot
        if t == cfg.warmup_bars or ts_date[t] != ts_date[t - 1] or t == n_bars - 1:
            daily_equity.append(mtm_equity)
            daily_dates.append(ts_date[t])

        # 6. Monthly AI self-evolution checkpoint
        cur_month = ts_month[t]
        if cur_month != prev_month:
            brain.evolve_checkpoint(prev_month, month_trades_buf, mtm_equity)
            month_trades_buf = []
            prev_month = cur_month

        # 7. Capture causal snapshot for Zero-Lookahead Canary Test
        if capture_bar_idx is not None and t == capture_bar_idx:
            bar_snapshot = {
                "equity": round(mtm_equity, 8),
                "brain_params": brain.snapshot_state(),
                "closed_count": len(closed_trades),
            }

        # 8. Evaluate new signals at CLOSE of bar t (queued for OPEN of bar t+1!)
        if t < n_bars - 1 and len(open_positions) < cfg.max_open_positions:
            for sym in symbols:
                if sym in open_positions:
                    continue
                sp = signals[sym]
                side = 1 if sp.long_sig[t] else (-1 if sp.short_sig[t] else 0)
                if side == 0:
                    continue
                si = ind_map[sym]
                regime = int(si["regime"][t])
                btc_tr = float(si["btc_trend"][t])
                hr = int(si["hour_utc"][t])
                x = extract_context_features(si, t, side)
                allow, r_mult, note = brain.evaluate_entry(
                    si, t, side, regime, btc_tr, hr, mtm_equity, x
                )
                if allow:
                    pending_orders.append(
                        PendingOrder(
                            symbol=sym,
                            side=side,
                            signal_idx=t,
                            risk_mult=r_mult,
                            sl_atr_mult=brain.params.sl_atr_mult,
                            tp_rr=brain.params.tp_rr,
                            regime=regime,
                            btc_trend=btc_tr,
                            hour_utc=hr,
                            features=x,
                            reason=note,
                        )
                    )

    # Close any open trades at end of backtest for clean accounting
    if not busted and open_positions:
        last_t = n_bars - 1
        for sym in list(open_positions.keys()):
            pos = open_positions.pop(sym)
            _close_position(pos, last_t, float(ind_map[sym]["close"][last_t]), "END_OF_DATA")
        mtm_equity = realized_cash
        if daily_equity:
            daily_equity[-1] = mtm_equity
    elif busted:
        mtm_equity = max(0.0, realized_cash)

    # Ensure every month in dataset appears in monthly_pnl dict
    for m_key in sorted(set(ts_month[cfg.warmup_bars :])):
        monthly_pnl.setdefault(m_key, 0.0)

    metrics = _calc_metrics(
        closed_trades,
        dict(sorted(monthly_pnl.items())),
        cfg.initial_capital,
        mtm_equity,
        busted,
        daily_equity,
        cfg.target_monthly_profit,
    )

    return {
        "strategy": strategy.name,
        "family": strategy.family,
        "ai_enabled": ai_enabled,
        "metrics": metrics,
        "trades": closed_trades,
        "monthly_pnl": dict(sorted(monthly_pnl.items())),
        "daily_equity": daily_equity,
        "daily_dates": daily_dates,
        "busted": busted,
        "bust_date": bust_date,
        "bust_bar": bust_bar,
        "evolution_log": brain.evolution_log,
        "final_params": brain.snapshot_state(),
        "cause_counts": dict(brain.cause_counts),
        "veto_count": brain.veto_count,
        "probe_count": brain.probe_count,
        "llm_notes": brain.llm_notes,
        "bar_snapshot": bar_snapshot,
    }


def run_zero_lookahead_canary(
    aligned_dfs: Dict[str, pd.DataFrame],
    timestamps: pd.DatetimeIndex,
    test_strategies: List[StrategyBase],
    cfg: BotConfig,
) -> Dict[str, Any]:
    """Mutate ALL future bars after cutoff T and prove ZERO leakage before T."""
    n = len(timestamps)
    cutoff = int(n * 0.60)
    rng = np.random.default_rng(1337)

    base_ind = build_universe_indicators(aligned_dfs)
    mut_dfs: Dict[str, pd.DataFrame] = {}
    for sym, df in aligned_dfs.items():
        m = df.copy()
        shock = rng.uniform(0.35, 2.8, size=n - (cutoff + 1))
        for col in ["open", "high", "low", "close"]:
            vals = m[col].values.copy()
            vals[cutoff + 1 :] = vals[cutoff + 1 :] * shock
            m[col] = vals
        vvals = m["volume"].values.copy()
        vvals[cutoff + 1 :] = vvals[cutoff + 1 :] * rng.uniform(0.2, 5.0, size=n - (cutoff + 1))
        m["volume"] = vvals
        mut_dfs[sym] = m

    mut_ind = build_universe_indicators(mut_dfs)

    # 1. Check all indicators bit-for-bit identical <= cutoff
    for sym in aligned_dfs.keys():
        for key, arr in base_ind[sym].items():
            a1 = arr[: cutoff + 1]
            a2 = mut_ind[sym][key][: cutoff + 1]
            if a1.dtype == bool:
                if not np.array_equal(a1, a2):
                    raise AssertionError(f"LOOKAHEAD DETECTED in indicator {sym}.{key}!")
            else:
                if not np.allclose(a1, a2, rtol=0.0, atol=1e-10, equal_nan=True):
                    raise AssertionError(f"LOOKAHEAD DETECTED in numeric indicator {sym}.{key}!")

    # 2. Check full AI-enabled simulation produces identical equity, params & trades <= cutoff
    tested_names = []
    for strat in test_strategies:
        r1 = simulate_strategy(strat, base_ind, timestamps, cfg, ai_enabled=True, capture_bar_idx=cutoff)
        r2 = simulate_strategy(strat, mut_ind, timestamps, cfg, ai_enabled=True, capture_bar_idx=cutoff)

        if r1["bar_snapshot"] != r2["bar_snapshot"]:
            raise AssertionError(
                f"LOOKAHEAD DETECTED in strategy {strat.name}: "
                f"{r1['bar_snapshot']} != {r2['bar_snapshot']}"
            )
        t1 = [t for t in r1["trades"] if t.exit_idx <= cutoff]
        t2 = [t for t in r2["trades"] if t.exit_idx <= cutoff]
        if len(t1) != len(t2):
            raise AssertionError(f"LOOKAHEAD trade count mismatch in {strat.name}!")
        for a, b in zip(t1, t2):
            if (a.entry_idx != b.entry_idx) or (a.exit_idx != b.exit_idx) or abs(a.net_pnl - b.net_pnl) > 1e-8:
                raise AssertionError(f"LOOKAHEAD trade mismatch in {strat.name}: {a} vs {b}")
        tested_names.append(strat.name)

    return {
        "passed": True,
        "cutoff_date": timestamps[cutoff].strftime("%Y-%m-%d %H:%M UTC"),
        "tested_strategies": tested_names,
    }


def run_monte_carlo(
    trades: List[TradeEpisode],
    initial_capital: float,
    bust_threshold: float,
    risk_pct: float,
    runs: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap-reshuffle realized R-multiples to estimate true bust risk & equity range."""
    if len(trades) < 10:
        return {
            "runs": 0,
            "bust_prob_pct": 0.0,
            "median_final": initial_capital,
            "p5_final": initial_capital,
            "p95_final": initial_capital,
            "median_max_dd_pct": 0.0,
            "paths_sample": [],
        }
    r_pool = np.array([t.r_multiple for t in trades], dtype=np.float64)
    n_t = len(r_pool)
    rng = np.random.default_rng(seed)

    finals = np.zeros(runs, dtype=np.float64)
    max_dds = np.zeros(runs, dtype=np.float64)
    busts = 0
    sample_paths = []

    for i in range(runs):
        sampled = rng.choice(r_pool, size=n_t, replace=True)
        eq = initial_capital
        peak = eq
        mdd = 0.0
        busted = False
        path = [eq] if i < 60 else None
        for r in sampled:
            eq = max(0.0, eq * (1.0 + risk_pct * r))
            if eq > peak:
                peak = eq
            dd = (peak - eq) / max(peak, 1e-9)
            if dd > mdd:
                mdd = dd
            if eq <= bust_threshold:
                busted = True
                if path is not None:
                    path.append(eq)
                break
            if path is not None:
                path.append(eq)
        if busted:
            busts += 1
        finals[i] = eq
        max_dds[i] = mdd * 100.0
        if path is not None:
            sample_paths.append(path)

    return {
        "runs": runs,
        "bust_prob_pct": round(100.0 * busts / runs, 2),
        "median_final": round(float(np.median(finals)), 2),
        "p5_final": round(float(np.percentile(finals, 5)), 2),
        "p95_final": round(float(np.percentile(finals, 95)), 2),
        "median_max_dd_pct": round(float(np.median(max_dds)), 2),
        "paths_sample": sample_paths,
    }
