import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ai_core import (
    SCRATCH_R_BAND,
    AdaptiveStrategyBrain,
    OptionalLLMAdvisor,
    TradeEpisode,
    extract_context_features,
)
from config import BotConfig
from indicators import build_universe_indicators
from strategies import SignalPack, StrategyBase


@dataclass
class OpenPosition:
    trade_id: int
    symbol: str
    side: int  # +1 long, -1 short
    entry_idx: int
    entry_time: str
    entry_price: float
    qty: float
    notional: float
    margin: float
    leverage: float
    sl_price: float
    initial_sl_price: float
    tp_price: float
    sl_dist: float
    risk_dollars: float
    risk_pct_used: float
    entry_fee: float
    funding_paid: float
    liq_price: float
    be_trigger_r: float
    trail_start_r: float
    trail_atr_mult: float
    regime: int
    btc_trend: float
    hour_utc: int
    features: np.ndarray
    entry_reason: str
    be_activated: bool = False
    trail_activated: bool = False
    best_price: float = 0.0
    mfe_r: float = 0.0
    mae_r: float = 0.0


def _compute_liq_price(entry_price: float, side: int, leverage: float, mmr: float) -> float:
    lev = max(1.0, float(leverage))
    if side > 0:
        return max(0.0, entry_price * (1.0 - (1.0 / lev) + mmr))
    return entry_price * (1.0 + (1.0 / lev) - mmr)


def _compute_metrics_slice(
    trades: List[TradeEpisode],
    initial_capital: float,
    eq_slice: np.ndarray,
    months_count: float,
) -> Dict[str, Any]:
    n_tr = len(trades)
    final_eq = float(eq_slice[-1]) if len(eq_slice) > 0 else float(initial_capital)
    if len(eq_slice) > 0:
        peaks = np.maximum.accumulate(np.maximum(eq_slice, 1e-8))
        dds = (peaks - eq_slice) / peaks
        max_dd_pct = float(np.max(dds) * 100.0)
    else:
        max_dd_pct = 0.0

    if n_tr == 0:
        return {
            "trades": 0,
            "trades_per_month": 0.0,
            "final_equity": round(final_eq, 2),
            "return_pct": round((final_eq / max(initial_capital, 1e-8) - 1.0) * 100.0, 2),
            "win_rate_pct": 0.0,
            "non_scratch_wr_pct": 0.0,
            "scratch_trades": 0,
            "realized_rr": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "t_stat": 0.0,
            "max_dd_pct": round(max_dd_pct, 2),
            "total_fees": 0.0,
            "total_funding": 0.0,
            "long_pnl": 0.0,
            "short_pnl": 0.0,
            "long_trades": 0,
            "short_trades": 0,
        }

    pnls = np.array([e.net_pnl for e in trades], dtype=np.float64)
    r_mults = np.array([e.r_multiple for e in trades], dtype=np.float64)

    raw_wins = int(np.sum(pnls >= 0.0))
    ns_wins = [e.r_multiple for e in trades if e.r_multiple > SCRATCH_R_BAND]
    ns_losses = [e.r_multiple for e in trades if e.r_multiple < -SCRATCH_R_BAND]
    scratches = n_tr - len(ns_wins) - len(ns_losses)

    gross_win = float(np.sum(pnls[pnls > 0.0]))
    gross_loss = float(abs(np.sum(pnls[pnls < 0.0])))
    if gross_loss > 1e-9:
        pf = gross_win / gross_loss
    else:
        pf = 99.9 if gross_win > 0 else 0.0

    avg_win_r = float(np.mean(ns_wins)) if ns_wins else 0.0
    avg_loss_r = float(abs(np.mean(ns_losses))) if ns_losses else 0.0
    realized_rr = (avg_win_r / avg_loss_r) if avg_loss_r > 1e-9 else 0.0

    exp_r = float(np.mean(r_mults))
    if n_tr >= 2:
        sd_r = float(np.std(r_mults, ddof=1))
        t_stat = (exp_r / (sd_r / math.sqrt(n_tr))) if sd_r > 1e-9 else 0.0
    else:
        t_stat = 0.0

    ns_tot = len(ns_wins) + len(ns_losses)
    longs = [e for e in trades if e.side > 0]
    shorts = [e for e in trades if e.side < 0]

    return {
        "trades": n_tr,
        "trades_per_month": round(n_tr / max(months_count, 1e-6), 2),
        "final_equity": round(final_eq, 2),
        "return_pct": round((final_eq / max(initial_capital, 1e-8) - 1.0) * 100.0, 2),
        "win_rate_pct": round(100.0 * raw_wins / n_tr, 2),
        "non_scratch_wr_pct": round(100.0 * len(ns_wins) / ns_tot, 2) if ns_tot > 0 else 0.0,
        "scratch_trades": scratches,
        "realized_rr": round(realized_rr, 2),
        "profit_factor": round(min(pf, 99.9), 2),
        "expectancy_r": round(exp_r, 3),
        "t_stat": round(t_stat, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "total_fees": round(float(sum(e.fees_paid for e in trades)), 2),
        "total_funding": round(float(sum(e.funding_paid for e in trades)), 2),
        "long_pnl": round(float(sum(e.net_pnl for e in longs)), 2),
        "short_pnl": round(float(sum(e.net_pnl for e in shorts)), 2),
        "long_trades": len(longs),
        "short_trades": len(shorts),
    }


def _close_position(
    pos: OpenPosition,
    exit_idx: int,
    exit_ts: pd.Timestamp,
    raw_exit_price: float,
    exit_reason: str,
    cfg: BotConfig,
    cash: float,
    ind_sym: Dict[str, np.ndarray],
) -> Tuple[TradeEpisode, float]:
    # Apply adverse slippage on market/stop exits (TP limit fills without adverse slip)
    if exit_reason == "TP":
        fill_price = raw_exit_price
    elif pos.side > 0:
        fill_price = raw_exit_price * (1.0 - cfg.slippage_rate)
    else:
        fill_price = raw_exit_price * (1.0 + cfg.slippage_rate)
    fill_price = max(fill_price, 1e-8)

    gross_pnl = pos.side * pos.qty * (fill_price - pos.entry_price)
    exit_fee = pos.qty * fill_price * cfg.fee_rate
    net_pnl = gross_pnl - pos.entry_fee - exit_fee - pos.funding_paid

    # Realistic isolated-margin liquidation cap (cannot lose more than margin committed)
    cash_delta = gross_pnl - exit_fee
    if exit_reason == "LIQUIDATION" and net_pnl < -pos.margin:
        adj = -pos.margin - net_pnl
        net_pnl = -pos.margin
        cash_delta += adj

    cash += cash_delta
    r_denom = max(pos.qty * pos.sl_dist, 1e-8)
    r_mult = net_pnl / r_denom

    # Record final bar adverse/favorable excursion if not already captured
    hi = float(ind_sym["high"][exit_idx])
    lo = float(ind_sym["low"][exit_idx])
    if pos.side > 0:
        fav = (hi - pos.entry_price) / max(pos.sl_dist, 1e-8)
        adv = (pos.entry_price - lo) / max(pos.sl_dist, 1e-8)
    else:
        fav = (pos.entry_price - lo) / max(pos.sl_dist, 1e-8)
        adv = (hi - pos.entry_price) / max(pos.sl_dist, 1e-8)
    mfe_r = max(pos.mfe_r, max(0.0, fav))
    mae_r = max(pos.mae_r, max(0.0, adv))

    ep = TradeEpisode(
        trade_id=pos.trade_id,
        symbol=pos.symbol,
        strategy_name="",
        side=pos.side,
        entry_idx=pos.entry_idx,
        exit_idx=exit_idx,
        entry_time=pos.entry_time,
        exit_time=exit_ts.strftime("%Y-%m-%d %H:%M"),
        month=exit_ts.strftime("%Y-%m"),
        entry_price=pos.entry_price,
        exit_price=fill_price,
        sl_price=pos.initial_sl_price,
        tp_price=pos.tp_price,
        notional=pos.notional,
        margin=pos.margin,
        risk_dollars=pos.risk_dollars,
        risk_pct_used=pos.risk_pct_used,
        net_pnl=net_pnl,
        fees_paid=pos.entry_fee + exit_fee,
        funding_paid=pos.funding_paid,
        r_multiple=r_mult,
        mae_r=mae_r,
        mfe_r=mfe_r,
        exit_reason=exit_reason,
        regime=pos.regime,
        btc_trend=pos.btc_trend,
        hour_utc=pos.hour_utc,
        features=pos.features,
        entry_reason=pos.entry_reason,
        equity_after=cash,
    )
    return ep, cash


def simulate_strategy(
    strategy: StrategyBase,
    ind_map: Dict[str, Dict[str, np.ndarray]],
    timestamps: pd.DatetimeIndex,
    cfg: BotConfig,
    ai_enabled: bool = True,
    llm_advisor: Optional[OptionalLLMAdvisor] = None,
    precomputed_signals: Optional[Dict[str, SignalPack]] = None,
    freeze_oos: bool = True,
) -> Dict[str, Any]:
    symbols = list(cfg.symbols)
    n = len(timestamps)
    warmup = min(cfg.warmup_bars, max(50, n // 4))
    trade_bars = max(1, n - warmup)
    oos_start_idx = warmup + int(trade_bars * (1.0 - max(0.0, min(0.6, cfg.oos_split_ratio))))

    # Pre-generate signals once per symbol
    signals: Dict[str, SignalPack] = {}
    base_sl_atr = strategy.base_sl_atr
    base_tp_rr = strategy.base_tp_rr
    for sym in symbols:
        if precomputed_signals is not None and sym in precomputed_signals:
            sp = precomputed_signals[sym]
        else:
            sp = strategy.generate(ind_map[sym], sym, warmup)
        signals[sym] = sp
        base_sl_atr = sp.base_sl_atr
        base_tp_rr = sp.base_tp_rr

    brain = AdaptiveStrategyBrain(
        strategy_name=strategy.name,
        base_risk_pct=cfg.base_risk_pct,
        base_sl_atr=base_sl_atr,
        base_tp_rr=base_tp_rr,
        min_trades_per_evolution=cfg.min_trades_per_evolution,
        enabled=ai_enabled,
        seed=cfg.random_seed,
        llm_advisor=llm_advisor,
    )

    cash = float(cfg.initial_capital)
    equity_curve = np.full(n, cash, dtype=np.float64)
    open_positions: Dict[str, OpenPosition] = {}
    trades: List[TradeEpisode] = []
    monthly_pnl: Dict[str, float] = defaultdict(float)

    trade_seq = 0
    busted = False
    bust_date = ""
    cost_veto_count = 0
    min_notional_skips = 0
    daily_halt_skips = 0

    cur_month = ""
    cur_day = -1
    day_start_eq = cash
    prev_mtm_eq = cash
    rt_cost_pct = 2.0 * (cfg.fee_rate + cfg.slippage_rate)

    for t in range(warmup, n):
        ts = timestamps[t]
        month_lbl = ts.strftime("%Y-%m")
        day_val = int(ind_map[symbols[0]]["day_id"][t])
        in_oos = bool(freeze_oos and t >= oos_start_idx)

        # Monthly evolution checkpoint (strictly before processing bar t entries)
        if cur_month != "" and month_lbl != cur_month:
            brain.evolve_checkpoint(cur_month, prev_mtm_eq, freeze_learning=in_oos)
        cur_month = month_lbl

        # Daily circuit breaker reset using strictly prior close equity
        if day_val != cur_day:
            cur_day = day_val
            day_start_eq = prev_mtm_eq

        daily_dd = (prev_mtm_eq - day_start_eq) / max(day_start_eq, 1e-8)
        daily_halted = daily_dd <= -cfg.max_daily_loss_pct

        # 1. Apply 8h real historical funding settlement strictly from previous known rate
        is_funding_bar = (int(ts.minute) == 0) and (int(ts.hour) in (0, 8, 16))
        if is_funding_bar and open_positions:
            for sym, pos in open_positions.items():
                if pos.entry_idx < t:
                    fr = float(ind_map[sym]["funding_rate"][t - 1])
                    if not np.isfinite(fr):
                        fr = cfg.fallback_funding_rate_8h
                    # Positive funding: LONGS pay (+cost), SHORTS receive (-cost)
                    f_cost = pos.side * pos.notional * fr
                    cash -= f_cost
                    pos.funding_paid += f_cost

        # 2. Manage exits conservatively using SL/TP carried into bar t
        closed_syms: List[str] = []
        for sym, pos in open_positions.items():
            ind_s = ind_map[sym]
            hi = float(ind_s["high"][t])
            lo = float(ind_s["low"][t])
            cl = float(ind_s["close"][t])

            if pos.side > 0:
                hit_liq = lo <= pos.liq_price
                hit_sl = lo <= pos.sl_price
                hit_tp = hi >= pos.tp_price
            else:
                hit_liq = hi >= pos.liq_price
                hit_sl = hi >= pos.sl_price
                hit_tp = lo <= pos.tp_price

            exit_reason: Optional[str] = None
            raw_exit = cl
            # Worst-case ordering if multiple barriers touched in same bar
            if hit_liq and (not hit_sl or (pos.side > 0 and pos.liq_price >= pos.sl_price) or (pos.side < 0 and pos.liq_price <= pos.sl_price)):
                exit_reason = "LIQUIDATION"
                raw_exit = pos.liq_price
            elif hit_sl:
                exit_reason = "TRAIL" if pos.trail_activated else ("BE" if pos.be_activated else "SL")
                raw_exit = pos.sl_price
            elif hit_tp:
                exit_reason = "TP"
                raw_exit = pos.tp_price

            if exit_reason is not None:
                ep, cash = _close_position(pos, t, ts, raw_exit, exit_reason, cfg, cash, ind_s)
                ep.strategy_name = strategy.name
                # Recompute equity_after with remaining open positions marked at close
                rem_upnl = sum(
                    p.side * p.qty * (float(ind_map[s]["close"][t]) - p.entry_price)
                    for s, p in open_positions.items()
                    if s != sym
                )
                ep.equity_after = cash + rem_upnl
                trades.append(ep)
                monthly_pnl[ep.month] += ep.net_pnl
                brain.on_trade_closed(ep, ind_s, freeze_learning=in_oos)
                closed_syms.append(sym)
            else:
                # Update excursions & ratchet BE / Trailing Stop for bar t+1 ONLY
                if pos.side > 0:
                    pos.best_price = max(pos.best_price, hi)
                    fav_r = (pos.best_price - pos.entry_price) / max(pos.sl_dist, 1e-8)
                    adv_r = (pos.entry_price - lo) / max(pos.sl_dist, 1e-8)
                else:
                    pos.best_price = min(pos.best_price, lo)
                    fav_r = (pos.entry_price - pos.best_price) / max(pos.sl_dist, 1e-8)
                    adv_r = (hi - pos.entry_price) / max(pos.sl_dist, 1e-8)

                pos.mfe_r = max(pos.mfe_r, max(0.0, fav_r))
                pos.mae_r = max(pos.mae_r, max(0.0, adv_r))

                if not pos.be_activated and pos.mfe_r >= pos.be_trigger_r:
                    fee_buffer = pos.entry_price * (2.0 * cfg.fee_rate + cfg.slippage_rate)
                    new_sl = (pos.entry_price + fee_buffer) if pos.side > 0 else (pos.entry_price - fee_buffer)
                    if (pos.side > 0 and new_sl > pos.sl_price) or (pos.side < 0 and new_sl < pos.sl_price):
                        pos.sl_price = new_sl
                    pos.be_activated = True

                if pos.mfe_r >= pos.trail_start_r:
                    atr_now = float(ind_s["atr14"][t])
                    if np.isfinite(atr_now) and atr_now > 0:
                        cand_sl = (
                            pos.best_price - pos.trail_atr_mult * atr_now
                            if pos.side > 0
                            else pos.best_price + pos.trail_atr_mult * atr_now
                        )
                        if (pos.side > 0 and cand_sl > pos.sl_price) or (pos.side < 0 and cand_sl < pos.sl_price):
                            pos.sl_price = cand_sl
                            pos.trail_activated = True

        for sym in closed_syms:
            del open_positions[sym]

        # 3. Check bust threshold before opening any new positions
        mtm_now = cash + sum(
            p.side * p.qty * (float(ind_map[s]["close"][t]) - p.entry_price)
            for s, p in open_positions.items()
        )
        if mtm_now <= cfg.bust_threshold:
            for sym in list(open_positions.keys()):
                pos = open_positions.pop(sym)
                ep, cash = _close_position(
                    pos, t, ts, float(ind_map[sym]["close"][t]), "BUST", cfg, cash, ind_map[sym]
                )
                ep.strategy_name = strategy.name
                ep.equity_after = cash
                trades.append(ep)
                monthly_pnl[ep.month] += ep.net_pnl
                brain.on_trade_closed(ep, ind_map[sym], freeze_learning=in_oos)
            equity_curve[t:] = max(0.0, cash)
            busted = True
            bust_date = ts.strftime("%Y-%m-%d")
            break

        # 4. Evaluate new entries strictly from bar t-1 close signals, fill at bar t open
        sig_idx = t - 1
        if len(open_positions) < cfg.max_open_positions:
            for sym in symbols:
                if sym in open_positions or len(open_positions) >= cfg.max_open_positions:
                    continue
                sp = signals[sym]
                want_long = bool(sp.long_sig[sig_idx])
                want_short = bool(sp.short_sig[sig_idx])
                if not (want_long or want_short):
                    continue
                side = 1 if want_long else -1

                if daily_halted:
                    daily_halt_skips += 1
                    continue

                ind_s = ind_map[sym]
                atr_sig = float(ind_s["atr14"][sig_idx])
                open_t = float(ind_s["open"][t])
                if not (np.isfinite(atr_sig) and atr_sig > 0 and np.isfinite(open_t) and open_t > 0):
                    continue

                regime = int(ind_s["regime"][sig_idx])
                btc_tr = float(ind_s["btc_trend"][sig_idx])
                hr_utc = int(ind_s["hour_utc"][sig_idx])
                feats = extract_context_features(ind_s, sig_idx, side)

                approved, risk_mult, reason = brain.evaluate_entry(
                    ind_s, sig_idx, side, regime, btc_tr, hr_utc, prev_mtm_eq, feats, freeze_learning=in_oos
                )
                if not approved:
                    continue

                p = brain.get_params(side)
                entry_price = open_t * (1.0 + cfg.slippage_rate) if side > 0 else open_t * (1.0 - cfg.slippage_rate)
                sl_dist = p.sl_atr_mult * atr_sig
                sl_pct = sl_dist / max(entry_price, 1e-8)

                # Precision cost-to-SL ratio guard (reject micro-stops crushed by fees)
                if sl_pct <= 1e-5 or (rt_cost_pct / sl_pct) > cfg.max_cost_to_sl_ratio:
                    cost_veto_count += 1
                    continue

                used_margin = sum(pos.margin for pos in open_positions.values())
                free_margin_eq = max(0.0, prev_mtm_eq - used_margin)
                if free_margin_eq <= 1.0:
                    continue

                # Correlation guard when already holding same direction on another coin
                has_same_dir = any(pos.side == side for pos in open_positions.values())
                corr_mult = cfg.same_dir_risk_mult if has_same_dir else 1.0

                eff_risk_pct = float(np.clip(p.risk_pct * risk_mult * corr_mult, 0.005, 0.045))
                risk_dollars = max(0.0, prev_mtm_eq * eff_risk_pct)
                notional = risk_dollars / sl_pct

                max_pos_notional = free_margin_eq * cfg.max_leverage * 0.92
                notional = min(notional, max_pos_notional)

                min_notional = cfg.get_min_notional(sym)
                if notional < min_notional:
                    # Allow small bump to exchange min_notional ONLY if risk stays tightly bounded
                    bumped_risk = min_notional * sl_pct
                    if (
                        min_notional <= max_pos_notional
                        and bumped_risk <= min(risk_dollars * 1.65, prev_mtm_eq * 0.055)
                    ):
                        notional = min_notional
                        risk_dollars = bumped_risk
                        eff_risk_pct = risk_dollars / max(prev_mtm_eq, 1e-8)
                    else:
                        min_notional_skips += 1
                        continue

                qty = notional / entry_price
                eff_lev = min(cfg.max_leverage, max(1.0, notional / max(free_margin_eq, 1e-8)))
                margin = notional / cfg.max_leverage
                entry_fee = notional * cfg.fee_rate
                cash -= entry_fee

                sl_price = (entry_price - sl_dist) if side > 0 else (entry_price + sl_dist)
                tp_price = (entry_price + p.tp_rr * sl_dist) if side > 0 else (entry_price - p.tp_rr * sl_dist)
                liq_price = _compute_liq_price(entry_price, side, cfg.max_leverage, cfg.maintenance_margin_rate)

                trade_seq += 1
                open_positions[sym] = OpenPosition(
                    trade_id=trade_seq,
                    symbol=sym,
                    side=side,
                    entry_idx=t,
                    entry_time=ts.strftime("%Y-%m-%d %H:%M"),
                    entry_price=entry_price,
                    qty=qty,
                    notional=notional,
                    margin=margin,
                    leverage=eff_lev,
                    sl_price=sl_price,
                    initial_sl_price=sl_price,
                    tp_price=tp_price,
                    sl_dist=sl_dist,
                    risk_dollars=risk_dollars,
                    risk_pct_used=eff_risk_pct,
                    entry_fee=entry_fee,
                    funding_paid=0.0,
                    liq_price=liq_price,
                    be_trigger_r=p.be_trigger_r,
                    trail_start_r=p.trail_start_r,
                    trail_atr_mult=p.trail_atr_mult,
                    regime=regime,
                    btc_trend=btc_tr,
                    hour_utc=hr_utc,
                    features=feats,
                    entry_reason=reason,
                    best_price=entry_price,
                )

        mtm_end = cash + sum(
            p.side * p.qty * (float(ind_map[s]["close"][t]) - p.entry_price)
            for s, p in open_positions.items()
        )
        equity_curve[t] = max(0.0, mtm_end)
        prev_mtm_eq = equity_curve[t]

    # Close remaining positions cleanly at end of simulation
    if not busted and open_positions:
        last_idx = n - 1
        last_ts = timestamps[last_idx]
        for sym in list(open_positions.keys()):
            pos = open_positions.pop(sym)
            ep, cash = _close_position(
                pos, last_idx, last_ts, float(ind_map[sym]["close"][last_idx]), "EOD", cfg, cash, ind_map[sym]
            )
            ep.strategy_name = strategy.name
            ep.equity_after = cash
            trades.append(ep)
            monthly_pnl[ep.month] += ep.net_pnl
            brain.on_trade_closed(ep, ind_map[sym], freeze_learning=bool(freeze_oos and last_idx >= oos_start_idx))
        equity_curve[-1] = max(0.0, cash)

    total_months = max(1.0, (timestamps[-1] - timestamps[warmup]).total_seconds() / (30.44 * 86400.0))
    is_months = max(1.0, (timestamps[oos_start_idx - 1] - timestamps[warmup]).total_seconds() / (30.44 * 86400.0))
    oos_months = max(1.0, (timestamps[-1] - timestamps[oos_start_idx]).total_seconds() / (30.44 * 86400.0))

    full_metrics = _compute_metrics_slice(trades, cfg.initial_capital, equity_curve[warmup:], total_months)
    is_trades = [e for e in trades if e.exit_idx < oos_start_idx]
    oos_trades = [e for e in trades if e.exit_idx >= oos_start_idx]
    is_eq_start = float(equity_curve[warmup])
    oos_eq_start = float(equity_curve[oos_start_idx - 1]) if oos_start_idx > warmup else cfg.initial_capital
    is_metrics = _compute_metrics_slice(is_trades, is_eq_start, equity_curve[warmup:oos_start_idx], is_months)
    oos_metrics = _compute_metrics_slice(oos_trades, max(oos_eq_start, 1e-8), equity_curve[oos_start_idx:], oos_months)

    months_ge_target = int(sum(1 for v in monthly_pnl.values() if v >= cfg.target_monthly_profit))
    avg_monthly_pnl = float(np.mean(list(monthly_pnl.values()))) if monthly_pnl else 0.0
    best_month_pnl = float(max(monthly_pnl.values())) if monthly_pnl else 0.0

    return {
        "strategy_name": strategy.name,
        "family": strategy.family,
        "ai_enabled": ai_enabled,
        "busted": busted,
        "bust_date": bust_date,
        "equity_curve": equity_curve,
        "trades": trades,
        "monthly_pnl": dict(sorted(monthly_pnl.items())),
        "avg_monthly_pnl": round(avg_monthly_pnl, 2),
        "best_month_pnl": round(best_month_pnl, 2),
        "months_ge_target": months_ge_target,
        "oos_start_idx": oos_start_idx,
        "oos_start_date": timestamps[oos_start_idx].strftime("%Y-%m-%d"),
        "cost_veto_count": cost_veto_count,
        "min_notional_skips": min_notional_skips,
        "daily_halt_skips": daily_halt_skips,
        "metrics": full_metrics,
        "is_metrics": is_metrics,
        "oos_metrics": oos_metrics,
        "ai_state": brain.snapshot_state(),
        "evolution_log": list(brain.evolution_log),
        "brain": brain,
    }


def run_canary_test(
    strategies: List[StrategyBase],
    aligned_ohlcv: Dict[str, pd.DataFrame],
    aligned_funds: Dict[str, pd.DataFrame],
    ind_map: Dict[str, Dict[str, np.ndarray]],
    timestamps: pd.DatetimeIndex,
    cfg: BotConfig,
) -> Dict[str, Any]:
    """Mutate ALL OHLCV + Fundamental series after cutoff and prove zero backward leakage."""
    n = len(timestamps)
    cutoff_idx = cfg.warmup_bars + int((n - cfg.warmup_bars) * 0.60)
    cutoff_str = timestamps[cutoff_idx].strftime("%Y-%m-%d %H:%M UTC")

    rng = np.random.default_rng(cfg.random_seed + 999)
    mut_ohlcv: Dict[str, pd.DataFrame] = {}
    mut_funds: Dict[str, pd.DataFrame] = {}
    for sym, df in aligned_ohlcv.items():
        d = df.copy()
        k = n - cutoff_idx
        shock = rng.uniform(0.55, 1.85, size=k)
        for col in ("open", "high", "low", "close"):
            d.iloc[cutoff_idx:, d.columns.get_loc(col)] = d.iloc[cutoff_idx:, d.columns.get_loc(col)].values * shock
        d.iloc[cutoff_idx:, d.columns.get_loc("high")] = np.maximum(
            d.iloc[cutoff_idx:]["high"].values,
            np.maximum(d.iloc[cutoff_idx:]["open"].values, d.iloc[cutoff_idx:]["close"].values),
        )
        d.iloc[cutoff_idx:, d.columns.get_loc("low")] = np.minimum(
            d.iloc[cutoff_idx:]["low"].values,
            np.minimum(d.iloc[cutoff_idx:]["open"].values, d.iloc[cutoff_idx:]["close"].values),
        )
        d.iloc[cutoff_idx:, d.columns.get_loc("volume")] = d.iloc[cutoff_idx:]["volume"].values * rng.uniform(0.1, 5.0, size=k)
        mut_ohlcv[sym] = d

        fd = aligned_funds[sym].copy()
        fd.iloc[cutoff_idx:, fd.columns.get_loc("funding_rate")] = rng.uniform(-0.005, 0.005, size=k)
        fd.iloc[cutoff_idx:, fd.columns.get_loc("basis_pct")] = rng.uniform(-0.02, 0.02, size=k)
        fd.iloc[cutoff_idx:, fd.columns.get_loc("fng_val")] = rng.uniform(1.0, 99.0, size=k)
        fd.iloc[cutoff_idx:, fd.columns.get_loc("news_sent")] = rng.uniform(-1.0, 1.0, size=k)
        mut_funds[sym] = fd

    mut_ind = build_universe_indicators(mut_ohlcv, mut_funds)

    target_names = [
        "S01_FundingSqueezeContrarian",
        "S04_FundamentalBreakout55",
        "S07_VolatilitySqueezeExplosion",
        "S16_CompositeScoreTrend",
        "S20_MetaFundamentalEnsemble",
    ]
    by_name = {s.name: s for s in strategies}
    tested = [by_name[nm] for nm in target_names if nm in by_name]
    if not tested:
        tested = strategies[: min(5, len(strategies))]

    mismatches: List[str] = []
    for strat in tested:
        r_orig = simulate_strategy(strat, ind_map, timestamps, cfg, ai_enabled=True)
        r_mut = simulate_strategy(strat, mut_ind, timestamps, cfg, ai_enabled=True)

        eq_diff = float(np.max(np.abs(r_orig["equity_curve"][:cutoff_idx] - r_mut["equity_curve"][:cutoff_idx])))
        t_orig = [e for e in r_orig["trades"] if e.exit_idx < cutoff_idx]
        t_mut = [e for e in r_mut["trades"] if e.exit_idx < cutoff_idx]

        trades_ok = len(t_orig) == len(t_mut)
        if trades_ok:
            for a, b in zip(t_orig, t_mut):
                if (
                    a.entry_idx != b.entry_idx
                    or a.exit_idx != b.exit_idx
                    or abs(a.net_pnl - b.net_pnl) > 1e-8
                    or abs(a.r_multiple - b.r_multiple) > 1e-8
                ):
                    trades_ok = False
                    break

        if eq_diff > 1e-8 or not trades_ok:
            mismatches.append(f"{strat.name} (eq_diff={eq_diff:.2e}, trades_ok={trades_ok})")

    return {
        "passed": len(mismatches) == 0,
        "cutoff_utc": cutoff_str,
        "tested_strategies": [s.name for s in tested],
        "mismatches": mismatches,
        "perturbed_channels": ["OHLCV", "funding_rate", "basis_pct", "fng_val", "news_sent"],
    }


def run_monte_carlo(
    trades: List[TradeEpisode],
    cfg: BotConfig,
    runs: Optional[int] = None,
) -> Dict[str, Any]:
    n_runs = int(runs or cfg.monte_carlo_runs)
    if len(trades) < 5:
        return {
            "runs": n_runs,
            "bust_prob_pct": 0.0,
            "median_final": round(cfg.initial_capital, 2),
            "p5_final": round(cfg.initial_capital, 2),
            "p95_final": round(cfg.initial_capital, 2),
            "median_max_dd_pct": 0.0,
            "sample_paths": [],
        }

    # Bootstrap realized fractional account returns (handles sizing mismatch honestly)
    r_arr = np.array([e.r_multiple for e in trades], dtype=np.float64)
    rk_arr = np.array([e.risk_pct_used for e in trades], dtype=np.float64)
    n_tr = len(trades)
    rng = np.random.default_rng(cfg.random_seed)

    finals = np.empty(n_runs, dtype=np.float64)
    max_dds = np.empty(n_runs, dtype=np.float64)
    busts = 0
    sample_paths: List[List[float]] = []

    for i in range(n_runs):
        idx = rng.integers(0, n_tr, size=n_tr)
        eq = cfg.initial_capital
        peak = eq
        mdd = 0.0
        busted = False
        keep_path = i < 40
        path = [eq] if keep_path else []
        for j in idx:
            step_ret = float(np.clip(r_arr[j] * rk_arr[j], -0.40, 0.80))
            eq *= 1.0 + step_ret
            if eq > peak:
                peak = eq
            dd = (peak - eq) / max(peak, 1e-8)
            if dd > mdd:
                mdd = dd
            if eq <= cfg.bust_threshold:
                busted = True
                eq = max(0.0, eq)
                if keep_path:
                    path.append(eq)
                break
            if keep_path:
                path.append(eq)
        if busted:
            busts += 1
        finals[i] = eq
        max_dds[i] = mdd * 100.0
        if keep_path:
            sample_paths.append(path)

    return {
        "runs": n_runs,
        "bust_prob_pct": round(100.0 * busts / max(n_runs, 1), 2),
        "median_final": round(float(np.median(finals)), 2),
        "p5_final": round(float(np.percentile(finals, 5)), 2),
        "p95_final": round(float(np.percentile(finals, 95)), 2),
        "median_max_dd_pct": round(float(np.median(max_dds)), 1),
        "sample_paths": sample_paths,
    }
