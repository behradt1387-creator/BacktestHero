import inspect
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import strategies as strat_mod
from config import BotConfig
from data_loader import load_aligned_universe
from indicators import build_universe_indicators

# Best Base (non-vetoed) performers from the 4h report
CORE_POOL = [
    "S13_KalmanHTFRegime",
    "S10_NewsOrShockBreakout",
    "S19_VolatilityRegimeSniper",
    "S20_MetaFundamentalEnsemble",
    "S12_BTCLedAltRotation",
    "S15_FVGInstitutionalImpulse",
    "S05_SuperTrendFundingFilter",
]


def discover_strategies() -> Dict[str, Any]:
    """Safely discovers strategies inside strategies.py without assuming factory name."""
    found: Dict[str, Any] = {}
    for fn_name in ("build_strategies", "get_all_strategies", "get_strategies", "make_strategies", "load_strategies"):
        fn = getattr(strat_mod, fn_name, None)
        if callable(fn):
            try:
                items = fn()
                if isinstance(items, (list, tuple)):
                    for st in items:
                        if hasattr(st, "name") and hasattr(st, "generate"):
                            found[str(st.name)] = st
                elif isinstance(items, dict):
                    for k, st in items.items():
                        if hasattr(st, "generate"):
                            found[str(getattr(st, "name", k))] = st
            except Exception:
                pass
    if found:
        return found

    base_cls = getattr(strat_mod, "StrategyBase", None)
    if base_cls is not None:
        for cls in base_cls.__subclasses__():
            try:
                if inspect.isabstract(cls):
                    continue
                inst = cls()
                if hasattr(inst, "name") and hasattr(inst, "generate"):
                    found[str(inst.name)] = inst
            except Exception:
                pass
    return found


def _get_atr(ind: Dict[str, np.ndarray]) -> np.ndarray:
    for k in ("atr14", "atr"):
        if k in ind:
            return np.asarray(ind[k], dtype=np.float64)
    hi = np.asarray(ind["high"], dtype=np.float64)
    lo = np.asarray(ind["low"], dtype=np.float64)
    cl = np.asarray(ind["close"], dtype=np.float64)
    prev_c = np.roll(cl, 1)
    prev_c[0] = cl[0]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    return pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)


def _is_low_vol_chop(ind: Dict[str, np.ndarray], i: int) -> bool:
    adx = float(ind["adx14"][i]) if "adx14" in ind else 25.0
    rk = float(ind["atr_pct_rank"][i]) if "atr_pct_rank" in ind else 0.5
    return math.isfinite(adx) and math.isfinite(rk) and adx < 18.0 and rk < 0.30


@dataclass
class Pos:
    symbol: str
    strat: str
    side: int
    entry_idx: int
    entry_px: float
    qty: float
    margin: float
    sl_px: float
    tp_px: float
    sl_dist: float
    entry_fee: float
    liq_px: float
    be_done: bool = False


def simulate_portfolio(
    strat_objs: List[Any],
    ind_map: Dict[str, Dict[str, np.ndarray]],
    timestamps: pd.DatetimeIndex,
    cfg: BotConfig,
    risk_pct: float = 0.03,
    max_open_pos: int = 3,
    max_heat_pct: float = 0.12,
    same_dir_mult: float = 0.65,
    fee_rate: float = 0.0005,
    slip_rate: float = 0.0003,
    min_notional_map: Optional[Dict[str, float]] = None,
    skip_low_vol_chop: bool = True,
    leverage: float = 6.0,
) -> Dict[str, Any]:
    symbols = list(ind_map.keys())
    n = len(timestamps)
    warmup = min(cfg.warmup_bars, max(50, n // 4))
    oos_idx = warmup + int((n - warmup) * (1.0 - max(0.0, min(0.6, cfg.oos_split_ratio))))

    # Precompute signals once per strategy/symbol (strictly causal arrays)
    sig_cache: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, float, float]]] = {}
    for st in strat_objs:
        sig_cache[st.name] = {}
        for sym in symbols:
            sp = st.generate(ind_map[sym], sym, warmup)
            sig_cache[st.name][sym] = (
                np.asarray(sp.long_sig, dtype=bool),
                np.asarray(sp.short_sig, dtype=bool),
                float(getattr(sp, "base_sl_atr", 2.1)),
                float(getattr(sp, "base_tp_rr", 3.0)),
            )

    atr_map = {sym: _get_atr(ind_map[sym]) for sym in symbols}
    cash = float(cfg.initial_capital)
    eq_curve = np.full(n, cash, dtype=np.float64)
    open_pos: Dict[str, Pos] = {}
    trades: List[Tuple[int, float, float, float, str]] = []  # (exit_idx, net_pnl, r_mult, fee, strat)
    min_notional_skips = 0
    peak_eq = cash
    prev_eq = cash
    busted = False

    be_r = 1.75
    trail_start_r = 2.40
    trail_atr_mult = 1.80

    for t in range(warmup, n):
        # 1. Exits (worst-case order on bar t; trail/BE applied AFTER checking previous SL)
        for sym in list(open_pos.keys()):
            pos = open_pos[sym]
            ind = ind_map[sym]
            hi = float(ind["high"][t])
            lo = float(ind["low"][t])
            op_t = float(ind["open"][t])
            atr_t = float(atr_map[sym][t - 1])

            if pos.side > 0:
                hit_liq = lo <= pos.liq_px
                hit_sl = lo <= pos.sl_px
                hit_tp = hi >= pos.tp_px
            else:
                hit_liq = hi >= pos.liq_px
                hit_sl = hi >= pos.sl_px
                hit_tp = lo <= pos.tp_px

            reason, raw_px = None, op_t
            if hit_liq and (not hit_sl or (pos.side > 0 and pos.liq_px >= pos.sl_px) or (pos.side < 0 and pos.liq_px <= pos.sl_px)):
                reason, raw_px = "LIQ", pos.liq_px
            elif hit_sl:
                reason, raw_px = "SL", pos.sl_px
            elif hit_tp:
                reason, raw_px = "TP", pos.tp_px

            if reason is not None:
                fill_px = raw_px if reason == "TP" else raw_px * (1.0 - slip_rate if pos.side > 0 else 1.0 + slip_rate)
                gross = pos.side * pos.qty * (fill_px - pos.entry_px)
                ex_fee = pos.qty * fill_px * fee_rate
                net = gross - pos.entry_fee - ex_fee
                cash_delta = gross - ex_fee
                if reason == "LIQ" and net < -pos.margin:
                    cash_delta += (-pos.margin - net)
                    net = -pos.margin
                cash += cash_delta
                r_m = net / max(pos.qty * pos.sl_dist, 1e-8)
                trades.append((t, net, r_m, pos.entry_fee + ex_fee, pos.strat))
                del open_pos[sym]
            else:
                # Causal SL update for NEXT bar (t+1)
                fav_r = (hi - pos.entry_px) / pos.sl_dist if pos.side > 0 else (pos.entry_px - lo) / pos.sl_dist
                if not pos.be_done and fav_r >= be_r:
                    be_px = pos.entry_px * (1.0 + 0.0012 if pos.side > 0 else 1.0 - 0.0012)
                    if (pos.side > 0 and be_px > pos.sl_px) or (pos.side < 0 and be_px < pos.sl_px):
                        pos.sl_px = be_px
                    pos.be_done = True
                if fav_r >= trail_start_r and math.isfinite(atr_t) and atr_t > 0:
                    if pos.side > 0:
                        pos.sl_px = max(pos.sl_px, hi - trail_atr_mult * atr_t)
                    else:
                        pos.sl_px = min(pos.sl_px, lo + trail_atr_mult * atr_t)

        mtm = cash + sum(p.side * p.qty * (float(ind_map[s]["close"][t]) - p.entry_px) for s, p in open_pos.items())
        if mtm <= 10.0:
            eq_curve[t:] = max(0.0, mtm)
            busted = True
            break

        # 2. Entries strictly from closed bar t-1, executed at open[t]
        if len(open_pos) < max_open_pos:
            dd_now = (peak_eq - prev_eq) / max(peak_eq, 1e-8)
            dd_mult = 0.50 if dd_now >= 0.25 else (0.70 if dd_now >= 0.15 else 1.0)
            active_heat = sum((p.qty * p.sl_dist) / max(prev_eq, 1e-8) for p in open_pos.values())

            for sym in symbols:
                if sym in open_pos or len(open_pos) >= max_open_pos:
                    continue
                if active_heat >= max_heat_pct:
                    break
                ind = ind_map[sym]
                if skip_low_vol_chop and _is_low_vol_chop(ind, t - 1):
                    continue
                op_t = float(ind["open"][t])
                atr_sig = float(atr_map[sym][t - 1])
                if not (math.isfinite(atr_sig) and atr_sig > 0 and op_t > 0):
                    continue

                # Vote/pick highest-priority signal fired on bar t-1
                long_hits = []
                short_hits = []
                for st in strat_objs:
                    ls, ss, sl_m, tp_r = sig_cache[st.name][sym]
                    if ls[t - 1]:
                        long_hits.append((st.name, sl_m, tp_r))
                    elif ss[t - 1]:
                        short_hits.append((st.name, sl_m, tp_r))
                if not long_hits and not short_hits:
                    continue
                if len(long_hits) == len(short_hits):
                    continue
                if len(long_hits) > len(short_hits):
                    side, picked = 1, long_hits[0]
                else:
                    side, picked = -1, short_hits[0]

                chosen_name, sl_mult, tp_rr = picked
                entry_px = op_t * (1.0 + slip_rate if side > 0 else 1.0 - slip_rate)
                sl_dist = max(entry_px * 0.004, sl_mult * atr_sig)
                sl_pct = sl_dist / entry_px
                # Cost guard
                if (2.0 * (fee_rate + slip_rate)) / sl_pct > 0.22:
                    continue

                same_dir = any(p.side == side for p in open_pos.values())
                eff_r = risk_pct * dd_mult * (same_dir_mult if same_dir else 1.0)
                eff_r = min(eff_r, max_heat_pct - active_heat)
                if eff_r <= 0.002:
                    continue

                used_m = sum(p.margin for p in open_pos.values())
                free_eq = max(0.0, prev_eq - used_m)
                notional = min((prev_eq * eff_r) / sl_pct, free_eq * leverage * 0.92)
                min_req = (min_notional_map or {}).get(sym, 5.0)
                if notional < min_req:
                    min_notional_skips += 1
                    continue

                qty = notional / entry_px
                margin = notional / leverage
                en_fee = notional * fee_rate
                cash -= en_fee
                sl_px = entry_px - side * sl_dist
                tp_px = entry_px + side * (sl_dist * tp_rr)
                liq_px = entry_px * (1.0 - 1.0 / leverage + 0.005) if side > 0 else entry_px * (1.0 + 1.0 / leverage - 0.005)
                open_pos[sym] = Pos(
                    symbol=sym, strat=chosen_name, side=side, entry_idx=t, entry_px=entry_px,
                    qty=qty, margin=margin, sl_px=sl_px, tp_px=tp_px, sl_dist=sl_dist,
                    entry_fee=en_fee, liq_px=liq_px,
                )
                active_heat += (qty * sl_dist) / max(prev_eq, 1e-8)

        eq_end = cash + sum(p.side * p.qty * (float(ind_map[s]["close"][t]) - p.entry_px) for s, p in open_pos.items())
        eq_curve[t] = max(0.0, eq_end)
        prev_eq = eq_curve[t]
        peak_eq = max(peak_eq, prev_eq)

    def _stats(tr_list, eq_sl, eq0):
        fe = float(eq_sl[-1]) if len(eq_sl) else eq0
        pks = np.maximum.accumulate(np.maximum(eq_sl, 1e-8))
        mdd = float(np.max((pks - eq_sl) / pks) * 100.0) if len(eq_sl) else 0.0
        if not tr_list:
            return {"eq": fe, "ret": 0.0, "pf": 0.0, "exp_r": 0.0, "mdd": mdd, "tr": 0, "fees": 0.0}
        pnls = np.array([x[1] for x in tr_list])
        rs = np.array([x[2] for x in tr_list])
        gw, gl = float(pnls[pnls > 0].sum()), float(abs(pnls[pnls < 0].sum()))
        pf = gw / gl if gl > 1e-9 else (99.9 if gw > 0 else 0.0)
        return {
            "eq": fe, "ret": (fe / max(eq0, 1e-8) - 1.0) * 100.0,
            "pf": min(pf, 99.9), "exp_r": float(np.mean(rs)),
            "mdd": mdd, "tr": len(tr_list), "fees": float(sum(x[3] for x in tr_list)),
        }

    fm = _stats(trades, eq_curve[warmup:], cfg.initial_capital)
    om = _stats([x for x in trades if x[0] >= oos_idx], eq_curve[oos_idx:], max(float(eq_curve[oos_idx - 1]), 1e-8))
    months = max(1.0, (timestamps[-1] - timestamps[warmup]).total_seconds() / (30.44 * 86400.0))
    mo_pct = ((fm["eq"] / cfg.initial_capital) ** (1.0 / months) - 1.0) * 100.0 if fm["eq"] > 0 else -100.0
    return {"full": fm, "oos": om, "mo_pct": mo_pct, "skips": min_notional_skips, "busted": busted}


def main() -> None:
    cfg = BotConfig()
    if hasattr(cfg, "timeframe"):
        cfg.timeframe = os.getenv("TIMEFRAME", "4h")
    ohlcv, funds, _, ts = load_aligned_universe(cfg)
    ind_map = build_universe_indicators(ohlcv, funds)
    all_strats = discover_strategies()
    pool = [all_strats[n] for n in CORE_POOL if n in all_strats]
    print(f"[POOL] Found {len(pool)}/{len(CORE_POOL)} target strategies: {[s.name for s in pool]}")
    if not pool:
        raise RuntimeError("No strategies discovered — check strategies.py factory name.")

    mn_binance_2026 = {"BTCUSDT": 50.0, "ETHUSDT": 20.0, "SOLUSDT": 5.0}
    mn_low = {"BTCUSDT": 5.0, "ETHUSDT": 5.0, "SOLUSDT": 5.0}

    tests = [
        ("S12_Only_Base_2%_Taker", [all_strats["S12_BTCLedAltRotation"]] if "S12_BTCLedAltRotation" in all_strats else pool[:1], 0.02, 0.0005, 0.0003, mn_binance_2026, False),
        ("POOL7_2%_Taker_Bin26", pool, 0.02, 0.0005, 0.0003, mn_binance_2026, True),
        ("POOL7_3.5%_Taker_Bin26", pool, 0.035, 0.0005, 0.0003, mn_binance_2026, True),
        ("POOL7_5%_Taker_Bin26", pool, 0.05, 0.0005, 0.0003, mn_binance_2026, True),
        ("POOL7_3.5%_Maker_LowMN", pool, 0.035, 0.0002, 0.0001, mn_low, True),
        ("POOL7_5%_Maker_LowMN", pool, 0.05, 0.0002, 0.0001, mn_low, True),
    ]

    print(f"\n{'Scenario':26s} | {'Eq($)':>9s} | {'Mo%':>6s} | {'PF':>4s} | {'ExpR':>6s} | {'DD%':>5s} | {'Tr':>4s} | {'Skp':>4s} | {'OOS%':>7s} | {'OOS_PF':>6s}")
    print("-" * 106)
    for label, s_objs, r_pct, fee, slip, mn_map, chop_flt in tests:
        res = simulate_portfolio(
            s_objs, ind_map, ts, cfg,
            risk_pct=r_pct, max_open_pos=3, max_heat_pct=max(0.10, r_pct * 2.8),
            fee_rate=fee, slip_rate=slip, min_notional_map=mn_map, skip_low_vol_chop=chop_flt,
        )
        fm, om = res["full"], res["oos"]
        print(
            f"{label:26s} | {fm['eq']:9.2f} | {res['mo_pct']:+6.2f} | {fm['pf']:4.2f} | {fm['exp_r']:+6.3f} | "
            f"{fm['mdd']:5.1f} | {fm['tr']:4d} | {res['skips']:4d} | {om['ret']:+7.1f} | {om['pf']:6.2f}"
        )


if __name__ == "__main__":
    main()
