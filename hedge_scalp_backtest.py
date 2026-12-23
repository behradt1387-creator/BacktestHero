import argparse
import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

HEADERS = {"User-Agent": "hedge-scalp-1m-lab/1.0"}


# ---------------------------------------------------------------------------
# 1. Load 5 Years of Real BTCUSDT Futures 1m Data from Binance Vision
# ---------------------------------------------------------------------------
def _detect_ts_unit(arr: np.ndarray) -> str:
    if arr.size == 0:
        return "ms"
    v = float(arr[0])
    if v > 1e17:
        return "ns"
    if v > 1e14:
        return "us"
    if v > 1e11:
        return "ms"
    return "s"


def _month_list(start_dt: datetime, end_dt: datetime) -> List[Tuple[int, int]]:
    out = []
    cur = datetime(start_dt.year, start_dt.month, 1, tzinfo=timezone.utc)
    limit = datetime(end_dt.year, end_dt.month, 1, tzinfo=timezone.utc)
    while cur < limit:
        out.append((cur.year, cur.month))
        cur = datetime(
            cur.year + (1 if cur.month == 12 else 0),
            1 if cur.month == 12 else cur.month + 1,
            1,
            tzinfo=timezone.utc,
        )
    return out


def _fetch_zip_csv(url: str, timeout: int = 25) -> Optional[bytes]:
    for att in range(2):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    csvs = [n for n in zf.namelist() if n.endswith(".csv")]
                    return zf.read(csvs[0]) if csvs else None
        except Exception:
            time.sleep(0.35 * (att + 1))
    return None


def _parse_1m_zip(raw: bytes) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    d = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 1, 2, 3, 4])
    if d.empty:
        return None
    first = str(d.iloc[0, 0]).strip().lower()
    if not first.replace(".", "", 1).isdigit():
        d = d.iloc[1:].reset_index(drop=True)
    if d.empty:
        return None
    ts_raw = pd.to_numeric(d.iloc[:, 0], errors="coerce").to_numpy(dtype=np.float64)
    op = pd.to_numeric(d.iloc[:, 1], errors="coerce").to_numpy(dtype=np.float64)
    hi = pd.to_numeric(d.iloc[:, 2], errors="coerce").to_numpy(dtype=np.float64)
    lo = pd.to_numeric(d.iloc[:, 3], errors="coerce").to_numpy(dtype=np.float64)
    cl = pd.to_numeric(d.iloc[:, 4], errors="coerce").to_numpy(dtype=np.float64)

    ok = np.isfinite(ts_raw) & np.isfinite(op) & np.isfinite(hi) & np.isfinite(lo) & np.isfinite(cl) & (op > 0)
    if not np.any(ok):
        return None
    ts_raw, op, hi, lo, cl = ts_raw[ok], op[ok], hi[ok], lo[ok], cl[ok]
    unit = _detect_ts_unit(ts_raw)
    div = {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}[unit]
    ts_sec = (ts_raw / div).astype(np.int64)
    hi = np.maximum(hi, np.maximum(op, cl))
    lo = np.minimum(lo, np.minimum(op, cl))
    return ts_sec, op, hi, lo, cl


def load_btc_1m(symbol: str, months: int, cache_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    os.makedirs(cache_dir, exist_ok=True)
    npz_path = os.path.join(cache_dir, f"{symbol}_1m_{months}m.npz")
    if os.path.exists(npz_path) and (time.time() - os.path.getmtime(npz_path)) < 36 * 3600:
        data = np.load(npz_path)
        return data["ts"], data["op"], data["hi"], data["lo"], data["cl"]

    now_dt = datetime.now(timezone.utc)
    start_dt = now_dt - timedelta(days=int(months * 30.5))
    base = "https://data.binance.vision/data/futures/um"

    urls = [
        f"{base}/monthly/klines/{symbol}/1m/{symbol}-1m-{y:04d}-{m:02d}.zip"
        for (y, m) in _month_list(start_dt, now_dt)
    ]
    cur_day = datetime(now_dt.year, now_dt.month, 1, tzinfo=timezone.utc)
    while cur_day.date() < now_dt.date():
        urls.append(
            f"{base}/daily/klines/{symbol}/1m/{symbol}-1m-{cur_day.year:04d}-{cur_day.month:02d}-{cur_day.day:02d}.zip"
        )
        cur_day += timedelta(days=1)

    chunks = []
    print(f"[DATA] Downloading {len(urls)} Binance Vision 1m archives for {symbol}...")
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_fetch_zip_csv, u) for u in urls]
        for fut in as_completed(futs):
            raw = fut.result()
            if raw:
                parsed = _parse_1m_zip(raw)
                if parsed is not None:
                    chunks.append(parsed)

    if not chunks:
        raise RuntimeError(f"Failed to download 1m data for {symbol} from Binance Vision.")

    ts = np.concatenate([c[0] for c in chunks])
    op = np.concatenate([c[1] for c in chunks])
    hi = np.concatenate([c[2] for c in chunks])
    lo = np.concatenate([c[3] for c in chunks])
    cl = np.concatenate([c[4] for c in chunks])

    # Sort and deduplicate by timestamp
    order = np.argsort(ts, kind="mergesort")
    ts, op, hi, lo, cl = ts[order], op[order], hi[order], lo[order], cl[order]
    _, uniq_idx = np.unique(ts, return_index=True)
    ts, op, hi, lo, cl = ts[uniq_idx], op[uniq_idx], hi[uniq_idx], lo[uniq_idx], cl[uniq_idx]

    start_sec = int(start_dt.timestamp())
    keep = ts >= start_sec
    ts, op, hi, lo, cl = ts[keep], op[keep], hi[keep], lo[keep], cl[keep]

    np.savez(npz_path, ts=ts, op=op, hi=hi, lo=lo, cl=cl)
    print(f"[DATA] Cached {len(ts):,} 1m bars to {npz_path}")
    return ts, op, hi, lo, cl


# ---------------------------------------------------------------------------
# 2. Mode A: PAIR_WAIT (Open Long+Short together, wait until both close)
# ---------------------------------------------------------------------------
def run_pair_wait(
    ts_l: List[int],
    op_l: List[float],
    hi_l: List[float],
    lo_l: List[float],
    years_l: List[int],
    leverage: float,
    tp_move: float,
    sl_move: float,
    entry_fee: float,
    tp_fee: float,
    sl_fee: float,
    entry_slip: float,
    tp_slip: float,
    sl_slip: float,
    worst_case: bool,
    capital: float = 50.0,
    bust_usd: float = 1.0,
) -> Dict[str, object]:
    n = len(op_l)
    m_leg = capital * 0.5
    notional_leg = m_leg * leverage

    fixed_gross = 0.0
    fixed_fees = 0.0
    fixed_net = 0.0
    yearly_fixed_net: Dict[int, float] = {}

    comp_eq = capital
    peak_eq = capital
    max_dd = 0.0
    busted = False
    bust_ts = None

    case1_cnt = 0  # Both legs hit TP
    case2_cnt = 0  # One TP, one SL
    ambig_cnt = 0  # Intrabar 1m order ambiguous

    l_open = False
    s_open = False
    entry_px = 0.0
    l_eff_en = 0.0
    s_eff_en = 0.0
    l_tp = 0.0
    l_sl = 0.0
    s_tp = 0.0
    s_sl = 0.0
    l_qty = 0.0
    s_qty = 0.0
    pair_en_fee = 0.0
    l_exit_px = 0.0
    s_exit_px = 0.0
    l_exit_is_tp = False
    s_exit_is_tp = False

    wait_next = False

    for i in range(n):
        if wait_next:
            wait_next = False
            continue

        o = op_l[i]
        h = hi_l[i]
        l = lo_l[i]

        if not l_open and not s_open:
            entry_px = o
            l_eff_en = entry_px * (1.0 + entry_slip)
            s_eff_en = entry_px * (1.0 - entry_slip)
            l_tp = entry_px * (1.0 + tp_move)
            l_sl = entry_px * (1.0 - sl_move)
            s_tp = entry_px * (1.0 - tp_move)
            s_sl = entry_px * (1.0 + sl_move)
            l_qty = notional_leg / l_eff_en
            s_qty = notional_leg / s_eff_en
            pair_en_fee = (l_qty * l_eff_en + s_qty * s_eff_en) * entry_fee
            l_open = True
            s_open = True

        closed_pair = False
        is_c1 = False

        if l_open and s_open:
            l_htp = h >= l_tp
            l_hsl = l <= l_sl
            s_htp = l <= s_tp
            s_hsl = h >= s_sl

            if (l_hsl and s_hsl) or (s_hsl and s_htp) or (l_hsl and l_htp):
                ambig_cnt += 1
                if worst_case:
                    if s_hsl:
                        l_exit_px = l_tp * (1.0 - tp_slip)
                        s_exit_px = (o if o > s_sl else s_sl) * (1.0 + sl_slip)
                        l_exit_is_tp, s_exit_is_tp = True, False
                    else:
                        s_exit_px = s_tp * (1.0 + tp_slip)
                        l_exit_px = (o if o < l_sl else l_sl) * (1.0 - sl_slip)
                        l_exit_is_tp, s_exit_is_tp = False, True
                    is_c1 = False
                else:
                    l_exit_px = l_tp * (1.0 - tp_slip)
                    s_exit_px = s_tp * (1.0 + tp_slip)
                    l_exit_is_tp, s_exit_is_tp = True, True
                    is_c1 = True
                l_open = False
                s_open = False
                closed_pair = True
            elif s_hsl:
                l_exit_px = l_tp * (1.0 - tp_slip)
                s_exit_px = (o if o > s_sl else s_sl) * (1.0 + sl_slip)
                l_exit_is_tp, s_exit_is_tp = True, False
                l_open = False
                s_open = False
                is_c1 = False
                closed_pair = True
            elif l_hsl:
                s_exit_px = s_tp * (1.0 + tp_slip)
                l_exit_px = (o if o < l_sl else l_sl) * (1.0 - sl_slip)
                l_exit_is_tp, s_exit_is_tp = False, True
                l_open = False
                s_open = False
                is_c1 = False
                closed_pair = True
            elif l_htp and s_htp:
                l_exit_px = l_tp * (1.0 - tp_slip)
                s_exit_px = s_tp * (1.0 + tp_slip)
                l_exit_is_tp, s_exit_is_tp = True, True
                l_open = False
                s_open = False
                is_c1 = True
                closed_pair = True
            elif l_htp:
                l_exit_px = l_tp * (1.0 - tp_slip)
                l_exit_is_tp = True
                l_open = False
            elif s_htp:
                s_exit_px = s_tp * (1.0 + tp_slip)
                s_exit_is_tp = True
                s_open = False

        elif l_open:
            l_htp = h >= l_tp
            l_hsl = l <= l_sl
            if l_htp and l_hsl:
                ambig_cnt += 1
                if worst_case:
                    l_exit_px = (o if o < l_sl else l_sl) * (1.0 - sl_slip)
                    l_exit_is_tp = False
                    is_c1 = False
                else:
                    l_exit_px = l_tp * (1.0 - tp_slip)
                    l_exit_is_tp = True
                    is_c1 = True
                l_open = False
                closed_pair = True
            elif l_hsl:
                l_exit_px = (o if o < l_sl else l_sl) * (1.0 - sl_slip)
                l_exit_is_tp = False
                l_open = False
                is_c1 = False
                closed_pair = True
            elif l_htp:
                l_exit_px = l_tp * (1.0 - tp_slip)
                l_exit_is_tp = True
                l_open = False
                is_c1 = True
                closed_pair = True

        elif s_open:
            s_htp = l <= s_tp
            s_hsl = h >= s_sl
            if s_htp and s_hsl:
                ambig_cnt += 1
                if worst_case:
                    s_exit_px = (o if o > s_sl else s_sl) * (1.0 + sl_slip)
                    s_exit_is_tp = False
                    is_c1 = False
                else:
                    s_exit_px = s_tp * (1.0 + tp_slip)
                    s_exit_is_tp = True
                    is_c1 = True
                s_open = False
                closed_pair = True
            elif s_hsl:
                s_exit_px = (o if o > s_sl else s_sl) * (1.0 + sl_slip)
                s_exit_is_tp = False
                s_open = False
                is_c1 = False
                closed_pair = True
            elif s_htp:
                s_exit_px = s_tp * (1.0 + tp_slip)
                s_exit_is_tp = True
                s_open = False
                is_c1 = True
                closed_pair = True

        if closed_pair:
            if is_c1:
                case1_cnt += 1
            else:
                case2_cnt += 1

            g_pnl = l_qty * (l_exit_px - l_eff_en) + s_qty * (s_eff_en - s_exit_px)
            ex_fee = (
                l_qty * l_exit_px * (tp_fee if l_exit_is_tp else sl_fee)
                + s_qty * s_exit_px * (tp_fee if s_exit_is_tp else sl_fee)
            )
            t_fee = pair_en_fee + ex_fee
            p_net = g_pnl - t_fee

            fixed_gross += g_pnl
            fixed_fees += t_fee
            fixed_net += p_net
            yr = years_l[i]
            yearly_fixed_net[yr] = yearly_fixed_net.get(yr, 0.0) + p_net

            if not busted:
                pair_ret = p_net / capital
                comp_eq *= max(0.0, 1.0 + pair_ret)
                if comp_eq > peak_eq:
                    peak_eq = comp_eq
                dd = (peak_eq - comp_eq) / peak_eq * 100.0 if peak_eq > 0 else 100.0
                if dd > max_dd:
                    max_dd = dd
                if comp_eq <= bust_usd:
                    busted = True
                    bust_ts = ts_l[i]

            wait_next = True

    total_pairs = case1_cnt + case2_cnt
    c1_rate = (case1_cnt / total_pairs * 100.0) if total_pairs else 0.0
    ev_pct = (fixed_net / capital / total_pairs * 100.0) if total_pairs else 0.0
    days_to_bust = ((bust_ts - ts_l[0]) / 86400.0) if (busted and bust_ts is not None) else None

    return {
        "pairs": total_pairs,
        "case1_rate": c1_rate,
        "ambig": ambig_cnt,
        "fixed_gross": fixed_gross,
        "fixed_fees": fixed_fees,
        "fixed_net": fixed_net,
        "ev_pct_per_pair": ev_pct,
        "comp_eq": comp_eq,
        "max_dd": max_dd,
        "busted": busted,
        "days_to_bust": days_to_bust,
        "yearly_fixed_net": yearly_fixed_net,
    }


# ---------------------------------------------------------------------------
# 3. Mode B: CONT_REOPEN (Reopen each closed leg immediately on next bar)
# ---------------------------------------------------------------------------
def run_cont_reopen(
    ts_l: List[int],
    op_l: List[float],
    hi_l: List[float],
    lo_l: List[float],
    leverage: float,
    tp_move: float,
    sl_move: float,
    entry_fee: float,
    tp_fee: float,
    sl_fee: float,
    entry_slip: float,
    tp_slip: float,
    sl_slip: float,
    worst_case: bool,
    capital: float = 50.0,
) -> Dict[str, object]:
    n = len(op_l)
    m_leg = capital * 0.5
    notional_leg = m_leg * leverage

    l_open = False
    s_open = False
    l_en, l_tp, l_sl, l_qty, l_efee = 0.0, 0.0, 0.0, 0.0, 0.0
    s_en, s_tp, s_sl, s_qty, s_efee = 0.0, 0.0, 0.0, 0.0, 0.0

    l_wins, l_losses = 0, 0
    s_wins, s_losses = 0, 0
    ambig = 0
    gross_tot = 0.0
    fee_tot = 0.0

    for i in range(n):
        o = op_l[i]
        h = hi_l[i]
        l = lo_l[i]

        if not l_open:
            l_en = o * (1.0 + entry_slip)
            l_tp = o * (1.0 + tp_move)
            l_sl = o * (1.0 - sl_move)
            l_qty = notional_leg / l_en
            l_efee = notional_leg * entry_fee
            l_open = True
        if not s_open:
            s_en = o * (1.0 - entry_slip)
            s_tp = o * (1.0 - tp_move)
            s_sl = o * (1.0 + sl_move)
            s_qty = notional_leg / s_en
            s_efee = notional_leg * entry_fee
            s_open = True

        # Check Long leg
        l_htp = h >= l_tp
        l_hsl = l <= l_sl
        if l_htp or l_hsl:
            if l_htp and l_hsl:
                ambig += 1
                is_tp = not worst_case
            else:
                is_tp = l_htp
            if is_tp:
                ex = l_tp * (1.0 - tp_slip)
                ex_f = l_qty * ex * tp_fee
                l_wins += 1
            else:
                ex = (o if o < l_sl else l_sl) * (1.0 - sl_slip)
                ex_f = l_qty * ex * sl_fee
                l_losses += 1
            gross_tot += l_qty * (ex - l_en)
            fee_tot += l_efee + ex_f
            l_open = False

        # Check Short leg
        s_htp = l <= s_tp
        s_hsl = h >= s_sl
        if s_htp or s_hsl:
            if s_htp and s_hsl:
                ambig += 1
                is_tp = not worst_case
            else:
                is_tp = s_htp
            if is_tp:
                ex = s_tp * (1.0 + tp_slip)
                ex_f = s_qty * ex * tp_fee
                s_wins += 1
            else:
                ex = (o if o > s_sl else s_sl) * (1.0 + sl_slip)
                ex_f = s_qty * ex * sl_fee
                s_losses += 1
            gross_tot += s_qty * (s_en - ex)
            fee_tot += s_efee + ex_f
            s_open = False

    tot_tr = l_wins + l_losses + s_wins + s_losses
    wr = ((l_wins + s_wins) / tot_tr * 100.0) if tot_tr else 0.0
    net_tot = gross_tot - fee_tot
    return {
        "trades": tot_tr,
        "win_rate": wr,
        "l_wr": (l_wins / max(1, l_wins + l_losses) * 100.0),
        "s_wr": (s_wins / max(1, s_wins + s_losses) * 100.0),
        "ambig": ambig,
        "fixed_gross": gross_tot,
        "fixed_fees": fee_tot,
        "fixed_net": net_tot,
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="5-Year 1m BTCUSDT Hedge Scalp Backtest (20x TP5/SL15)")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--months", type=int, default=60)
    ap.add_argument("--capital", type=float, default=50.0)
    ap.add_argument("--leverage", type=float, default=20.0)
    ap.add_argument("--tp-lev-pct", type=float, default=5.0)
    ap.add_argument("--sl-lev-pct", type=float, default=15.0)
    ap.add_argument("--cache-dir", default="hedge_cache")
    ap.add_argument("--report-path", default="reports/hedge_scalp_report.md")
    args = ap.parse_args()

    ts, op, hi, lo, cl = load_btc_1m(args.symbol, args.months, args.cache_dir)
    start_s = datetime.fromtimestamp(int(ts[0]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    end_s = datetime.fromtimestamp(int(ts[-1]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    years_l = pd.to_datetime(ts, unit="s", utc=True).year.to_numpy(dtype=np.int16).tolist()

    ts_l = ts.tolist()
    op_l = op.tolist()
    hi_l = hi.tolist()
    lo_l = lo.tolist()

    tp_move = (args.tp_lev_pct / 100.0) / args.leverage
    sl_move = (args.sl_lev_pct / 100.0) / args.leverage

    fee_profiles = [
        ("Zero_Fee_0%", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ("MakerIn+TP_TakerSL", 0.0002, 0.0002, 0.0005, 0.0, 0.0, 0.0),
        ("Taker_0.05%_0Slip", 0.0005, 0.0005, 0.0005, 0.0, 0.0, 0.0),
        ("Taker_0.05%+Slip_0.03%", 0.0005, 0.0005, 0.0005, 0.0003, 0.0003, 0.0003),
    ]

    lines: List[str] = []
    lines.append(f"# گزارش بکتست ۵ ساله استراتژی هج اسکالپ روی `{args.symbol}` (تایم‌فریم `1m`)")
    lines.append("")
    lines.append(
        f"- **بازه داده واقعی:** `{start_s} -> {end_s}` | **تعداد کندل 1m:** `{len(ts):,}`"
    )
    lines.append(
        f"- **تنظیمات اصلی:** اهرم `{args.leverage:.0f}x` | "
        f"حد سود با اهرم `+{args.tp_lev_pct:.1f}%` (حرکت واقعی `{tp_move*100:.3f}%`) | "
        f"حد ضرر با اهرم `-{args.sl_lev_pct:.1f}%` (حرکت واقعی `{sl_move*100:.3f}%`) | سرمایه اولیه `${args.capital:.2f}`"
    )
    lines.append("- **توضیح فاندینگ:** در حالت جفتی وقتی هر دو طرف بازند فاندینگ هم‌اندازه است و خنثی می‌شود؛ فاندینگ جزئی لحظه تک‌لگ محاسبه نشده است.")
    lines.append("")

    # Table 1: Mode A - PAIR_WAIT
    lines.append("## ۱. حالت A — جفت هم‌زمان (`PAIR_WAIT`: پس از بسته‌شدن هر دو طرف، جفت بعدی باز می‌شود)")
    lines.append("")
    lines.append("| کارمزد | ترتیب مبهم 1m | تعداد جفت | نرخ برد (جفت TP)% | کندل مبهم | سود ناخالص (ثابت $) | کارمزد کل ($) | خالص ۵ سال (ثابت $) | EV/جفت% | اکوییتی مرکب ($) | روز تا باست |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    best_maker_res = None
    taker_res = None
    for f_lbl, ef, tf, sf, es, ts_slip, ss in fee_profiles:
        for order_lbl, wc in (("SL_First", True), ("TP_First", False)):
            if f_lbl == "Taker_0.05%+Slip_0.03%" and not wc:
                continue
            r = run_pair_wait(
                ts_l, op_l, hi_l, lo_l, years_l,
                args.leverage, tp_move, sl_move,
                ef, tf, sf, es, ts_slip, ss,
                worst_case=wc, capital=args.capital,
            )
            dtb = f"{r['days_to_bust']:.1f} روز" if r["busted"] else "زنده"
            lines.append(
                f"| `{f_lbl}` | `{order_lbl}` | {r['pairs']:,} | {r['case1_rate']:.2f}% | {r['ambig']:,} | "
                f"${r['fixed_gross']:+,.2f} | ${r['fixed_fees']:,.2f} | **${r['fixed_net']:+,.2f}** | "
                f"{r['ev_pct_per_pair']:+.3f}% | ${r['comp_eq']:.2f} | {dtb} |"
            )
            if f_lbl == "MakerIn+TP_TakerSL" and wc:
                best_maker_res = r
            if f_lbl == "Taker_0.05%_0Slip" and wc:
                taker_res = r

    # Table 2: Mode B - CONT_REOPEN
    lines.append("")
    lines.append("## ۲. حالت B — بازکردن مجدد لحظه‌ای (`CONT_REOPEN`: هر طرف بسته شد بلافاصله دوباره باز می‌شود)")
    lines.append("")
    lines.append("| کارمزد | ترتیب مبهم 1m | کل معاملات | وین‌ریت کل% | Long WR% | Short WR% | سود ناخالص (ثابت $) | کارمزد کل ($) | خالص ۵ سال (ثابت $) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for f_lbl, ef, tf, sf, es, ts_slip, ss in fee_profiles:
        for order_lbl, wc in (("SL_First", True), ("TP_First", False)):
            if f_lbl in ("Taker_0.05%_0Slip", "Taker_0.05%+Slip_0.03%") and not wc:
                continue
            r = run_cont_reopen(
                ts_l, op_l, hi_l, lo_l,
                args.leverage, tp_move, sl_move,
                ef, tf, sf, es, ts_slip, ss,
                worst_case=wc, capital=args.capital,
            )
            lines.append(
                f"| `{f_lbl}` | `{order_lbl}` | {r['trades']:,} | {r['win_rate']:.2f}% | {r['l_wr']:.2f}% | "
                f"{r['s_wr']:.2f}% | ${r['fixed_gross']:+,.2f} | ${r['fixed_fees']:,.2f} | **${r['fixed_net']:+,.2f}** |"
            )

    # Table 3: Yearly breakdown for Maker vs Taker (SL_First, Fixed $50 base)
    if best_maker_res and taker_res:
        lines.append("")
        lines.append("## ۳. سود و زیان خالص سال‌به‌سال در حالت `PAIR_WAIT` (`SL_First`، پایه ثابت `$50`)")
        lines.append("")
        lines.append("| سال | MakerIn+TP / TakerSL ($) | Taker 0.05% ($) |")
        lines.append("|---:|---:|---:|")
        all_yrs = sorted(set(best_maker_res["yearly_fixed_net"].keys()) | set(taker_res["yearly_fixed_net"].keys()))
        for yr in all_yrs:
            lines.append(
                f"| {yr} | ${best_maker_res['yearly_fixed_net'].get(yr, 0.0):+,.2f} | "
                f"${taker_res['yearly_fixed_net'].get(yr, 0.0):+,.2f} |"
            )

    # Table 4: Distance / Fee Sensitivity Grid (PAIR_WAIT, MakerIn+TP / TakerSL, SL_First)
    lines.append("")
    lines.append("## ۴. تست حساسیت فاصله `TP / SL` (حالت `PAIR_WAIT` | کارمزد `Maker 0.02% / SL Taker 0.05%` | `SL_First`)")
    lines.append("")
    lines.append("| حرکت واقعی TP / SL | معادل با اهرم 20x | تعداد جفت | نرخ برد% | خالص ۵ سال (ثابت $) | کارمزد کل ($) | اکوییتی مرکب ($) | روز تا باست |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for tp_m, sl_m in ((0.0025, 0.0075), (0.005, 0.015), (0.01, 0.03), (0.02, 0.06), (0.0025, 0.0025), (0.005, 0.005)):
        r = run_pair_wait(
            ts_l, op_l, hi_l, lo_l, years_l,
            args.leverage, tp_m, sl_m,
            0.0002, 0.0002, 0.0005, 0.0, 0.0, 0.0,
            worst_case=True, capital=args.capital,
        )
        dtb = f"{r['days_to_bust']:.1f} روز" if r["busted"] else "زنده"
        lines.append(
            f"| `{tp_m*100:.2f}% / {sl_m*100:.2f}%` | `+{tp_m*args.leverage*100:.0f}% / -{sl_m*args.leverage*100:.0f}%` | "
            f"{r['pairs']:,} | {r['case1_rate']:.2f}% | ${r['fixed_net']:+,.2f} | ${r['fixed_fees']:,.2f} | "
            f"${r['comp_eq']:.2f} | {dtb} |"
        )

    lines.append("")
    lines.append(f"_زمان اجرا: `{time.time() - t0:.1f}` ثانیه_")
    report = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(args.report_path) or ".", exist_ok=True)
    with open(args.report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
