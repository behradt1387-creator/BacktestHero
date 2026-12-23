import json
import os
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ai_core import FEATURE_NAMES
from config import BotConfig
from indicators import REGIME_NAMES


def _plot_equity_curves(
    timestamps: pd.DatetimeIndex,
    ai_ranked: List[Dict[str, Any]],
    cfg: BotConfig,
    out_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6), dpi=130)
    top = ai_ranked[:5]
    warmup = min(cfg.warmup_bars, len(timestamps) - 1)
    oos_idx = top[0]["oos_start_idx"]
    x_dt = timestamps[warmup:]

    for res in top:
        y = np.maximum(res["equity_curve"][warmup:], 0.5)
        ax.plot(x_dt, y, linewidth=1.6, label=f"{res['strategy_name']} (${res['metrics']['final_equity']:.2f})")

    ax.axhline(cfg.bust_threshold, color="crimson", linestyle="--", linewidth=1.2, label=f"Bust (${cfg.bust_threshold:.0f})")
    ax.axvline(timestamps[oos_idx], color="dimgray", linestyle=":", linewidth=1.4, label=f"OOS Frozen Start ({timestamps[oos_idx].strftime('%Y-%m-%d')})")
    ax.set_yscale("log")
    ax.set_title(f"Top 5 AI-Evolved Equity Curves ({cfg.timeframe}, Futures v2, Log Scale)")
    ax.set_ylabel("Equity (USD, log)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_improvement_delta(
    ai_ranked: List[Dict[str, Any]],
    base_by_name: Dict[str, Dict[str, Any]],
    out_path: str,
) -> None:
    names = [r["strategy_name"].split("_")[0] for r in ai_ranked]
    wr_d = [r["metrics"]["win_rate_pct"] - base_by_name[r["strategy_name"]]["metrics"]["win_rate_pct"] for r in ai_ranked]
    rr_d = [r["metrics"]["realized_rr"] - base_by_name[r["strategy_name"]]["metrics"]["realized_rr"] for r in ai_ranked]
    y_pos = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 7), dpi=130)
    c1 = ["seagreen" if v >= 0 else "indianred" for v in wr_d]
    c2 = ["steelblue" if v >= 0 else "darkorange" for v in rr_d]

    ax1.barh(y_pos, wr_d, color=c1)
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_title("Win Rate Delta (AI - Baseline, %)")
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(y_pos, rr_d, color=c2)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_title("Realized R:R Delta (AI - Baseline)")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_monthly_heatmap(champion: Dict[str, Any], out_path: str) -> None:
    mpnl = champion["monthly_pnl"]
    if not mpnl:
        fig, ax = plt.subplots(figsize=(8, 3), dpi=120)
        ax.text(0.5, 0.5, "No closed trades", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path)
        plt.close(fig)
        return

    rows = []
    for ym, val in mpnl.items():
        y, m = ym.split("-")
        rows.append((int(y), int(m), float(val)))
    years = sorted(set(r[0] for r in rows))
    mat = np.full((len(years), 12), np.nan, dtype=np.float64)
    y_map = {y: i for i, y in enumerate(years)}
    for y, m, v in rows:
        mat[y_map[y], m - 1] = v

    vmax = max(1.0, float(np.nanmax(np.abs(mat))))
    fig, ax = plt.subplots(figsize=(12, max(3.5, 0.65 * len(years) + 1.5)), dpi=130)
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels([f"{m:02d}" for m in range(1, 13)])
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([str(y) for y in years])
    for i in range(len(years)):
        for j in range(12):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.1f}", ha="center", va="center", fontsize=7, color="black")
    fig.colorbar(im, ax=ax, label="Monthly Net PnL (USD)")
    ax.set_title(f"Monthly Net PnL Heatmap — {champion['strategy_name']}")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_monte_carlo(champion: Dict[str, Any], mc: Dict[str, Any], cfg: BotConfig, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5), dpi=130)
    for path in mc.get("sample_paths", []):
        ax.plot(path, color="steelblue", alpha=0.22, linewidth=0.9)
    ax.axhline(cfg.bust_threshold, color="crimson", linestyle="--", linewidth=1.2, label=f"Bust (${cfg.bust_threshold:.0f})")
    ax.axhline(cfg.initial_capital, color="gray", linestyle=":", linewidth=1.0, label=f"Start (${cfg.initial_capital:.0f})")
    ax.set_yscale("log")
    ax.set_title(
        f"Monte Carlo Stress Test ({mc['runs']} runs) — {champion['strategy_name']} | "
        f"Bust={mc['bust_prob_pct']:.1f}% | Median=${mc['median_final']:.2f}"
    )
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Equity (USD, log)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _weight_effect(w: float) -> str:
    if w >= 0.05:
        return "🟢 مقدار بالاتر → افزایش امتیاز ورود"
    if w <= -0.05:
        return "🔴 مقدار بالاتر → کاهش ریسک / وتو"
    return "⚪ خنثی / اثر ناچیز"


def _fmt_json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def generate_all_reports(
    cfg: BotConfig,
    timestamps: pd.DatetimeIndex,
    data_audit: Dict[str, Any],
    canary: Dict[str, Any],
    ai_ranked: List[Dict[str, Any]],
    base_by_name: Dict[str, Dict[str, Any]],
    champion: Dict[str, Any],
    mc_results: Dict[str, Dict[str, Any]],
    hive_mind: Dict[str, Any],
    elapsed_sec: float,
) -> str:
    os.makedirs(cfg.report_dir, exist_ok=True)

    # 1. Comparison CSV
    comp_rows = []
    for rank, r in enumerate(ai_ranked, start=1):
        b = base_by_name[r["strategy_name"]]
        m, bm, om = r["metrics"], b["metrics"], r["oos_metrics"]
        comp_rows.append(
            {
                "rank": rank,
                "strategy": r["strategy_name"],
                "family": r["family"],
                "base_equity": bm["final_equity"],
                "ai_equity": m["final_equity"],
                "base_wr_pct": bm["win_rate_pct"],
                "ai_wr_pct": m["win_rate_pct"],
                "ai_ns_wr_pct": m["non_scratch_wr_pct"],
                "scratch_trades": m["scratch_trades"],
                "base_rr": bm["realized_rr"],
                "ai_rr": m["realized_rr"],
                "trades_per_month": m["trades_per_month"],
                "pf": m["profit_factor"],
                "expectancy_r": m["expectancy_r"],
                "t_stat": m["t_stat"],
                "max_dd_pct": m["max_dd_pct"],
                "oos_equity": om["final_equity"],
                "oos_return_pct": om["return_pct"],
                "oos_pf": om["profit_factor"],
                "oos_expectancy_r": om["expectancy_r"],
                "oos_trades": om["trades"],
                "long_pnl": m["long_pnl"],
                "short_pnl": m["short_pnl"],
                "total_fees": m["total_fees"],
                "total_funding": m["total_funding"],
                "avg_monthly_pnl": r["avg_monthly_pnl"],
                "best_month_pnl": r["best_month_pnl"],
                "months_ge_target": r["months_ge_target"],
                "busted": r["busted"],
                "bust_date": r["bust_date"],
                "cost_vetos": r["cost_veto_count"],
                "min_notional_skips": r["min_notional_skips"],
            }
        )
    pd.DataFrame(comp_rows).to_csv(os.path.join(cfg.report_dir, "comparison_table.csv"), index=False)

    # 2. Learned Knowledge Base JSON
    kb = {
        "meta": {
            "date_range": f"{timestamps[0].strftime('%Y-%m-%d')} -> {timestamps[-1].strftime('%Y-%m-%d')}",
            "timeframe": cfg.timeframe,
            "oos_start_date": champion["oos_start_date"],
            "initial_capital": cfg.initial_capital,
            "bust_threshold": cfg.bust_threshold,
            "elapsed_sec": elapsed_sec,
            "data_audit": data_audit,
        },
        "canary": canary,
        "champion": champion["strategy_name"],
        "hive_mind": hive_mind,
        "strategies": {
            r["strategy_name"]: {
                "family": r["family"],
                "metrics": r["metrics"],
                "is_metrics": r["is_metrics"],
                "oos_metrics": r["oos_metrics"],
                "busted": r["busted"],
                "bust_date": r["bust_date"],
                "ai_state": r["ai_state"],
                "evolution_log": r["evolution_log"],
                "monte_carlo": {k: v for k, v in mc_results.get(r["strategy_name"], {}).items() if k != "sample_paths"},
            }
            for r in ai_ranked
        },
    }
    with open(os.path.join(cfg.report_dir, "learned_knowledge_base.json"), "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2, ensure_ascii=False, default=_fmt_json_safe)

    # 3. Charts
    _plot_equity_curves(timestamps, ai_ranked, cfg, os.path.join(cfg.report_dir, "equity_curves.png"))
    _plot_improvement_delta(ai_ranked, base_by_name, os.path.join(cfg.report_dir, "ai_improvement_delta.png"))
    _plot_monthly_heatmap(champion, os.path.join(cfg.report_dir, "monthly_heatmap.png"))
    _plot_monte_carlo(champion, mc_results.get(champion["strategy_name"], {}), cfg, os.path.join(cfg.report_dir, "monte_carlo.png"))

    # 4. Persian Markdown Report
    n_strat = len(ai_ranked)
    eq_imp = sum(1 for r in ai_ranked if r["metrics"]["final_equity"] > base_by_name[r["strategy_name"]]["metrics"]["final_equity"])
    wr_imp = sum(1 for r in ai_ranked if r["metrics"]["win_rate_pct"] > base_by_name[r["strategy_name"]]["metrics"]["win_rate_pct"])
    rr_imp = sum(1 for r in ai_ranked if r["metrics"]["realized_rr"] > base_by_name[r["strategy_name"]]["metrics"]["realized_rr"])
    base_busts = sum(1 for r in ai_ranked if base_by_name[r["strategy_name"]]["busted"])
    ai_busts = sum(1 for r in ai_ranked if r["busted"])
    hit_target = sum(1 for r in ai_ranked if r["months_ge_target"] > 0)
    profitable_ai = sum(1 for r in ai_ranked if r["metrics"]["final_equity"] > cfg.initial_capital)
    profitable_oos = sum(1 for r in ai_ranked if r["oos_metrics"]["return_pct"] > 0)

    cm = champion["metrics"]
    cis = champion["is_metrics"]
    coos = champion["oos_metrics"]
    cst = champion["ai_state"]
    cbrain = champion["brain"]

    feat_desc = {
        "bias": "عرض از مبدأ (امید ریاضی پایه R)",
        "rsi_norm": "مومنتوم RSI هم‌جهت معامله",
        "adx_norm": "قدرت روند ADX14",
        "atr_rank_norm": "رتبه نوسان بازار (ATR%)",
        "vol_z": "انحراف معیار حجم (Vol Z-score)",
        "trend_align": "هم‌جهتی با EMA50/EMA200",
        "htf_align": "هم‌جهتی با SuperTrend تایم‌فریم بالاتر",
        "btc_align": "هم‌جهتی با روند بیت‌کوین",
        "dist_ema": "فاصله قیمت از EMA50 بر حسب ATR",
        "wick_adv_norm": "شدوی خلاف جهت معامله",
        "funding_contrarian": "فاندینگ معکوس (تراکم جمعیت خلاف جهت ما)",
        "basis_contrarian": "پریمیوم/بیسیس معکوس فیوچرز",
        "fng_contrarian": "ترس و طمع معکوس (تاخیر +۱ روز)",
        "news_align": "احساسات اخبار لحظه‌ای (از CSV)",
    }

    lines: List[str] = [
        f"# گزارش جامع آزمایشگاه تکامل هوش مصنوعی معاملاتی v2 ({' / '.join(s.replace('USDT','') for s in cfg.symbols)})",
        "",
        f"- **بازه داده:** `{timestamps[0].strftime('%Y-%m-%d')} -> {timestamps[-1].strftime('%Y-%m-%d')}` | **تایم‌فریم:** `{cfg.timeframe}` | **شروع بخش تست قفل‌شده (OOS):** `{champion['oos_start_date']}` ({int(cfg.oos_split_ratio*100)}% پایانی)",
        f"- **منابع OHLCV:** `{json.dumps(data_audit['ohlcv_sources'], ensure_ascii=False)}`",
        f"- **فاندینگ تاریخی واقعی:** `{json.dumps(data_audit['funding'], ensure_ascii=False)}`",
        f"- **بیسیس/پریمیوم فیوچرز:** `{json.dumps(data_audit['basis'], ensure_ascii=False)}`",
        f"- **شاخص ترس و طمع:** `{data_audit['fng']}` | **ردیف‌های اخبار CSV:** `{json.dumps(data_audit['news_rows'], ensure_ascii=False)}`",
        f"- **سرمایه اولیه:** `${cfg.initial_capital:.2f}` | **آستانه باست:** `${cfg.bust_threshold:.2f}` | **حداکثر اهرم:** `{cfg.max_leverage}x` | **کارمزد/اسلیپیج:** `{cfg.fee_rate*100:.3f}%` / `{cfg.slippage_rate*100:.3f}%` هر طرف",
        f"- **گاردهای مدیریت سرمایه:** حد ضرر روزانه `{cfg.max_daily_loss_pct*100:.1f}%` | سقف نسبت هزینه به استاپ `{cfg.max_cost_to_sl_ratio*100:.0f}%` | ضریب ریسک هم‌جهت `{cfg.same_dir_risk_mult}` | **زمان اجرا:** `{elapsed_sec}` ثانیه",
        "",
        "## ۱. اثبات ریاضی عدم نگاه به آینده (Zero-Lookahead Canary Test)",
        "",
        f"- **وضعیت:** {'✅ PASS - بدون کوچک‌ترین نشت آینده' if canary['passed'] else '❌ FAIL - ' + str(canary['mismatches'])}",
        f"- **تاریخ برش تست (Cutoff):** `{canary['cutoff_utc']}`",
        f"- **کانال‌های دستکاری‌شده پس از Cutoff:** `{', '.join(canary['perturbed_channels'])}`",
        f"- **استراتژی‌های تست‌شده:** `{', '.join(canary['tested_strategies'])}`",
        "",
        "## ۲. خلاصه تاثیر هسته یادگیری دوجهته AI (Long / Short مجزا) vs نسخه ثابت",
        "",
        f"- بهبود سرمایه نهایی نسبت به نسخه ثابت: **{eq_imp} از {n_strat}**",
        f"- بهبود وین‌ریت نسبت به نسخه ثابت: **{wr_imp} از {n_strat}**",
        f"- بهبود ریسک به ریوارد واقعی نسبت به نسخه ثابت: **{rr_imp} از {n_strat}**",
        f"- کاهش باست شدن: نسخه ثابت **{base_busts}** باست vs نسخه AI **{ai_busts}** باست",
        f"- استراتژی‌های سودده کل دوره (بالای `${cfg.initial_capital:.0f}`): **{profitable_ai} از {n_strat}** | سودده در فاز قفل‌شده OOS: **{profitable_oos} از {n_strat}**",
        f"- تعداد استراتژی‌های دارای حداقل یک ماه سود ≥ `${cfg.target_monthly_profit:.0f}`: **{hit_target} از {n_strat}**",
        "",
        "## ۳. جدول رده‌بندی کامل ۲۰ استراتژی (Full Period + Out-of-Sample)",
        "",
        "| رتبه | استراتژی | خانواده | ثابت ($) | AI ($) | وین‌ریت ثابت/AI | R:R ثابت/AI | PF | Exp R | t-stat | MaxDD% | OOS بازده% | OOS Exp R | وضعیت |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for rank, r in enumerate(ai_ranked, start=1):
        b = base_by_name[r["strategy_name"]]
        m, bm, om = r["metrics"], b["metrics"], r["oos_metrics"]
        st_lbl = f"💀 باست ({r['bust_date']})" if r["busted"] else "✅ زنده"
        lines.append(
            f"| {rank} | `{r['strategy_name']}` | {r['family']} | ${bm['final_equity']:.2f} | **${m['final_equity']:.2f}** | "
            f"{bm['win_rate_pct']:.1f}% / **{m['win_rate_pct']:.1f}%** | {bm['realized_rr']:.2f} / **{m['realized_rr']:.2f}** | "
            f"{m['profit_factor']:.2f} | {m['expectancy_r']:+.3f} | {m['t_stat']:.2f} | {m['max_dd_pct']:.1f}% | "
            f"{om['return_pct']:+.1f}% | {om['expectancy_r']:+.3f} | {st_lbl} |"
        )

    lines += [
        "",
        "## ۴. کارت دستورالعمل استراتژی قهرمان",
        "",
        f"قهرمان فعلی: **`{champion['strategy_name']}`** (خانواده: `{champion['family']}`)",
        "",
        f"- **کل دوره:** اکوییتی **${cm['final_equity']:.2f}** | بازده `{cm['return_pct']:+.1f}%` | وین‌ریت خام `{cm['win_rate_pct']:.1f}%` (غیرسر‌به‌سر: `{cm['non_scratch_wr_pct']:.1f}%`، سر‌به‌سر: `{cm['scratch_trades']}`) | R:R واقعی **`{cm['realized_rr']:.2f}`** | PF **`{cm['profit_factor']:.2f}`** | امید ریاضی **`{cm['expectancy_r']:+.3f}R`** | t-stat **`{cm['t_stat']:.2f}`**",
        f"- **بخش یادگیری (In-Sample):** بازده `{cis['return_pct']:+.1f}%` | PF `{cis['profit_factor']:.2f}` | `{cis['trades']}` معامله | امید ریاضی `{cis['expectancy_r']:+.3f}R`",
        f"- **بخش قفل‌شده (Out-of-Sample):** بازده `{coos['return_pct']:+.1f}%` | PF `{coos['profit_factor']:.2f}` | `{coos['trades']}` معامله | امید ریاضی `{coos['expectancy_r']:+.3f}R`",
        f"- **هزینه‌ها و گاردها:** کارمزد `${cm['total_fees']:.2f}` | فاندینگ خالص `${cm['total_funding']:+.2f}` (منفی = دریافت سود فاندینگ) | رد به‌دلیل هزینه بالا: `{champion['cost_veto_count']}` | رد حداقل سفارش: `{champion['min_notional_skips']}` | توقف مدار‌شکن روزانه: `{champion['daily_halt_skips']}` | وتوی AI (IS/OOS): `{cst['veto_count']}` / `{cst['oos_veto_count']}`",
        "",
        "### الف) پارامترهای نهایی مجزا برای Long و Short",
        "",
        "| جهت | SL (×ATR) | TP (R) | BE Trigger (R) | Trail Start (R) | Trail (×ATR) | Risk% | Min ADX | BTC Filter | PnL ($) | معاملات |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        f"| **LONG** | {cst['long']['sl_atr_mult']} | {cst['long']['tp_rr']} | {cst['long']['be_trigger_r']} | {cst['long']['trail_start_r']} | {cst['long']['trail_atr_mult']} | {cst['long']['risk_pct']*100:.2f}% | {cst['long']['min_adx']} | {'فعال' if cst['long']['block_counter_btc'] else 'غیرفعال'} | ${cm['long_pnl']:+.2f} | {cm['long_trades']} |",
        f"| **SHORT** | {cst['short']['sl_atr_mult']} | {cst['short']['tp_rr']} | {cst['short']['be_trigger_r']} | {cst['short']['trail_start_r']} | {cst['short']['trail_atr_mult']} | {cst['short']['risk_pct']*100:.2f}% | {cst['short']['min_adx']} | {'فعال' if cst['short']['block_counter_btc'] else 'غیرفعال'} | ${cm['short_pnl']:+.2f} | {cm['short_trades']} |",
        "",
        "### ب) رژیم‌های مسدودشده توسط AI (جدا برای Long/Short)",
        "",
    ]

    if cst["blocked_regimes"]:
        for br in cst["blocked_regimes"]:
            lines.append(f"- ⛔ `{br['side']} | {br['regime']}` — تعداد: `{br['trades']}` | EWMA-R: `{br['ewma_r']:+.3f}R`")
    else:
        lines.append("- هیچ رژیمی به آستانه مسدودیت نرسیده است.")

    lines += [
        "",
        f"### پ) وزن‌های نهایی مدل آنلاین RLS (۱۴ ویژگی — آپدیت Long: `{cst['rls_updates_long']}` | Short: `{cst['rls_updates_short']}`)",
        "",
        "| ویژگی | توضیح | وزن LONG | اثر LONG | وزن SHORT | اثر SHORT |",
        "|---|---|---:|---|---:|---|",
    ]
    for fn in FEATURE_NAMES:
        wl = cst["rls_weights_long"][fn]
        ws = cst["rls_weights_short"][fn]
        lines.append(f"| `{fn}` | {feat_desc[fn]} | `{wl:+.5f}` | {_weight_effect(wl)} | `{ws:+.5f}` | {_weight_effect(ws)} |")

    lines += [
        "",
        "### ت) لاگ تکامل دوره‌ای AI روی قهرمان",
        "",
        "| ماه | جهت | اکوییتی ($) | تعداد | وین‌ریت | میانگین R | ریشه اشتباه | تغییرات |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for ev in champion["evolution_log"][-15:]:
        lines.append(
            f"| {ev['month']} | {ev['side']} | ${ev['equity']:.2f} | {ev['trades']} | {ev['win_rate']:.1f}% | {ev['avg_r']:+.3f} | `{ev['top_mistake']}` | {' ؛ '.join(ev['changes'])} |"
        )

    lines += [
        "",
        "## ۵. تست استرس مونت‌کارلو (روی ۵ استراتژی برتر)",
        "",
        "| استراتژی | احتمال باست | میانه نهایی ($) | صدک ۵٪ | صدک ۹۵٪ | میانه MaxDD% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for res in ai_ranked[:5]:
        mc = mc_results[res["strategy_name"]]
        lines.append(
            f"| `{res['strategy_name']}` | **{mc['bust_prob_pct']:.1f}%** | ${mc['median_final']:.2f} | ${mc['p5_final']:.2f} | ${mc['p95_final']:.2f} | {mc['median_max_dd_pct']:.1f}% |"
        )

    lines += [
        "",
        "## ۶. حافظه جمعی (Hive-Mind) — کل ۲۰ استراتژی",
        "",
        f"- **معاملات سر‌به‌سر (Scratch BE):** `{hive_mind['scratch_be_exits']}` (از محاسبه کول‌داون و نرخ ضرر ساعت‌ها جدا شده‌اند)",
        "",
        "### رایج‌ترین علل ضرر واقعی",
    ]
    for cause, cnt in hive_mind["top_mistake_causes"]:
        lines.append(f"- **`{cause}`**: {cnt:,} معامله")

    lines += ["", "### عملکرد LONG vs SHORT"]
    for sk, sd in hive_mind["side_breakdown"].items():
        lines.append(f"- **`{sk}`**: {sd['trades']:,} معامله | وین‌ریت {sd['win_rate_pct']:.1f}% | میانگین {sd['avg_r']:+.3f}R | مجموع PnL: `${sd['total_pnl']:+.2f}`")

    lines += ["", "### عملکرد بر اساس ارز"]
    for sym, cd in hive_mind["coin_breakdown"].items():
        lines.append(f"- **`{sym}`**: {cd['trades']:,} معامله | وین‌ریت {cd['win_rate_pct']:.1f}% | مجموع PnL: `${cd['total_pnl']:+.2f}`")

    lines += ["", "### بدترین ساعات UTC"]
    for wh in hive_mind["worst_utc_hours"]:
        lines.append(f"- ساعت **{wh['hour_utc']:02d}:00 UTC**: نرخ ضرر **{wh['loss_rate_pct']:.1f}%** ({wh['trades']} معامله)")

    lines += ["", "### امید ریاضی رژیم‌ها (تفکیک Long/Short)"]
    for rg in hive_mind["regime_expectancy"]:
        lines.append(f"- **`{rg['regime']}`**: میانگین **{rg['avg_r']:+.3f}R** ({rg['trades']:,} معامله)")

    lines += [
        "",
        "## ۷. نمودارها و فایل‌های تولیدشده",
        "- `equity_curves.png` | `ai_improvement_delta.png` | `monthly_heatmap.png` | `monte_carlo.png`",
        "- `comparison_table.csv` | `learned_knowledge_base.json` | `report_fa.md`",
    ]

    report_path = os.path.join(cfg.report_dir, "report_fa.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return report_path
