import json
import os
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _short_name(name: str) -> str:
    return name.split("_")[0]


def _plot_equity_curves(
    top_ai: List[Dict[str, Any]], initial_capital: float, bust_threshold: float, out_path: str
) -> None:
    plt.figure(figsize=(12, 6.2))
    for res in top_ai[:6]:
        dates = pd.to_datetime(res["daily_dates"])
        eq = np.maximum(np.array(res["daily_equity"], dtype=np.float64), 1.0)
        plt.plot(dates, eq, linewidth=1.7, label=f"{res['strategy']} (${res['metrics']['final_equity']:,.1f})")
    plt.axhline(initial_capital, color="gray", linestyle="--", linewidth=1.0, label=f"Start (${initial_capital:.0f})")
    plt.axhline(bust_threshold, color="red", linestyle=":", linewidth=1.2, label=f"Bust (${bust_threshold:.0f})")
    plt.yscale("log")
    plt.title("Top AI-Evolved Strategies - Log Equity Curves (BTC + ETH + SOL)")
    plt.xlabel("Date (UTC)")
    plt.ylabel("Equity (USD, log scale)")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_ai_delta(rows: List[Dict[str, Any]], out_path: str) -> None:
    names = [_short_name(r["strategy"]) for r in rows]
    wr_delta = [r["ai_win_rate"] - r["base_win_rate"] for r in rows]
    rr_delta = [r["ai_rr"] - r["base_rr"] for r in rows]

    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    colors_wr = ["#2ca02c" if v >= 0 else "#d62728" for v in wr_delta]
    axes[0].bar(x, wr_delta, color=colors_wr, alpha=0.88)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Win Rate Delta (%)")
    axes[0].set_title("AI Learning Impact: AI-Evolved minus Frozen Baseline (20 Strategies)")
    axes[0].grid(axis="y", alpha=0.25)

    colors_rr = ["#1f77b4" if v >= 0 else "#ff7f0e" for v in rr_delta]
    axes[1].bar(x, rr_delta, color=colors_rr, alpha=0.88)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Realized R:R Delta")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=0, fontsize=9)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_monthly_heatmap(champion: Dict[str, Any], out_path: str) -> None:
    mp = champion["monthly_pnl"]
    if not mp:
        return
    years = sorted({int(k[:4]) for k in mp.keys()})
    mat = np.full((len(years), 12), np.nan)
    for k, v in mp.items():
        y = int(k[:4])
        m = int(k[5:7]) - 1
        mat[years.index(y), m] = v

    fig, ax = plt.subplots(figsize=(12, max(3.6, 0.85 * len(years) + 1.5)))
    vmax = max(abs(np.nanmin(mat)), abs(np.nanmax(mat)), 10.0)
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(12))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([str(y) for y in years])
    ax.set_title(f"Champion Monthly PnL ($): {champion['strategy']} (AI-Evolved)")

    for i in range(len(years)):
        for j in range(12):
            val = mat[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"${val:,.0f}", ha="center", va="center", fontsize=8, color="black")

    plt.colorbar(im, ax=ax, label="Monthly Net PnL (USD)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_monte_carlo(mc: Dict[str, Any], strategy_name: str, bust_threshold: float, out_path: str) -> None:
    paths = mc.get("paths_sample", [])
    if not paths:
        return
    plt.figure(figsize=(10, 5.2))
    for p in paths:
        arr = np.maximum(np.array(p, dtype=np.float64), 1.0)
        plt.plot(arr, alpha=0.22, linewidth=0.9, color="#1f77b4")
    plt.axhline(bust_threshold, color="red", linestyle="--", linewidth=1.2, label=f"Bust (${bust_threshold:.0f})")
    plt.yscale("log")
    plt.title(
        f"Monte Carlo Stress Test ({mc['runs']} Runs) - {strategy_name} | "
        f"Bust Prob: {mc['bust_prob_pct']}%"
    )
    plt.xlabel("Trade Sequence #")
    plt.ylabel("Equity (USD, log scale)")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def generate_reports(
    report_dir: str,
    cfg: Any,
    data_sources: Dict[str, str],
    date_range: str,
    canary: Dict[str, Any],
    base_results: List[Dict[str, Any]],
    ai_results: List[Dict[str, Any]],
    mc_results: Dict[str, Dict[str, Any]],
    hive_mind: Dict[str, Any],
    elapsed_sec: float,
) -> str:
    os.makedirs(report_dir, exist_ok=True)
    base_map = {r["strategy"]: r for r in base_results}

    # Build comparison table rows sorted by AI final equity & expectancy
    rows = []
    for ar in ai_results:
        br = base_map[ar["strategy"]]
        am, bm = ar["metrics"], br["metrics"]
        rows.append(
            {
                "strategy": ar["strategy"],
                "family": ar["family"],
                "base_equity": bm["final_equity"],
                "ai_equity": am["final_equity"],
                "equity_delta": round(am["final_equity"] - bm["final_equity"], 2),
                "base_win_rate": bm["win_rate_pct"],
                "ai_win_rate": am["win_rate_pct"],
                "base_rr": bm["realized_rr"],
                "ai_rr": am["realized_rr"],
                "base_trades_mo": bm["trades_per_month"],
                "ai_trades_mo": am["trades_per_month"],
                "ai_pf": am["profit_factor"],
                "ai_exp_r": am["expectancy_r"],
                "ai_max_dd": am["max_dd_pct"],
                "ai_sharpe": am["sharpe"],
                "ai_t_stat": am["t_stat"],
                "ai_avg_monthly": am["avg_monthly_pnl"],
                "ai_best_monthly": am["best_monthly_pnl"],
                "ai_months_1000": am["months_over_1000"],
                "base_busted": bm["busted"],
                "ai_busted": am["busted"],
                "ai_bust_date": ar["bust_date"],
                "vetoes": ar["veto_count"],
                "evolutions": len(ar["evolution_log"]),
            }
        )

    rows.sort(key=lambda r: (not r["ai_busted"], r["ai_equity"], r["ai_exp_r"]), reverse=True)
    pd.DataFrame(rows).to_csv(os.path.join(report_dir, "comparison_table.csv"), index=False)

    # Sort AI results matching leaderboard
    order_map = {r["strategy"]: i for i, r in enumerate(rows)}
    ai_sorted = sorted(ai_results, key=lambda x: order_map[x["strategy"]])
    champion = ai_sorted[0]

    # Save JSON learned knowledge base
    kb = {
        "generated_range": date_range,
        "canary_test": canary,
        "hive_mind": hive_mind,
        "strategies": {
            r["strategy"]: {
                "metrics": r["metrics"],
                "final_params": r["final_params"],
                "cause_counts": r["cause_counts"],
                "evolution_log": r["evolution_log"][-15:],
                "llm_notes": r["llm_notes"][-10:],
            }
            for r in ai_sorted
        },
    }
    with open(os.path.join(report_dir, "learned_knowledge_base.json"), "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2, ensure_ascii=False)

    # Generate charts (English labels for crisp rendering on Ubuntu runners)
    _plot_equity_curves(
        ai_sorted, cfg.initial_capital, cfg.bust_threshold, os.path.join(report_dir, "equity_curves.png")
    )
    _plot_ai_delta(rows, os.path.join(report_dir, "ai_improvement_delta.png"))
    _plot_monthly_heatmap(champion, os.path.join(report_dir, "monthly_heatmap.png"))
    if champion["strategy"] in mc_results:
        _plot_monte_carlo(
            mc_results[champion["strategy"]],
            champion["strategy"],
            cfg.bust_threshold,
            os.path.join(report_dir, "monte_carlo.png"),
        )

    # Summary stats of AI impact across all 20 strategies
    ai_beats_eq = sum(1 for r in rows if r["ai_equity"] > r["base_equity"])
    ai_beats_wr = sum(1 for r in rows if r["ai_win_rate"] > r["base_win_rate"])
    ai_beats_rr = sum(1 for r in rows if r["ai_rr"] > r["base_rr"])
    base_busts = sum(1 for r in rows if r["base_busted"])
    ai_busts = sum(1 for r in rows if r["ai_busted"])
    any_1000 = sum(1 for r in rows if r["ai_months_1000"] > 0)

    # Build comprehensive Persian Markdown report
    lines = [
        "# گزارش جامع آزمایشگاه تکامل هوش مصنوعی معاملاتی (BTC / ETH / SOL)",
        "",
        f"- **بازه داده:** `{date_range}` | **تایم‌فریم:** `{cfg.timeframe}`",
        f"- **منابع داده:** `{json.dumps(data_sources, ensure_ascii=False)}`",
        f"- **سرمایه اولیه هر استراتژی:** `${cfg.initial_capital:.2f}` | **آستانه باست (ورشکستگی):** `${cfg.bust_threshold:.2f}`",
        f"- **هزینه‌های واقعی لحاظ‌شده:** کارمزد `{cfg.fee_rate*100:.3f}%` هر طرف + اسلیپیج `{cfg.slippage_rate*100:.3f}%` هر طرف + فاندینگ‌ریت `{cfg.funding_rate_8h*100:.3f}%` هر ۸ ساعت",
        f"- **حداکثر اهرم:** `{cfg.max_leverage}x` | **زمان اجرا:** `{elapsed_sec:.1f}` ثانیه",
        "",
        "## ۱. اثبات ریاضی عدم نگاه به آینده (Zero-Lookahead Canary Test)",
        "",
        f"- **وضعیت:** {'✅ PASS - بدون کوچک‌ترین نشت آینده' if canary['passed'] else '❌ FAIL'}",
        f"- **تاریخ برش تست (Cutoff):** `{canary['cutoff_date']}` (تمام کندل‌های پس از این تاریخ با شوک تصادفی دستکاری شدند و نتایج قبل از آن کاملاً یکسان ماندند)",
        f"- **استراتژی‌های تست‌شده:** `{', '.join(canary['tested_strategies'])}`",
        "",
        "## ۲. خلاصه تاثیر هسته یادگیری AI در مقایسه با نسخه ثابت (Baseline)",
        "",
        f"- بهبود سرمایه نهایی نسبت به نسخه ثابت: **{ai_beats_eq} از ۲۰ استراتژی**",
        f"- بهبود وین‌ریت نسبت به نسخه ثابت: **{ai_beats_wr} از ۲۰ استراتژی**",
        f"- بهبود ریسک به ریوارد واقعی نسبت به نسخه ثابت: **{ai_beats_rr} از ۲۰ استراتژی**",
        f"- کاهش باست شدن (رسیدن به ۱۰ دلار): نسخه ثابت **{base_busts}** باست vs نسخه AI **{ai_busts}** باست",
        f"- تعداد استراتژی‌هایی که در حداقل یک ماه به سود دلاری بالای ۱۰۰۰ دلار رسیدند: **{any_1000} از ۲۰**",
        "",
        "## ۳. جدول رده‌بندی و مقایسه کامل ۲۰ استراتژی (Baseline vs AI-Evolved)",
        "",
        "| رتبه | استراتژی | خانواده | اکوییتی ثابت ($) | اکوییتی AI ($) | وین‌ریت ثابت/AI | R:R ثابت/AI | معامله/ماه | PF | MaxDD% | میانگین سود ماهانه ($) | بهترین ماه ($) | ماه ≥ ۱۰۰۰$ | وضعیت |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for idx, r in enumerate(rows, 1):
        status = f"💀 باست ({r['ai_bust_date'][:10]})" if r["ai_busted"] else "✅ زنده"
        lines.append(
            f"| {idx} | `{r['strategy']}` | {r['family']} | ${r['base_equity']:,.2f} | **${r['ai_equity']:,.2f}** "
            f"| {r['base_win_rate']:.1f}% / **{r['ai_win_rate']:.1f}%** | {r['base_rr']:.2f} / **{r['ai_rr']:.2f}** "
            f"| {r['ai_trades_mo']:.1f} | {r['ai_pf']:.2f} | {r['ai_max_dd']:.1f}% | ${r['ai_avg_monthly']:,.2f} "
            f"| ${r['ai_best_monthly']:,.2f} | {r['ai_months_1000']} | {status} |"
        )

    lines += [
        "",
        "## ۴. بررسی استراتژی قهرمان و لاگ تکامل یادگیری",
        "",
        f"قهرمان فعلی: **`{champion['strategy']}`**",
        f"- سرمایه نهایی: **${champion['metrics']['final_equity']:,.2f}** (از ${cfg.initial_capital:.0f})",
        f"- وین‌ریت: **{champion['metrics']['win_rate_pct']}%** | R:R واقعی: **{champion['metrics']['realized_rr']}** | امید ریاضی: **{champion['metrics']['expectancy_r']}R**",
        f"- تعداد سیگنال‌های فیلترشده (وتوشده از روی تجربه ضررهای قبلی): **{champion['veto_count']}** (پروب تست مجدد: {champion['probe_count']})",
        f"- آماره معناداری t-stat: **{champion['metrics']['t_stat']}** (بالای 2.0 نشانه شانس کمتر است)",
        f"- پارامترهای نهایی یادگرفته‌شده: `{json.dumps(champion['final_params'], ensure_ascii=False)}`",
        "",
        "### نمونه تغییرات انجام‌شده توسط AI روی قهرمان (از اشتباه به اصلاح)",
        "",
    ]

    if champion["evolution_log"]:
        lines.append("| ماه | اکوییتی ($) | وین‌ریت (%) | میانگین R | ریشه اصلی اشتباه | تغییرات اعمال‌شده |")
        lines.append("|---|---:|---:|---:|---|---|")
        for ev in champion["evolution_log"][-12:]:
            ch = " ؛ ".join(ev["changes"])
            lines.append(
                f"| {ev['month']} | ${ev['equity']:,.2f} | {ev['win_rate']:.1f}% | {ev['avg_r']:.3f} | `{ev['top_mistake']}` | {ch} |"
            )
    else:
        lines.append("تغییر عمده‌ای در چک‌پوینت‌های ماهانه ثبت نشده است.")

    lines += [
        "",
        "## ۵. تست استرس مونت‌کارلو (۱۰۰۰ شبیه‌سازی روی ۵ استراتژی برتر)",
        "",
        "| استراتژی | احتمال باست ($10) | میانه سرمایه نهایی | صدک ۵٪ (بدبینانه) | صدک ۹۵٪ (خوش‌بینانه) | میانه MaxDD% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s_name, mc in mc_results.items():
        lines.append(
            f"| `{s_name}` | **{mc['bust_prob_pct']}%** | ${mc['median_final']:,.2f} | ${mc['p5_final']:,.2f} "
            f"| ${mc['p95_final']:,.2f} | {mc['median_max_dd_pct']:.1f}% |"
        )

    lines += [
        "",
        "## ۶. حافظه جمعی (Hive-Mind Playbook) - اشتباهات مشترک کل ۲۰ استراتژی",
        "",
        "### رایج‌ترین علل ضرر",
    ]
    for cause, cnt in hive_mind["top_mistake_causes"]:
        lines.append(f"- **`{cause}`**: {cnt:,} معامله ضررده")

    lines += ["", "### بدترین ساعات معاملاتی (UTC)"]
    for h in hive_mind["worst_utc_hours"]:
        lines.append(f"- ساعت **{h['hour_utc']:02d}:00 UTC**: نرخ ضرر **{h['loss_rate_pct']}%** ({h['trades']:,} معامله)")

    lines += ["", "### عملکرد بر اساس رژیم بازار"]
    for rg in hive_mind["regime_expectancy"]:
        lines.append(f"- **`{rg['regime']}`**: میانگین **{rg['avg_r']}R** ({rg['trades']:,} معامله)")

    lines += ["", "### عملکرد بر اساس ارز (مجموع ۲۰ استراتژی AI)"]
    for sym, st in hive_mind["coin_breakdown"].items():
        lines.append(
            f"- **`{sym}`**: {st['trades']:,} معامله | وین‌ریت {st['win_rate_pct']}% | مجموع PnL: ${st['total_pnl']:,.2f}"
        )

    lines += [
        "",
        "## ۷. ارزیابی واقع‌بینانه هدف سود بالای ۱۰۰۰ دلار در ماه از سرمایه ۵۰ دلار",
        "",
        "> رسیدن مستقیم از ۵۰ دلار به ۱۰۰۰ دلار سود *ثابت ماهانه* یعنی ۲۰۰۰٪ بازده ماهانه که در دنیای واقعی بدون ریسک نابودی کامل ممکن نیست. "
        "هر عددی که در ستون «ماه ≥ ۱۰۰۰$» می‌بینید تنها در صورت **رشد مرکب پیوسته** سرمایه در طول زمان یا بازه‌های نوسانی بسیار شدید رخ داده است. "
        "قبل از استفاده واقعی، حتماً **احتمال باست مونت‌کارلو**، **t-stat بالای ۲.۰** و حداقل سفارش مجاز صرافی (Exchange Min Notional) را بررسی کنید.",
        "",
        "## ۸. نمودارهای خروجی تولیدشده",
        "- `equity_curves.png` — نمودار لگاریتمی رشد سرمایه استراتژی‌های برتر نسبت به خط باست ۱۰ دلار",
        "- `ai_improvement_delta.png` — میزان بهبود وین‌ریت و R:R پس از فعال‌سازی هسته هوش مصنوعی",
        "- `monthly_heatmap.png` — نقشه حرارتی سود/زیان ماهانه استراتژی قهرمان",
        "- `monte_carlo.png` — نمودار ۱۰۰۰ شبیه‌سازی تصادفی استرس تست قهرمان",
        "- `comparison_table.csv` و `learned_knowledge_base.json` — داده‌های کامل برای تحلیل بعدی",
    ]

    report_text = "\n".join(lines) + "\n"
    report_path = os.path.join(report_dir, "FINAL_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Publish directly to GitHub Actions Step Summary when running in CI
    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as sf:
            sf.write(report_text)

    return report_path
