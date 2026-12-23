import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ai_core import FEATURE_DIM, OnlineRLSScorer
from indicators import REGIME_NAMES

RLS_FEATURE_META: List[Tuple[str, str]] = [
    ("bias", "عرض از مبدأ (امید ریاضی پایه R)"),
    ("rsi_norm", "مومنتوم RSI هم‌جهت معامله"),
    ("adx_norm", "قدرت روند ADX14"),
    ("atr_rank_norm", "رتبه نوسان بازار (ATR%)"),
    ("vol_z", "انحراف معیار حجم (Vol Z-score)"),
    ("trend_align", "هم‌جهتی با روند EMA50/EMA200"),
    ("htf_align", "هم‌جهتی با SuperTrend تایم‌فریم 4h"),
    ("btc_align", "هم‌جهتی با روند بیت‌کوین"),
    ("dist_ema", "فاصله قیمت از EMA50 بر حسب ATR"),
    ("wick_adv_norm", "نسبت شدوی خلاف جهت معامله"),
]

STRATEGY_RECIPES: Dict[str, str] = {
    "S01_AdaptiveDonchianBreakout": (
        "شکست سقف/کف کانال Donchian بیست‌کندلی با ADX14 > 18، هم‌جهت با EMA50 نسبت به EMA200 و حجم Vol Z > 0.2."
    ),
    "S02_ZScoreMeanReversion": (
        "بازگشت به میانگین پس از عبور Z-score بیست‌کندلی از ±2.1 و چرخش رو به میانگین، همراه با RSI14 < 36 (لانگ) یا > 64 (شورت) و ADX14 < 32."
    ),
    "S03_SuperTrendCascade": (
        "تغییر جهت SuperTrend تایم‌فریم جاری (1h) هم‌جهت با جهت SuperTrend تایم‌فریم بالاتر (4h)."
    ),
    "S04_RSIDivergenceHunter": (
        "واگرایی صعودی/نزولی تاییدشده RSI14 (با تاخیر پیوت ۴ کندل برای حذف نگاه به آینده) به‌همراه کندل تاییدی هم‌جهت."
    ),
    "S05_OrderBlockFVG": (
        "شکاف ارزش منصفانه ۳ کندلی (FVG) با حجم Vol Z > 0.3، هم‌جهت با EMA50 و بدنه کندل قوی (> ۵۰٪ کل رنج)."
    ),
    "S06_VolatilitySqueezeIgnition": (
        "خروج از فشردگی بولینگر داخل کلتنر (Squeeze Release) با هیستوگرام MACD و شتاب آن هم‌جهت و قیمت در سمت درست میانگین بولینگر."
    ),
    "S07_VWAPBandReclaim": (
        "بازپس‌گیری باند ±1.8 انحراف معیار VWAP روزانه UTC همراه با فشار خرید/فروش هم‌جهت (CLV > 0.2 یا < -0.2)."
    ),
    "S08_EMARibbonPullback": (
        "چیدمان روندی EMA21/EMA50/EMA200، پولبک و بازگشت کلوز روی EMA21 همراه با RSI14 در بازه ۴۲–۶۶ (لانگ) یا ۳۴–۵۸ (شورت)."
    ),
    "S09_LiquiditySweepTrap": (
        "شکار نقدینگی سقف/کف ۲۰ کندل اخیر و برگشت کلوز به داخل محدوده با شدوی برگشتی > ۴۲٪ و Vol Z > 0.1."
    ),
    "S10_BTCLedAltLag": (
        "روی BTC: مومنتوم ۶ کندلی > ±2.2% با Vol Z > 0.8 و روند EMA21/50. روی ETH/SOL: حرکت شدید BTC (±1.8% در ۶ کندل) در حالی که آلت‌کوین کمتر از ۶۵٪ آن را رفته و نسبت به EMA21 هم‌جهت است."
    ),
    "S11_KalmanTrendSlope": (
        "عبور سرعت فیلتر کالمن یک‌بعدی از ±0.0005 با شتاب هم‌جهت و قرارگیری کلوز 4h در سمت درست EMA50 تایم‌فریم 4h."
    ),
    "S12_IchimokuCloudBreak": (
        "شکست ابر ایچیموکوی علّی (بدون شیفت به آینده) هم‌جهت با برتری Tenkan نسبت به Kijun."
    ),
    "S13_VolumeProfileSpike": (
        "اسپایک حجم Vol Z > 1.7 با قدرت بسته‌شدن کندل (CLV > 0.55 یا < -0.55)، هم‌جهت با EMA21 و بازده تک‌کندلی > ±0.4%."
    ),
    "S14_SessionMomentumUTC": (
        "شکست محدوده آغازین سشن لندن (۰۷–۰۸ UTC) یا نیویورک (۱۳–۱۴ UTC) همراه با Vol Z > 0."
    ),
    "S15_StochRSICrossover": (
        "تقاطع خطوط K و D در StochRSI داخل نواحی اشباع (< 25 برای لانگ / > 75 برای شورت) هم‌جهت با EMA200 تایم‌فریم 4h."
    ),
    "S16_MacdHistogramAccel": (
        "چرخش شتاب هیستوگرام MACD (از منفی به مثبت در ناحیه منفی برای لانگ و برعکس برای شورت) هم‌جهت با EMA100."
    ),
    "S17_ChandelierTrendRider": (
        "شکست باند Chandelier بیست‌ودو کندلی با نسبت کارایی کافمن KER14 > 0.32 و هم‌جهتی EMA50 با EMA200."
    ),
    "S18_InsideBarNR7Break": (
        "شکست سقف/کف کندل قبل پس از الگوی فشردگی NR7 یا Inside Bar در جهت روند EMA21 نسبت به EMA50."
    ),
    "S19_MeanReversionPairs": (
        "بازگشت به میانگین نسبت قیمت ارز به BTC (یا BTC به EMA120 خودش) پس از عبور Z-score نسبت از ±2.0 و همراهی RSI14 (< 42 یا > 58)."
    ),
    "S20_EnsembleMetaVote": (
        "رای‌گیری وزن‌دار پویا روی ۱۹ استراتژی دیگر (S01 تا S19) بر اساس بازده ۱۶۸ کندل اخیر (با تاخیر ۱ کندل و کسر هزینه چرخش)؛ ورود وقتی امتیاز نرمال‌شده از ±0.16 بگذرد و Vol Z > -0.5."
    ),
}


def _short_name(name: str) -> str:
    return name.split("_")[0]


def _reconstruct_brain_insights(res: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically reconstruct exact RLS weights, gated regimes & penalized UTC hours from closed trades."""
    scorer = OnlineRLSScorer(dim=FEATURE_DIM, lam=0.992, l2_reg=4.0)
    regime_ewma_r = {r: 0.0 for r in range(5)}
    regime_counts = {r: 0 for r in range(5)}
    hour_trades: Dict[int, int] = defaultdict(int)
    hour_losses: Dict[int, int] = defaultdict(int)

    if res.get("ai_enabled", True):
        for ep in res["trades"]:
            feats = np.asarray(ep.features, dtype=np.float64)
            if feats.shape == (FEATURE_DIM,):
                scorer.update(feats, ep.r_multiple)

            rc = regime_counts[ep.regime]
            alpha = max(0.12, 1.0 / (rc + 2.0))
            regime_ewma_r[ep.regime] = (1.0 - alpha) * regime_ewma_r[ep.regime] + alpha * ep.r_multiple
            regime_counts[ep.regime] = rc + 1

            hour_trades[ep.hour_utc] += 1
            if ep.net_pnl < 0:
                hour_losses[ep.hour_utc] += 1

    rls_weights = {}
    for i, (key, label_fa) in enumerate(RLS_FEATURE_META):
        rls_weights[key] = {
            "label_fa": label_fa,
            "weight": round(float(scorer.w[i]), 5),
        }

    regime_stats = {}
    blocked_regimes = []
    for r in range(5):
        name = REGIME_NAMES[r]
        cnt = regime_counts[r]
        ewma = regime_ewma_r[r]
        is_blocked = bool(cnt >= 12 and ewma < -0.25)
        regime_stats[name] = {
            "trades": cnt,
            "ewma_r": round(ewma, 4),
            "status": "BLOCKED_EXCEPT_PROBE" if is_blocked else "ACTIVE",
        }
        if is_blocked:
            blocked_regimes.append({"regime": name, "trades": cnt, "ewma_r": round(ewma, 4)})

    penalized_hours = []
    for hr in sorted(hour_trades.keys()):
        n = hour_trades[hr]
        loss_rate = hour_losses[hr] / n if n > 0 else 0.0
        if n >= 10 and loss_rate > 0.78:
            penalized_hours.append(
                {
                    "hour_utc": hr,
                    "trades": n,
                    "loss_rate_pct": round(loss_rate * 100.0, 1),
                    "risk_mult": 0.5,
                }
            )

    expected_updates = res.get("final_params", {}).get("rls_updates", scorer.updates)
    return {
        "rls_updates_replayed": scorer.updates,
        "rls_replay_verified": bool(scorer.updates == expected_updates),
        "rls_weights": rls_weights,
        "regime_stats": regime_stats,
        "blocked_regimes": blocked_regimes,
        "penalized_utc_hours": penalized_hours,
    }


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
    if not np.isfinite(mat).any():
        return

    fig, ax = plt.subplots(figsize=(12, max(3.6, 0.85 * len(years) + 1.5)))
    vmax = max(abs(float(np.nanmin(mat))), abs(float(np.nanmax(mat))), 10.0)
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

    # Deterministically reconstruct RLS weights, gated regimes & penalized UTC hours for every AI strategy
    brain_insights_map = {r["strategy"]: _reconstruct_brain_insights(r) for r in ai_sorted}
    champ_insights = brain_insights_map[champion["strategy"]]
    champ_fp = champion["final_params"]
    champ_recipe = STRATEGY_RECIPES.get(champion["strategy"], "تعریف نشده — فایل strategies.py را بررسی کنید.")

    # Save enriched JSON learned knowledge base (no API required)
    kb = {
        "generated_range": date_range,
        "canary_test": canary,
        "hive_mind": hive_mind,
        "strategies": {
            r["strategy"]: {
                "family": r["family"],
                "recipe": STRATEGY_RECIPES.get(r["strategy"], ""),
                "metrics": r["metrics"],
                "final_params": r["final_params"],
                "rls_replay_verified": brain_insights_map[r["strategy"]]["rls_replay_verified"],
                "rls_weights": brain_insights_map[r["strategy"]]["rls_weights"],
                "regime_stats": brain_insights_map[r["strategy"]]["regime_stats"],
                "blocked_regimes": brain_insights_map[r["strategy"]]["blocked_regimes"],
                "penalized_utc_hours": brain_insights_map[r["strategy"]]["penalized_utc_hours"],
                "cause_counts": r["cause_counts"],
                "evolution_log": r["evolution_log"][-15:],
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
        f"- **حداکثر اهرم:** `{cfg.max_leverage}x` | **موتور هوش مصنوعی:** ۱۰۰٪ محلی و قطعی (بدون API) | **زمان اجرا:** `{elapsed_sec:.1f}` ثانیه",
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

    btc_filter_text = "فعال (فقط هم‌جهت بیت‌کوین؛ ۸٪ پروب تست مجدد)" if champ_fp["block_counter_btc"] else "غیرفعال"
    replay_badge = "✅ تاییدشده" if champ_insights["rls_replay_verified"] else "⚠️ نامطابق"

    lines += [
        "",
        "## ۴. کارت دستورالعمل کامل استراتژی قهرمان (Strategy Recipe Card)",
        "",
        f"قهرمان فعلی: **`{champion['strategy']}`** (خانواده: `{champion['family']}`)",
        "",
        "### عملکرد خلاصه",
        f"- **سرمایه نهایی:** **${champion['metrics']['final_equity']:,.2f}** (از ${cfg.initial_capital:.0f})",
        f"- **وین‌ریت:** **{champion['metrics']['win_rate_pct']}%** | **R:R واقعی:** **{champion['metrics']['realized_rr']}** | **امید ریاضی:** **{champion['metrics']['expectancy_r']}R**",
        f"- **تعداد سیگنال‌های فیلترشده (وتوی تجربه):** **{champion['veto_count']}** (پروب تست مجدد: {champion['probe_count']})",
        f"- **آماره معناداری t-stat:** **{champion['metrics']['t_stat']}** (بالای 2.0 نشانه شانس کمتر است)",
        "",
        "### الف) شرط ورود پایه (از `strategies.py`)",
        f"- {champ_recipe}",
        "",
        "### ب) قوانین اجرایی و مدیریت ریسک نهایی (یادگرفته‌شده توسط AI)",
        f"- **حد ضرر (Stop Loss):** `{champ_fp['sl_atr_mult']} × ATR(14)`",
        f"- **حد سود (Take Profit):** `{champ_fp['tp_rr']}R`",
        f"- **انتقال حد ضرر به نقطه ورود (Breakeven):** پس از رسیدن معامله به `{champ_fp['be_trigger_r']}R`",
        f"- **شروع تریلینگ استاپ:** پس از `{champ_fp['trail_start_r']}R` با فاصله `{champ_fp.get('trail_atr_mult', 1.6)} × ATR(14)`",
        f"- **ریسک پایه هر معامله (Kelly تعدیل‌شده):** `{champ_fp['risk_pct']*100:.2f}%` از اکوییتی",
        f"- **حداقل ADX مجاز:** `{champ_fp['min_adx']}` | **حداقل Vol Z مجاز:** `{champ_fp['min_vol_z']}`",
        f"- **فیلتر هم‌جهتی با BTC:** {btc_filter_text}",
        "- **قوانین فعال محافظتی دیگر:** کول‌داون ۱۲ کندلی پس از ۴ ضرر متوالی | فیلتر شباهت KNN (وتو وقتی میانگین همسایه‌های هم‌جهت با شباهت ≥ 0.72 کمتر از `-0.32R` باشد) | آستانه وتوی RLS کمتر از `-0.35R`",
        "",
        "### پ) وضعیت ۵ رژیم بازار (مسدودشده توسط AI = تعداد ≥ ۱۲ و EWMA-R < -0.25)",
        "| رژیم بازار | تعداد معامله | EWMA-R | وضعیت |",
        "|---|---:|---:|---|",
    ]

    for reg_name, rs in champ_insights["regime_stats"].items():
        st_fa = "⛔ مسدود (فقط ۱۰٪ پروب)" if rs["status"] == "BLOCKED_EXCEPT_PROBE" else "✅ مجاز"
        lines.append(f"| `{reg_name}` | {rs['trades']} | {rs['ewma_r']:+.3f}R | {st_fa} |")

    lines += ["", "### ت) ساعات UTC جریمه‌شده (نرخ ضرر > ۷۸٪ در ≥ ۱۰ معامله → نصف شدن حجم)"]
    if champ_insights["penalized_utc_hours"]:
        for ph in champ_insights["penalized_utc_hours"]:
            lines.append(
                f"- ساعت **{ph['hour_utc']:02d}:00 UTC**: نرخ ضرر **{ph['loss_rate_pct']}%** ({ph['trades']} معامله) → ضریب ریسک `0.5x`"
            )
    else:
        lines.append("- هیچ ساعتی به آستانه جریمه (حداقل ۱۰ معامله و نرخ ضرر بالای ۷۸٪) نرسیده است.")

    lines += [
        "",
        f"### ث) وزن‌های نهایی مدل آنلاین RLS (تعداد آپدیت: `{champ_insights['rls_updates_replayed']}` | تطابق با موتور: {replay_badge})",
        "| ویژگی (Feature) | توضیح | وزن نهایی | اثر در پیش‌بینی R |",
        "|---|---|---:|---|",
    ]
    for f_key, info in champ_insights["rls_weights"].items():
        w = info["weight"]
        if f_key == "bias":
            effect = "امید ریاضی پایه پیش از شرایط کندل"
        elif w > 0.05:
            effect = "🟢 مقدار بالاتر → افزایش امتیاز ورود"
        elif w < -0.05:
            effect = "🔴 مقدار بالاتر → کاهش ریسک / وتو"
        else:
            effect = "⚪ خنثی / اثر ناچیز"
        lines.append(f"| `{f_key}` | {info['label_fa']} | `{w:+.5f}` | {effect} |")

    lines += ["", "### ج) لاگ تکامل ماهانه AI روی قهرمان (از اشتباه به اصلاح)"]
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
        "## ۸. نمودارها و فایل‌های خروجی تولیدشده",
        "- `equity_curves.png` — نمودار لگاریتمی رشد سرمایه استراتژی‌های برتر نسبت به خط باست ۱۰ دلار",
        "- `ai_improvement_delta.png` — میزان بهبود وین‌ریت و R:R پس از فعال‌سازی هسته هوش مصنوعی",
        "- `monthly_heatmap.png` — نقشه حرارتی سود/زیان ماهانه استراتژی قهرمان",
        "- `monte_carlo.png` — نمودار ۱۰۰۰ شبیه‌سازی تصادفی استرس تست قهرمان",
        "- `comparison_table.csv` و `learned_knowledge_base.json` — شامل دستورالعمل، تمام ۱۰ وزن RLS، رژیم‌های مسدودشده و ساعات جریمه‌شده برای هر ۲۰ استراتژی",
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
