import time
from typing import Dict, List

from ai_core import OptionalLLMAdvisor, aggregate_hive_mind
from config import BotConfig
from data_loader import load_aligned_universe
from engine import run_monte_carlo, run_zero_lookahead_canary, simulate_strategy
from indicators import build_universe_indicators
from reporter import generate_reports
from strategies import build_all_strategies


def main() -> None:
    t0 = time.time()
    cfg = BotConfig()
    print("=" * 72)
    print("AI Crypto Evolution Lab - Zero-Lookahead Walk-Forward Engine")
    print(
        f"Symbols={cfg.symbols} | TF={cfg.timeframe} | Years={cfg.years} | "
        f"Capital=${cfg.initial_capital} | Bust=${cfg.bust_threshold} | Lev={cfg.max_leverage}x"
    )
    print("=" * 72)

    # 1. Load & align 5-year historical data
    aligned_dfs, data_sources, timestamps = load_aligned_universe(
        cfg.symbols, cfg.timeframe, cfg.years, cfg.cache_dir
    )
    date_range = f"{timestamps[0].strftime('%Y-%m-%d')} -> {timestamps[-1].strftime('%Y-%m-%d')}"

    # 2. Build all 20 distinct strategies
    strategies = build_all_strategies()
    print(f"[STRAT] Loaded {len(strategies)} distinct strategies.")

    # 3. Strict Mathematical Zero-Lookahead Canary Test (halts immediately on any leak!)
    canary_subset = [strategies[0], strategies[2], strategies[3], strategies[11], strategies[-1]]
    print("[CANARY] Running future-shock zero-lookahead proof test...")
    canary = run_zero_lookahead_canary(aligned_dfs, timestamps, canary_subset, cfg)
    print(f"[CANARY] PASSED! Cutoff={canary['cutoff_date']} | Tested={len(canary['tested_strategies'])} strategies")

    # 4. Precompute strictly causal indicators + BTC leader telemetry
    ind_map = build_universe_indicators(aligned_dfs)

    llm_advisor = OptionalLLMAdvisor(
        enabled=cfg.enable_llm,
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        model=cfg.llm_model,
    )
    if llm_advisor.active:
        print(f"[LLM] Optional reflection hook ENABLED (model={cfg.llm_model})")
    else:
        print("[LLM] Running 100% deterministic Quant-AI core (no external API key required).")

    # 5. Dual-Track A/B Arena: Baseline (Frozen) vs AI-Evolved (Adaptive Learning)
    base_results: List[Dict] = []
    ai_results: List[Dict] = []

    for i, strat in enumerate(strategies, 1):
        b_res = simulate_strategy(strat, ind_map, timestamps, cfg, ai_enabled=False)
        a_res = simulate_strategy(strat, ind_map, timestamps, cfg, ai_enabled=True, llm_advisor=llm_advisor)
        base_results.append(b_res)
        ai_results.append(a_res)

        bm, am = b_res["metrics"], a_res["metrics"]
        flag = "BUST" if am["busted"] else "OK"
        print(
            f"[{i:02d}/{len(strategies)}] {strat.name:<30} | "
            f"Base: ${bm['final_equity']:>9,.2f} ({bm['win_rate_pct']:>4.1f}%) -> "
            f"AI: ${am['final_equity']:>9,.2f} ({am['win_rate_pct']:>4.1f}%, "
            f"RR {am['realized_rr']:.2f}, Exp {am['expectancy_r']:+.2f}R, Vetoes {a_res['veto_count']:>4}) [{flag}]"
        )

    # 6. Monte Carlo 1,000-run stress tests on top 5 AI strategies
    ranked = sorted(
        ai_results, key=lambda r: (not r["metrics"]["busted"], r["metrics"]["final_equity"]), reverse=True
    )
    mc_results: Dict[str, Dict] = {}
    for res in ranked[:5]:
        mc_results[res["strategy"]] = run_monte_carlo(
            res["trades"],
            initial_capital=cfg.initial_capital,
            bust_threshold=cfg.bust_threshold,
            risk_pct=res["final_params"]["risk_pct"],
            runs=cfg.monte_carlo_runs,
            seed=cfg.random_seed,
        )

    # 7. Hive-Mind cross-strategy failure aggregation
    hive_mind = aggregate_hive_mind(ai_results)

    # 8. Generate Persian report, charts, CSV & JSON knowledge base
    elapsed = time.time() - t0
    report_path = generate_reports(
        report_dir=cfg.report_dir,
        cfg=cfg,
        data_sources=data_sources,
        date_range=date_range,
        canary=canary,
        base_results=base_results,
        ai_results=ai_results,
        mc_results=mc_results,
        hive_mind=hive_mind,
        elapsed_sec=elapsed,
    )
    print("=" * 72)
    print(f"DONE in {elapsed:.1f}s | Champion: {ranked[0]['strategy']} (${ranked[0]['metrics']['final_equity']:,.2f})")
    print(f"Report saved to: {report_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
