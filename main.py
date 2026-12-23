import os
import time
from typing import Any, Dict, List

from ai_core import OptionalLLMAdvisor, aggregate_hive_mind
from config import BotConfig
from data_loader import load_aligned_universe
from engine import run_canary_test, run_monte_carlo, simulate_strategy
from indicators import build_universe_indicators
from reporter import generate_all_reports
from strategies import build_all_strategies


def _rank_key(res: Dict[str, Any]):
    """Rank surviving strategies first, then balance full equity & OOS expectancy."""
    m = res["metrics"]
    om = res["oos_metrics"]
    survived = 1 if not res["busted"] else 0
    enough_trades = 1 if m["trades"] >= 15 else 0
    return (survived, enough_trades, m["final_equity"], om["expectancy_r"], m["profit_factor"])


def main() -> None:
    t0 = time.perf_counter()
    cfg = BotConfig()
    os.makedirs(cfg.cache_dir, exist_ok=True)
    os.makedirs(cfg.report_dir, exist_ok=True)

    print(
        f"[LAB] Starting AI Crypto Evolution Lab v2 | Symbols={cfg.symbols} | "
        f"TF={cfg.timeframe} | Years={cfg.years} | Capital=${cfg.initial_capital:.2f} | "
        f"OOS={int(cfg.oos_split_ratio * 100)}%"
    )

    aligned_ohlcv, aligned_funds, data_audit, timestamps = load_aligned_universe(cfg)
    ind_map = build_universe_indicators(aligned_ohlcv, aligned_funds)
    strategies = build_all_strategies()

    # Zero-lookahead canary check across OHLCV + Funding + Basis + F&G + News
    print("[CANARY] Running strict zero-lookahead canary test...")
    canary = run_canary_test(strategies, aligned_ohlcv, aligned_funds, ind_map, timestamps, cfg)
    status_str = "PASS" if canary["passed"] else f"FAIL ({canary['mismatches']})"
    print(f"[CANARY] {status_str} | Cutoff={canary['cutoff_utc']}")

    llm_advisor = OptionalLLMAdvisor(cfg.enable_llm, cfg.llm_api_key, cfg.llm_base_url, cfg.llm_model)

    base_results: List[Dict[str, Any]] = []
    ai_results: List[Dict[str, Any]] = []

    for idx, strat in enumerate(strategies, start=1):
        # Compute signals once per strategy and share between Baseline & AI runs
        sig_pack = {sym: strat.generate(ind_map[sym], sym, cfg.warmup_bars) for sym in cfg.symbols}
        r_base = simulate_strategy(
            strat, ind_map, timestamps, cfg, ai_enabled=False, precomputed_signals=sig_pack, freeze_oos=True
        )
        r_ai = simulate_strategy(
            strat,
            ind_map,
            timestamps,
            cfg,
            ai_enabled=True,
            llm_advisor=llm_advisor,
            precomputed_signals=sig_pack,
            freeze_oos=True,
        )
        base_results.append(r_base)
        ai_results.append(r_ai)
        print(
            f"[{idx:02d}/{len(strategies):02d}] {strat.name:30s} | "
            f"Base=${r_base['metrics']['final_equity']:6.2f} -> AI=${r_ai['metrics']['final_equity']:6.2f} | "
            f"PF={r_ai['metrics']['profit_factor']:.2f} | "
            f"OOS_R={r_ai['oos_metrics']['expectancy_r']:+.3f}R | "
            f"Tr={r_ai['metrics']['trades']:4d} | "
            f"{'BUST' if r_ai['busted'] else 'ALIVE'}"
        )

    # Sort AI results & align baseline counterparts
    base_by_name = {r["strategy_name"]: r for r in base_results}
    ai_ranked = sorted(ai_results, key=_rank_key, reverse=True)
    champion = ai_ranked[0]

    # Monte Carlo stress tests for top 5 AI strategies
    print("[MC] Running Monte Carlo stress tests on top 5 strategies...")
    mc_results: Dict[str, Dict[str, Any]] = {}
    for res in ai_ranked[:5]:
        mc_results[res["strategy_name"]] = run_monte_carlo(res["trades"], cfg)

    hive_mind = aggregate_hive_mind(ai_ranked)
    elapsed_sec = round(time.perf_counter() - t0, 1)

    report_path = generate_all_reports(
        cfg=cfg,
        timestamps=timestamps,
        data_audit=data_audit,
        canary=canary,
        ai_ranked=ai_ranked,
        base_by_name=base_by_name,
        champion=champion,
        mc_results=mc_results,
        hive_mind=hive_mind,
        elapsed_sec=elapsed_sec,
    )

    print(
        f"[DONE] Elapsed={elapsed_sec}s | Champion={champion['strategy_name']} "
        f"(${champion['metrics']['final_equity']:.2f}, OOS=${champion['oos_metrics']['final_equity']:.2f}, "
        f"PF={champion['metrics']['profit_factor']:.2f}) | Report={report_path}"
    )


if __name__ == "__main__":
    main()
