import os
from dataclasses import dataclass, field
from typing import List


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class BotConfig:
    symbols: List[str] = field(
        default_factory=lambda: [
            s.strip().upper()
            for s in os.getenv("SYMBOLS", "BTCUSDT,ETHUSDT,SOLUSDT").split(",")
            if s.strip()
        ]
    )
    timeframe: str = os.getenv("TIMEFRAME", "1h").strip().lower()
    years: int = _env_int("YEARS", 5)

    # Capital & survival rules
    initial_capital: float = _env_float("INITIAL_CAPITAL", 50.0)
    bust_threshold: float = _env_float("BUST_THRESHOLD", 10.0)
    target_monthly_profit: float = _env_float("TARGET_MONTHLY_PROFIT", 1000.0)

    # Realistic perpetual-futures execution friction
    fee_rate: float = _env_float("FEE_RATE", 0.0005)            # 0.05% taker per side
    slippage_rate: float = _env_float("SLIPPAGE_RATE", 0.0003)  # 0.03% adverse per side
    funding_rate_8h: float = _env_float("FUNDING_RATE_8H", 0.0001)  # 0.01% per 8h drag
    max_leverage: float = _env_float("MAX_LEVERAGE", 6.0)
    maintenance_margin_rate: float = _env_float("MMR", 0.005)
    min_notional: float = _env_float("MIN_NOTIONAL", 5.0)
    max_open_positions: int = _env_int("MAX_OPEN_POSITIONS", 2)

    # Engine & indicator warmup
    warmup_bars: int = _env_int("WARMUP_BARS", 250)
    base_risk_pct: float = _env_float("BASE_RISK_PCT", 0.03)
    monte_carlo_runs: int = _env_int("MONTE_CARLO_RUNS", 1000)
    random_seed: int = _env_int("RANDOM_SEED", 42)

    # Paths
    cache_dir: str = os.getenv("CACHE_DIR", "data_cache")
    report_dir: str = os.getenv("REPORT_DIR", "reports")

    # Optional OpenAI-compatible reflection hook (works 100% without it)
    enable_llm: bool = _env_bool("ENABLE_LLM", False)
    llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

    @property
    def bars_per_day(self) -> int:
        mapping = {"15m": 96, "30m": 48, "1h": 24, "2h": 12, "4h": 6}
        return mapping.get(self.timeframe, 24)

    @property
    def timeframe_minutes(self) -> int:
        mapping = {"15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}
        return mapping.get(self.timeframe, 60)
