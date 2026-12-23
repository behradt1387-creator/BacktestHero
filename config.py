import os
from dataclasses import dataclass, field
from typing import Dict, List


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
    timeframe: str = os.getenv("TIMEFRAME", "4h").strip().lower()
    years: int = _env_int("YEARS", 5)

    # Real Futures & Fundamental Historical Feeds (strictly point-in-time)
    use_futures: bool = _env_bool("USE_FUTURES", True)
    include_funding: bool = _env_bool("INCLUDE_FUNDING", True)
    include_premium: bool = _env_bool("INCLUDE_PREMIUM", True)
    include_fng: bool = _env_bool("INCLUDE_FNG", True)
    news_csv_path: str = os.getenv("NEWS_CSV_PATH", "data_cache/news_sentiment.csv").strip()

    # Capital & survival rules
    initial_capital: float = _env_float("INITIAL_CAPITAL", 50.0)
    bust_threshold: float = _env_float("BUST_THRESHOLD", 10.0)
    target_monthly_profit: float = _env_float("TARGET_MONTHLY_PROFIT", 1000.0)

    # Realistic USDⓈ-M Perpetual Futures friction
    fee_rate: float = _env_float("FEE_RATE", 0.0005)            # 0.05% taker per side
    slippage_rate: float = _env_float("SLIPPAGE_RATE", 0.0003)  # 0.03% adverse per side
    fallback_funding_rate_8h: float = _env_float("FALLBACK_FUNDING_8H", 0.0001)
    max_leverage: float = _env_float("MAX_LEVERAGE", 6.0)
    maintenance_margin_rate: float = _env_float("MMR", 0.005)
    min_notional_default: float = _env_float("MIN_NOTIONAL", 10.0)
    min_notional_map: Dict[str, float] = field(
        default_factory=lambda: {
            "BTCUSDT": 50.0,
            "ETHUSDT": 20.0,
            "SOLUSDT": 5.0,
        }
    )
    max_open_positions: int = _env_int("MAX_OPEN_POSITIONS", 2)

    # Precision Risk Management
    warmup_bars: int = _env_int("WARMUP_BARS", 260)
    base_risk_pct: float = _env_float("BASE_RISK_PCT", 0.022)
    max_daily_loss_pct: float = _env_float("MAX_DAILY_LOSS_PCT", 0.06)       # Daily circuit breaker
    max_cost_to_sl_ratio: float = _env_float("MAX_COST_TO_SL_RATIO", 0.22)   # Reject trades where fees eat >22% of 1R
    same_dir_risk_mult: float = _env_float("SAME_DIR_RISK_MULT", 0.65)       # Correlation guard across BTC/ETH/SOL
    min_trades_per_evolution: int = _env_int("MIN_TRADES_EVO", 15)           # Avoid reacting to 6 noisy trades
    oos_split_ratio: float = _env_float("OOS_SPLIT_RATIO", 0.35)             # Last 35% tracked as Out-of-Sample

    monte_carlo_runs: int = _env_int("MONTE_CARLO_RUNS", 1000)
    random_seed: int = _env_int("RANDOM_SEED", 42)

    # Paths
    cache_dir: str = os.getenv("CACHE_DIR", "data_cache")
    report_dir: str = os.getenv("REPORT_DIR", "reports")

    # Optional OpenAI-compatible reflection hook (OFF by default - zero API needed)
    enable_llm: bool = _env_bool("ENABLE_LLM", False)
    llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

    # Optional Telegram notifications for live_radar.py
    telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    def get_min_notional(self, symbol: str) -> float:
        return float(self.min_notional_map.get(symbol.upper(), self.min_notional_default))

    @property
    def bars_per_day(self) -> int:
        mapping = {"15m": 96, "30m": 48, "1h": 24, "2h": 12, "4h": 6}
        return mapping.get(self.timeframe, 6)

    @property
    def timeframe_minutes(self) -> int:
        mapping = {"15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}
        return mapping.get(self.timeframe, 240)
