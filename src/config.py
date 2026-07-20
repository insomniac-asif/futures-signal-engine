"""Configuration loader for the signal engine.

Loads YAML config files and provides typed access to settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

_settings_cache: Settings | None = None


def get_settings() -> Settings:
    """Get cached Settings instance (loaded once, reused)."""
    global _settings_cache
    if _settings_cache is None:
        _settings_cache = load_settings()
    return _settings_cache


def get_trading_point_value(instrument: str) -> float:
    """Module-level shortcut to get the trading point value for an instrument.

    Loads settings on first call and caches. Use this from modules that
    need point values without carrying a Settings reference.
    """
    return get_settings().get_trading_point_value(instrument)


@dataclass
class InstrumentConfig:
    """Configuration for a single futures instrument."""
    symbol: str
    name: str
    tick_size: float
    tick_value: float
    point_value: float
    typical_spread: float
    slippage_ticks: int
    commission_rt: float
    sessions: dict[str, str]
    primary: bool


@dataclass
class RiskPhaseConfig:
    """Risk parameters for a specific trading phase."""
    risk_pct: float
    max_daily_loss: float


@dataclass
class DrawdownConfig:
    """Drawdown rules from prop firm."""
    type: str
    max_drawdown: float
    tracking: str
    check_time: str
    timezone: str


@dataclass
class PayoutConfig:
    """Payout rules from prop firm."""
    min_profitable_days: int
    must_be_net_profitable: bool
    first_10k_split: float
    standard_split: float


@dataclass
class LucidRules:
    """All Lucid Trading prop firm rules."""
    account_size: float
    profit_target_eval: float
    max_contracts: int
    drawdown: DrawdownConfig
    payout: PayoutConfig
    microscalping_threshold_seconds: int
    min_hold_time_seconds: int


@dataclass
class ScoringWeights:
    """Signal scoring dimension weights."""
    pattern_quality: float
    level_confluence: float
    volume_confirmation: float
    context_alignment: float
    risk_reward: float
    mtf_confluence: float


@dataclass
class IndicatorConfig:
    """Indicator parameters — loaded from config, not hardcoded."""
    ema_periods: list[int] = field(default_factory=lambda: [9, 21, 50])
    atr_period: int = 14
    rsi_period: int = 14
    vwap_bands: list[float] = field(default_factory=lambda: [1.0, 2.0])
    swing_lookback: int = 5


@dataclass
class Settings:
    """Top-level application settings."""
    instruments: dict[str, InstrumentConfig]
    risk_phases: dict[str, RiskPhaseConfig]
    current_phase: str
    consecutive_loss_pause: int
    max_daily_losses: int
    green_to_red_threshold: float
    scoring_weights: ScoringWeights
    min_conviction: float
    no_trade_open_minutes: int
    no_trade_close_minutes: int
    news_blackout_minutes: int
    timezone: str
    default_timeframe: str
    or_period_minutes: int
    lucid: LucidRules
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    contract_type: str = "micro"
    micro_point_values: dict[str, float] = field(default_factory=lambda: {
        "ES": 5.0, "NQ": 2.0, "GC": 10.0,
    })

    @property
    def current_risk(self) -> RiskPhaseConfig:
        """Get the risk config for the current trading phase."""
        return self.risk_phases[self.current_phase]

    def get_instrument(self, symbol: str) -> InstrumentConfig:
        """Get instrument config by symbol.

        Args:
            symbol: Instrument symbol (ES, NQ, GC).

        Returns:
            InstrumentConfig for the requested symbol.

        Raises:
            KeyError: If symbol not found in config.
        """
        return self.instruments[symbol]

    def primary_instruments(self) -> list[InstrumentConfig]:
        """Get all instruments marked as primary."""
        return [i for i in self.instruments.values() if i.primary]

    def get_trading_point_value(self, instrument: str) -> float:
        """Get the point value for the contract actually being traded.

        When contract_type is "micro", returns micro point values (MES=5, MNQ=2, MGC=10).
        When "full", returns the full contract point values from instrument config.

        Args:
            instrument: Signal instrument symbol (ES, NQ, GC).

        Returns:
            Point value in dollars per point.
        """
        if self.contract_type == "micro":
            return self.micro_point_values.get(instrument, 5.0)
        return self.instruments[instrument].point_value


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dict.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML contents.

    Raises:
        FileNotFoundError: If the file doesn't exist.
    """
    with open(path) as f:
        return yaml.safe_load(f)


def load_settings(config_dir: Path | None = None) -> Settings:
    """Load all config files and return a Settings object.

    Args:
        config_dir: Override config directory path. Defaults to project config/.

    Returns:
        Fully populated Settings object.
    """
    config_dir = config_dir or CONFIG_DIR

    raw = load_yaml(config_dir / "settings.yaml")
    lucid_raw = load_yaml(config_dir / "lucid_rules.yaml")

    instruments = {}
    for symbol, spec in raw["instruments"].items():
        instruments[symbol] = InstrumentConfig(
            symbol=symbol,
            name=spec["name"],
            tick_size=spec["tick_size"],
            tick_value=spec["tick_value"],
            point_value=spec["point_value"],
            typical_spread=spec["typical_spread"],
            slippage_ticks=spec["slippage_ticks"],
            commission_rt=spec["commission_rt"],
            sessions=spec["sessions"],
            primary=spec["primary"],
        )

    risk_phases = {}
    for phase_name, phase_spec in raw["risk"]["phases"].items():
        risk_phases[phase_name] = RiskPhaseConfig(
            risk_pct=phase_spec["risk_pct"],
            max_daily_loss=phase_spec["max_daily_loss"],
        )

    weights_raw = raw["scoring"]["weights"]
    scoring_weights = ScoringWeights(
        pattern_quality=weights_raw["pattern_quality"],
        level_confluence=weights_raw["level_confluence"],
        volume_confirmation=weights_raw["volume_confirmation"],
        context_alignment=weights_raw["context_alignment"],
        risk_reward=weights_raw["risk_reward"],
        mtf_confluence=weights_raw.get("mtf_confluence", 0.15),
    )

    drawdown = DrawdownConfig(
        type=lucid_raw["drawdown"]["type"],
        max_drawdown=lucid_raw["drawdown"]["max_drawdown"],
        tracking=lucid_raw["drawdown"]["tracking"],
        check_time=lucid_raw["drawdown"]["check_time"],
        timezone=lucid_raw["drawdown"]["timezone"],
    )

    payout = PayoutConfig(
        min_profitable_days=lucid_raw["payout"]["min_profitable_days"],
        must_be_net_profitable=lucid_raw["payout"]["must_be_net_profitable"],
        first_10k_split=lucid_raw["payout"]["first_10k_split"],
        standard_split=lucid_raw["payout"]["standard_split"],
    )

    lucid = LucidRules(
        account_size=lucid_raw["account"]["size"],
        profit_target_eval=lucid_raw["account"]["profit_target_eval"],
        max_contracts=lucid_raw["account"]["max_contracts"],
        drawdown=drawdown,
        payout=payout,
        microscalping_threshold_seconds=lucid_raw["restrictions"]["microscalping_threshold_seconds"],
        min_hold_time_seconds=lucid_raw["restrictions"]["min_hold_time_seconds"],
    )

    ind_raw = raw.get("indicators", {})
    indicators = IndicatorConfig(
        ema_periods=ind_raw.get("ema_periods", [9, 21, 50]),
        atr_period=ind_raw.get("atr_period", 14),
        rsi_period=ind_raw.get("rsi_period", 14),
        vwap_bands=ind_raw.get("vwap_bands", [1.0, 2.0]),
        swing_lookback=ind_raw.get("swing_lookback", 5),
    )

    trading_raw = raw.get("trading", {})
    contract_type = trading_raw.get("contract_type", "micro")
    micro_point_values = trading_raw.get("micro_point_values", {
        "ES": 5.0, "NQ": 2.0, "GC": 10.0,
    })

    return Settings(
        instruments=instruments,
        risk_phases=risk_phases,
        current_phase=raw["risk"]["current_phase"],
        consecutive_loss_pause=raw["risk"]["consecutive_loss_pause"],
        max_daily_losses=raw["risk"]["max_daily_losses"],
        green_to_red_threshold=raw["risk"]["green_to_red_threshold"],
        scoring_weights=scoring_weights,
        min_conviction=raw["scoring"]["min_conviction"],
        no_trade_open_minutes=raw["session_rules"]["no_trade_open_minutes"],
        no_trade_close_minutes=raw["session_rules"]["no_trade_close_minutes"],
        news_blackout_minutes=raw["session_rules"]["news_blackout_minutes"],
        timezone=raw["timezone"],
        default_timeframe=raw["data"]["default_timeframe"],
        or_period_minutes=raw["data"]["or_period_minutes"],
        lucid=lucid,
        indicators=indicators,
        contract_type=contract_type,
        micro_point_values=micro_point_values,
    )
