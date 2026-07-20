"""Signal setups package — all setup classes."""

from src.signals.setups.consolidation_breakout import ConsolidationBreakoutSetup
from src.signals.setups.divergence import DivergenceSetup
from src.signals.setups.ema_pullback import EMAPullbackSetup
from src.signals.setups.eod_continuation import EODContinuationSetup
from src.signals.setups.exhaustion_reversal import ExhaustionReversalSetup
from src.signals.setups.failed_breakout import FailedBreakoutSetup
from src.signals.setups.fair_value_gap import FairValueGapSetup
from src.signals.setups.fvg_rebalance import FVGRebalanceSetup
from src.signals.setups.inverse_fvg import InverseFVGSetup
from src.signals.setups.level_break import LevelBreakSetup
from src.signals.setups.level_rejection import LevelRejectionSetup
from src.signals.setups.liquidity_sweep import LiquiditySweepSetup
from src.signals.setups.momentum_burst import MomentumBurstSetup
from src.signals.setups.momentum_scalping import MomentumScalpingSetup
from src.signals.setups.multi_convergence import MultiConvergenceSetup
from src.signals.setups.or_failure import ORFailureSetup
from src.signals.setups.orb import ORBSetup
from src.signals.setups.stacked_confluence import StackedConfluenceSetup
from src.signals.setups.vwap_ema_magnet import VWAPEMAMagnetSetup
from src.signals.setups.vwap_reversion import VWAPReversionSetup
from src.signals.setups.candle_range_theory import CandleRangeTheorySetup
from src.signals.setups.liquidity_consolidation import LiquidityConsolidationSetup
from src.signals.setups.market_structure_shift import MarketStructureShiftSetup
from src.signals.setups.optimal_trade_entry import OptimalTradeEntrySetup
from src.signals.setups.cisd import CISDSetup
from src.signals.setups.choch import CHoCHSetup
from src.signals.setups.bos import BoSSetup
from src.signals.setups.killzone import KillzoneSetup
from src.signals.setups.order_block import OrderBlockSetup
from src.signals.setups.judas_swing import JudasSwingSetup

__all__ = [
    "BoSSetup",
    "CandleRangeTheorySetup",
    "CHoCHSetup",
    "CISDSetup",
    "LiquidityConsolidationSetup",
    "ConsolidationBreakoutSetup",
    "DivergenceSetup",
    "EMAPullbackSetup",
    "EODContinuationSetup",
    "ExhaustionReversalSetup",
    "FailedBreakoutSetup",
    "FairValueGapSetup",
    "FVGRebalanceSetup",
    "InverseFVGSetup",
    "LevelBreakSetup",
    "LevelRejectionSetup",
    "LiquiditySweepSetup",
    "MarketStructureShiftSetup",
    "MomentumBurstSetup",
    "MomentumScalpingSetup",
    "MultiConvergenceSetup",
    "ORFailureSetup",
    "ORBSetup",
    "StackedConfluenceSetup",
    "VWAPEMAMagnetSetup",
    "VWAPReversionSetup",
    "OptimalTradeEntrySetup",
    "KillzoneSetup",
    "OrderBlockSetup",
    "JudasSwingSetup",
]
