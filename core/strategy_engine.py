"""
Researched Fast-Paced Intraday Strategy Engine.

Combines three literature-grounded intraday setups:
1. EMA Ribbon (9/12/15/18/21/55) + ATR Dynamic Breakout (1m / 5m confluence)
2. Institutional Session VWAP Pullback & Reclaim Scalp
3. VWAP +-2 Sigma Extreme Mean Reversion confirmed by L2 Order Flow Imbalance (OFI)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
import time
import pandas as pd

try:
    from zoneinfo import ZoneInfo
    _NY_TZ = ZoneInfo("America/New_York")
except Exception:
    _NY_TZ = None

from core.indicators import IndicatorSnapshot, OrderFlowSnapshot, evaluate_time_machine_odds


@dataclass
class TradeSignal:
    """Actionable intraday trade signal emitted by the StrategyEngine."""
    signal_id: str
    symbol: str
    side: str                  # "LONG" or "SHORT"
    strategy_name: str         # "EMA_ATR_BREAKOUT", "VWAP_RECLAIM_SCALP", "VWAP_MEAN_REVERSION"
    confidence: float          # 0.0 to 1.0 composite conviction score
    entry_price: float
    stop_loss_price: float
    take_profit_price: float
    stop_loss_pct: float       # Fractional percentage (e.g., 0.0110 = 1.10%)
    take_profit_pct: float     # Fractional percentage (e.g., 0.0235 = 2.35%)
    reward_risk_ratio: float
    expected_move_pct: float   # Fractional expected target move
    atr_value: float
    ofi_zscore: float
    vwap_zscore: float
    rsi_14: float
    rvol_10: float
    ribbon_state_1m: str
    ribbon_state_5m: str
    order_type_preference: str # "LIMIT_MAKER" or "MARKET_TAKER"
    rationale: str
    timestamp_ms: int
    venue: str = "BYBIT_V5_PERP"
    predicted_move_bps: float = 0.0
    copied_trader: str = ""
    copied_wallet: str = ""
    vol_target_scalar: float = 1.0

    def to_dict(self) -> Dict:
        return asdict(self)


class StrategyEngine:
    """
    Evaluates synchronized 1m indicators, 5m structural trend indicators, and
    real-time L2 Order Flow Imbalance (OFI) to generate high-probability scalp signals.
    """

    def __init__(self, config: Dict) -> None:
        strat_cfg = config.get("strategy", {})
        risk_cfg = config.get("risk", {})
        fee_cfg = config.get("fees", {})

        self.min_rvol: float = float(strat_cfg.get("min_relative_volume", 1.10))
        self.ofi_threshold: float = float(strat_cfg.get("ofi_zscore_threshold", 1.15))
        self.vwap_sigma: float = float(strat_cfg.get("vwap_reversion_sigma", 2.0))
        self.min_confidence: float = float(strat_cfg.get("min_signal_confidence", 0.62))

        self.min_sl_pct: float = float(risk_cfg.get("min_stop_loss_pct", 0.0035))
        self.max_sl_pct: float = float(risk_cfg.get("max_stop_loss_pct", 0.0150))
        self.default_sl_pct: float = float(risk_cfg.get("default_stop_loss_pct", 0.0100))
        self.min_rr: float = float(risk_cfg.get("min_reward_risk_ratio", 2.0))
        self.atr_sl_mult: float = float(risk_cfg.get("atr_sl_multiplier", 1.5))
        self.atr_tp_mult: float = float(risk_cfg.get("atr_tp_multiplier", 3.2))

        taker_fee = float(fee_cfg.get("taker_fee_rate", 0.00055))
        round_trip_taker = float(fee_cfg.get("round_trip_taker_hurdle", 2.0 * taker_fee))
        fee_mult = float(fee_cfg.get("fee_filter_multiplier", 3.0))
        self.min_expected_move_pct: float = round_trip_taker * fee_mult  # 0.0033 (0.33%)
        self.prefer_limit_maker: bool = bool(fee_cfg.get("prefer_limit_maker", True))
        self.time_machine_refusals: List[Dict] = []
        self._seen_tm_refusals: Dict[str, float] = {}

    def _record_tm_refusal(self, sym: str, strat: str, tm: Dict) -> None:
        now_s = time.time()
        key = f"{sym}:{strat}"
        if (now_s - self._seen_tm_refusals.get(key, 0.0)) < 60.0:
            return
        self._seen_tm_refusals[key] = now_s
        entry = {
            "timestamp_ms": int(now_s * 1000),
            "symbol": sym,
            "strategy": strat,
            "verdict": tm["verdict"],
            "expected_r": tm["expected_r"],
            "target_pct": tm["target_pct"],
            "stop_pct": tm["stop_pct"],
            "paths": tm["paths"],
            "log_line": (
                f"REFUSED {sym} ({strat}) · Time Machine {tm['verdict']}: "
                f"TP {tm['target_pct']}% vs SL {tm['stop_pct']}% (EV {tm['expected_r']:+.2f}R, {tm['paths']} bars) -> blocked"
            ),
        }
        self.time_machine_refusals.insert(0, entry)
        self.time_machine_refusals = self.time_machine_refusals[:40]

    def _compute_sl_tp(
        self,
        entry_price: float,
        side: str,
        atr_14: float,
        rr_target: float = 1.80,
        venue: str = "BYBIT_V5_PERP",
    ) -> tuple[float, float, float, float, float]:
        """
        Calculates dynamic ATR stop-loss and asymmetric take-profit sized cleanly
        to clear real exchange/regulatory fees and live bid-ask spread per venue.
        """
        raw_atr_sl_pct = (atr_14 * self.atr_sl_mult) / max(entry_price, 1e-9) if atr_14 > 0 else self.default_sl_pct
        if venue == "SOLANA_DEX_JUPITER":
            sl_pct = min(max(raw_atr_sl_pct, 0.0180), 0.0450)
            effective_rr = max(rr_target, 2.2)
            tp_pct = min(max(sl_pct * effective_rr, 0.0420), 0.1400)
        elif venue == "ALPACA_US_EQUITIES":
            sl_pct = min(max(raw_atr_sl_pct * 0.65, 0.0012), 0.0080)
            effective_rr = min(max(rr_target, 1.8), 2.4)
            tp_pct = max(0.0024, min(sl_pct * effective_rr, 0.0200))
        else:
            sl_pct = min(max(raw_atr_sl_pct, max(self.min_sl_pct, 0.0018)), self.max_sl_pct)
            effective_rr = max(rr_target, self.min_rr, 1.8)
            tp_pct = max(0.0038, min(sl_pct * effective_rr, 0.0320))
        actual_rr = tp_pct / max(sl_pct, 1e-9)

        if side == "LONG":
            sl_price = entry_price * (1.0 - sl_pct)
            tp_price = entry_price * (1.0 + tp_pct)
        else:
            sl_price = entry_price * (1.0 + sl_pct)
            tp_price = entry_price * (1.0 - tp_pct)

        return sl_price, tp_price, sl_pct, tp_pct, actual_rr

    def predict_microstructure_move_bps(
        self,
        ind_1m: IndicatorSnapshot,
        ind_5m: Optional[IndicatorSnapshot],
        ofi: Optional[OrderFlowSnapshot],
        mover: Optional[object] = None,
    ) -> tuple[str, float, float, str]:
        """
        Computes a real-data short-horizon directional move forecast (in basis points)
        combining:
        1. Stoikov L1 Micro-Price Lead
        2. Cont-Kukanov-Stoikov L2 Order Flow Imbalance (OFI Z-Score + L5 OBI)
        3. Real Tape Velocity & 1m EMA9 Slope
        4. Session VWAP Z-Score & Live Catalyst Sentiment
        """
        price = ofi.mid_price if (ofi and ofi.mid_price > 0) else ind_1m.close
        micro_lead_bps = 0.0
        ofi_pressure_bps = 0.0
        if ofi and ofi.mid_price > 0:
            micro_lead_bps = ((ofi.micro_price - ofi.mid_price) / ofi.mid_price) * 10_000.0
            ofi_pressure_bps = (ofi.ofi_zscore * 2.2) + (ofi.obi_l5 * 6.5)

        vel_short_pct = float(getattr(mover, "velocity_short_pct", 0.0) or 0.0) if mover else 0.0
        tape_vel_bps = (vel_short_pct * 18.0) + (ind_1m.ema_slope_pct * 25.0)

        vwap_align_bps = 0.0
        if ind_1m.vwap_zscore <= -1.35:
            vwap_align_bps += 4.0
        elif ind_1m.vwap_zscore >= 1.35:
            vwap_align_bps -= 4.0
        elif price >= ind_1m.vwap:
            vwap_align_bps += 1.6
        else:
            vwap_align_bps -= 1.6

        news_sent = float(getattr(mover, "news_sentiment", 0.0) or 0.0) if mover else 0.0
        catalyst_bps = news_sent * 5.5

        directional_edge_bps = micro_lead_bps + ofi_pressure_bps + tape_vel_bps + vwap_align_bps + catalyst_bps
        side = "LONG" if directional_edge_bps >= 0.0 else "SHORT"

        # ind_1m.atr_pct is already expressed in percent (e.g. 0.25 == 25 bps)
        atr_bps = max(0.0, ind_1m.atr_pct * 100.0)
        predicted_move_bps = round(abs(directional_edge_bps) + atr_bps * 0.45, 2)

        ribbon_5m = ind_5m.ribbon_state if ind_5m else ind_1m.ribbon_state
        trend_match = (
            (side == "LONG" and ribbon_5m in ("BULLISH_STACK", "BULL_BIAS"))
            or (side == "SHORT" and ribbon_5m in ("BEARISH_STACK", "BEAR_BIAS"))
        )

        # 5-Voter ANALYST Consensus Score (Bull vs. Bear)
        bull_votes = 0
        bear_votes = 0
        if micro_lead_bps >= 0.12:
            bull_votes += 1
        elif micro_lead_bps <= -0.12:
            bear_votes += 1
        if ofi_pressure_bps >= 0.35:
            bull_votes += 1
        elif ofi_pressure_bps <= -0.35:
            bear_votes += 1
        if ind_1m.ribbon_state in ("BULLISH_STACK", "BULL_BIAS"):
            bull_votes += 1
        elif ind_1m.ribbon_state in ("BEARISH_STACK", "BEAR_BIAS"):
            bear_votes += 1
        if vwap_align_bps > 0.0:
            bull_votes += 1
        elif vwap_align_bps < 0.0:
            bear_votes += 1
        if (tape_vel_bps + catalyst_bps) >= 0.20:
            bull_votes += 1
        elif (tape_vel_bps + catalyst_bps) <= -0.20:
            bear_votes += 1

        max_votes = max(bull_votes, bear_votes)
        vote_adj = 0.04 if max_votes >= 4 else (-0.08 if max_votes <= 2 else 0.0)
        raw_conf = (
            0.48
            + min(0.28, abs(directional_edge_bps) * 0.015)
            + min(0.12, atr_bps * 0.002)
            + (0.08 if trend_match else 0.0)
            + vote_adj
        )
        confidence = max(0.10, min(0.95, round(raw_conf, 3)))
        if max_votes < 4:
            confidence = min(confidence, 0.58)

        rationale = (
            f"[Analyst: Bull {bull_votes}/Bear {bear_votes}] Pred {side} ({predicted_move_bps:.1f}bps): "
            f"MicroLead={micro_lead_bps:+.1f}bps, OFI={ofi_pressure_bps:+.1f}bps, "
            f"Vel/Slope={tape_vel_bps:+.1f}bps, VWAP={vwap_align_bps:+.1f}bps"
        )
        return side, predicted_move_bps, confidence, rationale

    def evaluate(
        self,
        ind_1m: IndicatorSnapshot,
        ind_5m: Optional[IndicatorSnapshot],
        ofi: Optional[OrderFlowSnapshot],
        venue: str = "BYBIT_V5_PERP",
    ) -> Optional[TradeSignal]:
        """
        Evaluates all 3 researched strategies on the latest market state and returns
        the highest-conviction TradeSignal if it exceeds `min_confidence`.
        """
        if ind_1m is None or ind_1m.close <= 0:
            return None

        symbol = ind_1m.symbol
        price = ofi.mid_price if (ofi and ofi.mid_price > 0) else ind_1m.close
        ofi_z = ofi.ofi_zscore if ofi else 0.0
        obi_l5 = ofi.obi_l5 if ofi else 0.0
        ribbon_5m = ind_5m.ribbon_state if ind_5m else ind_1m.ribbon_state
        vwap_5m = ind_5m.vwap if ind_5m else ind_1m.vwap

        candidates: List[TradeSignal] = []
        now_ms = int(time.time() * 1000)

        # =====================================================================
        # STRATEGY 1: 5m Trend + 1m EMA Ribbon Pullback Continuation + L2 OFI
        # (Researched Phase 2/3 rule: enter when price pulls back into the 1m
        #  ribbon/VWAP value zone inside a 5m trend rather than chasing extended tops)
        # =====================================================================
        bull_trend_5m = ribbon_5m in ("BULLISH_STACK", "BULL_BIAS") and price >= vwap_5m
        bear_trend_5m = ribbon_5m in ("BEARISH_STACK", "BEAR_BIAS") and price <= vwap_5m

        if (
            ind_1m.ribbon_state in ("BULLISH_STACK", "BULL_BIAS")
            and bull_trend_5m
            and -0.35 <= ind_1m.vwap_zscore <= 0.85
            and ind_1m.low <= ind_1m.ema_15 * 1.0005
            and price >= ind_1m.ema_9
            and 44.0 <= ind_1m.rsi_14 <= 62.0
            and ofi_z >= 0.45
        ):
            score = min(
                0.98,
                round(
                    0.63
                    + (0.08 if ind_1m.ribbon_state == "BULLISH_STACK" else 0.04)
                    + min(0.16, ofi_z * 0.08)
                    + min(0.08, max(0.0, ind_1m.rvol_10 - 0.9) * 0.05),
                    3,
                ),
            )
            if score >= self.min_confidence:
                sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(price, "LONG", ind_1m.atr_14, rr_target=2.15, venue=venue)
                candidates.append(
                    TradeSignal(
                        signal_id=f"SIG-{symbol.replace('/', '')}-{now_ms}",
                        symbol=symbol,
                        side="LONG",
                        strategy_name="EMA_ATR_BREAKOUT",
                        confidence=score,
                        entry_price=round(price, 6),
                        stop_loss_price=round(sl_p, 6),
                        take_profit_price=round(tp_p, 6),
                        stop_loss_pct=round(sl_pct, 5),
                        take_profit_pct=round(tp_pct, 5),
                        reward_risk_ratio=round(rr, 2),
                        expected_move_pct=round(tp_pct, 5),
                        atr_value=ind_1m.atr_14,
                        ofi_zscore=ofi_z,
                        vwap_zscore=ind_1m.vwap_zscore,
                        rsi_14=ind_1m.rsi_14,
                        rvol_10=ind_1m.rvol_10,
                        ribbon_state_1m=ind_1m.ribbon_state,
                        ribbon_state_5m=ribbon_5m,
                        order_type_preference="LIMIT_MAKER" if self.prefer_limit_maker else "MARKET_TAKER",
                        rationale=(
                            f"1m {ind_1m.ribbon_state} pullback continuation in 5m {ribbon_5m} "
                            f"(VWAP z={ind_1m.vwap_zscore:+.2f}), L2 OFI Z={ofi_z:+.2f}"
                        ),
                        timestamp_ms=now_ms,
                        venue=venue,
                        predicted_move_bps=round(tp_pct * 10_000.0, 2),
                    )
                )

        if (
            ind_1m.ribbon_state in ("BEARISH_STACK", "BEAR_BIAS")
            and bear_trend_5m
            and -0.85 <= ind_1m.vwap_zscore <= 0.35
            and ind_1m.high >= ind_1m.ema_15 * 0.9995
            and price <= ind_1m.ema_9
            and 38.0 <= ind_1m.rsi_14 <= 56.0
            and ofi_z <= -0.45
        ):
            score = min(
                0.98,
                round(
                    0.63
                    + (0.08 if ind_1m.ribbon_state == "BEARISH_STACK" else 0.04)
                    + min(0.16, abs(ofi_z) * 0.08)
                    + min(0.08, max(0.0, ind_1m.rvol_10 - 0.9) * 0.05),
                    3,
                ),
            )
            if score >= self.min_confidence:
                sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(price, "SHORT", ind_1m.atr_14, rr_target=2.15, venue=venue)
                candidates.append(
                    TradeSignal(
                        signal_id=f"SIG-{symbol.replace('/', '')}-{now_ms}",
                        symbol=symbol,
                        side="SHORT",
                        strategy_name="EMA_ATR_BREAKOUT",
                        confidence=score,
                        entry_price=round(price, 6),
                        stop_loss_price=round(sl_p, 6),
                        take_profit_price=round(tp_p, 6),
                        stop_loss_pct=round(sl_pct, 5),
                        take_profit_pct=round(tp_pct, 5),
                        reward_risk_ratio=round(rr, 2),
                        expected_move_pct=round(tp_pct, 5),
                        atr_value=ind_1m.atr_14,
                        ofi_zscore=ofi_z,
                        vwap_zscore=ind_1m.vwap_zscore,
                        rsi_14=ind_1m.rsi_14,
                        rvol_10=ind_1m.rvol_10,
                        ribbon_state_1m=ind_1m.ribbon_state,
                        ribbon_state_5m=ribbon_5m,
                        order_type_preference="LIMIT_MAKER" if self.prefer_limit_maker else "MARKET_TAKER",
                        rationale=(
                            f"1m {ind_1m.ribbon_state} rally rejection in 5m {ribbon_5m} "
                            f"(VWAP z={ind_1m.vwap_zscore:+.2f}), L2 OFI Z={ofi_z:+.2f}"
                        ),
                        timestamp_ms=now_ms,
                        venue=venue,
                        predicted_move_bps=round(tp_pct * 10_000.0, 2),
                    )
                )

        # =====================================================================
        # STRATEGY 2: Institutional VWAP Reclaim / Value-Zone Bounce Scalp
        # =====================================================================
        if (
            -0.25 <= ind_1m.vwap_zscore <= 0.40
            and ind_1m.low <= ind_1m.vwap * 1.0005
            and price >= ind_1m.vwap
            and bull_trend_5m
            and (ofi_z >= 0.75 or obi_l5 >= 0.18)
            and 42.0 <= ind_1m.rsi_14 <= 60.0
        ):
            score = min(0.95, round(0.64 + min(0.18, max(ofi_z, 0.0) * 0.09) + (0.06 if obi_l5 > 0.2 else 0.0), 3))
            if score >= self.min_confidence:
                sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(price, "LONG", ind_1m.atr_14, rr_target=2.1, venue=venue)
                candidates.append(
                    TradeSignal(
                        signal_id=f"SIG-{symbol.replace('/', '')}-{now_ms}",
                        symbol=symbol,
                        side="LONG",
                        strategy_name="VWAP_RECLAIM_SCALP",
                        confidence=score,
                        entry_price=round(price, 6),
                        stop_loss_price=round(sl_p, 6),
                        take_profit_price=round(tp_p, 6),
                        stop_loss_pct=round(sl_pct, 5),
                        take_profit_pct=round(tp_pct, 5),
                        reward_risk_ratio=round(rr, 2),
                        expected_move_pct=round(tp_pct, 5),
                        atr_value=ind_1m.atr_14,
                        ofi_zscore=ofi_z,
                        vwap_zscore=ind_1m.vwap_zscore,
                        rsi_14=ind_1m.rsi_14,
                        rvol_10=ind_1m.rvol_10,
                        ribbon_state_1m=ind_1m.ribbon_state,
                        ribbon_state_5m=ribbon_5m,
                        order_type_preference="LIMIT_MAKER",
                        rationale=(
                            f"Institutional VWAP reclaim bounce (VWAP={ind_1m.vwap:.4f}, "
                            f"z={ind_1m.vwap_zscore:+.2f}) with bid absorption OFI Z={ofi_z:+.2f}"
                        ),
                        timestamp_ms=now_ms,
                        venue=venue,
                        predicted_move_bps=round(tp_pct * 10_000.0, 2),
                    )
                )

        if (
            -0.40 <= ind_1m.vwap_zscore <= 0.25
            and ind_1m.high >= ind_1m.vwap * 0.9995
            and price <= ind_1m.vwap
            and bear_trend_5m
            and (ofi_z <= -0.75 or obi_l5 <= -0.18)
            and 40.0 <= ind_1m.rsi_14 <= 58.0
        ):
            score = min(0.95, round(0.64 + min(0.18, abs(min(ofi_z, 0.0)) * 0.09) + (0.06 if obi_l5 < -0.2 else 0.0), 3))
            if score >= self.min_confidence:
                sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(price, "SHORT", ind_1m.atr_14, rr_target=2.1, venue=venue)
                candidates.append(
                    TradeSignal(
                        signal_id=f"SIG-{symbol.replace('/', '')}-{now_ms}",
                        symbol=symbol,
                        side="SHORT",
                        strategy_name="VWAP_RECLAIM_SCALP",
                        confidence=score,
                        entry_price=round(price, 6),
                        stop_loss_price=round(sl_p, 6),
                        take_profit_price=round(tp_p, 6),
                        stop_loss_pct=round(sl_pct, 5),
                        take_profit_pct=round(tp_pct, 5),
                        reward_risk_ratio=round(rr, 2),
                        expected_move_pct=round(tp_pct, 5),
                        atr_value=ind_1m.atr_14,
                        ofi_zscore=ofi_z,
                        vwap_zscore=ind_1m.vwap_zscore,
                        rsi_14=ind_1m.rsi_14,
                        rvol_10=ind_1m.rvol_10,
                        ribbon_state_1m=ind_1m.ribbon_state,
                        ribbon_state_5m=ribbon_5m,
                        order_type_preference="LIMIT_MAKER",
                        rationale=(
                            f"Institutional VWAP rejection fade (VWAP={ind_1m.vwap:.4f}, "
                            f"z={ind_1m.vwap_zscore:+.2f}) with ask pressure OFI Z={ofi_z:+.2f}"
                        ),
                        timestamp_ms=now_ms,
                        venue=venue,
                        predicted_move_bps=round(tp_pct * 10_000.0, 2),
                    )
                )

        # =====================================================================
        # STRATEGY 3: VWAP +-1.65 Sigma Mean Reversion + OFI Exhaustion Turn
        # =====================================================================
        if (
            ind_1m.vwap_zscore <= -1.65
            and ind_1m.rsi_14 <= 36.0
            and ofi_z >= 0.40
        ):
            score = min(0.96, round(0.65 + min(0.18, abs(ind_1m.vwap_zscore) * 0.06) + min(0.12, ofi_z * 0.06), 3))
            if score >= self.min_confidence:
                sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(price, "LONG", ind_1m.atr_14, rr_target=2.1, venue=venue)
                candidates.append(
                    TradeSignal(
                        signal_id=f"SIG-{symbol.replace('/', '')}-{now_ms}",
                        symbol=symbol,
                        side="LONG",
                        strategy_name="VWAP_MEAN_REVERSION",
                        confidence=score,
                        entry_price=round(price, 6),
                        stop_loss_price=round(sl_p, 6),
                        take_profit_price=round(tp_p, 6),
                        stop_loss_pct=round(sl_pct, 5),
                        take_profit_pct=round(tp_pct, 5),
                        reward_risk_ratio=round(rr, 2),
                        expected_move_pct=round(tp_pct, 5),
                        atr_value=ind_1m.atr_14,
                        ofi_zscore=ofi_z,
                        vwap_zscore=ind_1m.vwap_zscore,
                        rsi_14=ind_1m.rsi_14,
                        rvol_10=ind_1m.rvol_10,
                        ribbon_state_1m=ind_1m.ribbon_state,
                        ribbon_state_5m=ribbon_5m,
                        order_type_preference="LIMIT_MAKER",
                        rationale=(
                            f"Lower VWAP band overextension (z={ind_1m.vwap_zscore:+.2f} sigma, RSI={ind_1m.rsi_14:.1f}) "
                            f"with reversing bid order flow OFI Z={ofi_z:+.2f}"
                        ),
                        timestamp_ms=now_ms,
                        venue=venue,
                        predicted_move_bps=round(tp_pct * 10_000.0, 2),
                    )
                )

        if (
            ind_1m.vwap_zscore >= 1.65
            and ind_1m.rsi_14 >= 64.0
            and ofi_z <= -0.40
        ):
            score = min(0.96, round(0.65 + min(0.18, abs(ind_1m.vwap_zscore) * 0.06) + min(0.12, abs(ofi_z) * 0.06), 3))
            if score >= self.min_confidence:
                sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(price, "SHORT", ind_1m.atr_14, rr_target=2.1, venue=venue)
                candidates.append(
                    TradeSignal(
                        signal_id=f"SIG-{symbol.replace('/', '')}-{now_ms}",
                        symbol=symbol,
                        side="SHORT",
                        strategy_name="VWAP_MEAN_REVERSION",
                        confidence=score,
                        entry_price=round(price, 6),
                        stop_loss_price=round(sl_p, 6),
                        take_profit_price=round(tp_p, 6),
                        stop_loss_pct=round(sl_pct, 5),
                        take_profit_pct=round(tp_pct, 5),
                        reward_risk_ratio=round(rr, 2),
                        expected_move_pct=round(tp_pct, 5),
                        atr_value=ind_1m.atr_14,
                        ofi_zscore=ofi_z,
                        vwap_zscore=ind_1m.vwap_zscore,
                        rsi_14=ind_1m.rsi_14,
                        rvol_10=ind_1m.rvol_10,
                        ribbon_state_1m=ind_1m.ribbon_state,
                        ribbon_state_5m=ribbon_5m,
                        order_type_preference="LIMIT_MAKER",
                        rationale=(
                            f"Upper VWAP band overextension (z={ind_1m.vwap_zscore:+.2f} sigma, RSI={ind_1m.rsi_14:.1f}) "
                            f"with reversing ask order flow OFI Z={ofi_z:+.2f}"
                        ),
                        timestamp_ms=now_ms,
                        venue=venue,
                        predicted_move_bps=round(tp_pct * 10_000.0, 2),
                    )
                )

        # =====================================================================
        # STRATEGY 4: Fast L2 Order Flow Imbalance (OFI) + Micro-Price Scalp
        # Enables fast parallel execution across active markets when L2 book
        # pressure and micro-price impulse strongly align with 1m & 5m EMA structure.
        # =====================================================================
        if (
            ofi_z >= 1.35
            and bull_trend_5m
            and ind_1m.ribbon_state in ("BULLISH_STACK", "BULL_BIAS")
            and price >= ind_1m.ema_21
            and 45.0 <= ind_1m.rsi_14 <= 62.0
            and -0.5 <= ind_1m.vwap_zscore <= 0.9
        ):
            score = min(0.92, round(0.63 + min(0.18, max(ofi_z, 0.0) * 0.08) + max(0.0, obi_l5) * 0.10, 3))
            if score >= self.min_confidence:
                sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(price, "LONG", ind_1m.atr_14, rr_target=2.1, venue=venue)
                candidates.append(
                    TradeSignal(
                        signal_id=f"SIG-{symbol.replace('/', '')}-{now_ms}",
                        symbol=symbol,
                        side="LONG",
                        strategy_name="OFI_MOMENTUM_SCALP",
                        confidence=score,
                        entry_price=round(price, 6),
                        stop_loss_price=round(sl_p, 6),
                        take_profit_price=round(tp_p, 6),
                        stop_loss_pct=round(sl_pct, 5),
                        take_profit_pct=round(tp_pct, 5),
                        reward_risk_ratio=round(rr, 2),
                        expected_move_pct=round(tp_pct, 5),
                        atr_value=ind_1m.atr_14,
                        ofi_zscore=ofi_z,
                        vwap_zscore=ind_1m.vwap_zscore,
                        rsi_14=ind_1m.rsi_14,
                        rvol_10=ind_1m.rvol_10,
                        ribbon_state_1m=ind_1m.ribbon_state,
                        ribbon_state_5m=ribbon_5m,
                        order_type_preference="LIMIT_MAKER",
                        rationale=(
                            f"L2 Order Flow Imbalance surge (OFI Z={ofi_z:+.2f}, L5 OBI={obi_l5:+.2f}) "
                            f"with 1m/5m {ind_1m.ribbon_state} support"
                        ),
                        timestamp_ms=now_ms,
                        venue=venue,
                        predicted_move_bps=round(tp_pct * 10_000.0, 2),
                    )
                )

        if (
            ofi_z <= -1.35
            and bear_trend_5m
            and ind_1m.ribbon_state in ("BEARISH_STACK", "BEAR_BIAS")
            and price <= ind_1m.ema_21
            and 38.0 <= ind_1m.rsi_14 <= 55.0
            and -0.9 <= ind_1m.vwap_zscore <= 0.5
        ):
            score = min(0.92, round(0.63 + min(0.18, abs(min(ofi_z, 0.0)) * 0.08) + abs(min(0.0, obi_l5)) * 0.10, 3))
            if score >= self.min_confidence:
                sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(price, "SHORT", ind_1m.atr_14, rr_target=2.1, venue=venue)
                candidates.append(
                    TradeSignal(
                        signal_id=f"SIG-{symbol.replace('/', '')}-{now_ms}",
                        symbol=symbol,
                        side="SHORT",
                        strategy_name="OFI_MOMENTUM_SCALP",
                        confidence=score,
                        entry_price=round(price, 6),
                        stop_loss_price=round(sl_p, 6),
                        take_profit_price=round(tp_p, 6),
                        stop_loss_pct=round(sl_pct, 5),
                        take_profit_pct=round(tp_pct, 5),
                        reward_risk_ratio=round(rr, 2),
                        expected_move_pct=round(tp_pct, 5),
                        atr_value=ind_1m.atr_14,
                        ofi_zscore=ofi_z,
                        vwap_zscore=ind_1m.vwap_zscore,
                        rsi_14=ind_1m.rsi_14,
                        rvol_10=ind_1m.rvol_10,
                        ribbon_state_1m=ind_1m.ribbon_state,
                        ribbon_state_5m=ribbon_5m,
                        order_type_preference="LIMIT_MAKER",
                        rationale=(
                            f"L2 Order Flow Imbalance sell pressure (OFI Z={ofi_z:+.2f}, L5 OBI={obi_l5:+.2f}) "
                            f"with 1m/5m {ind_1m.ribbon_state} resistance"
                        ),
                        timestamp_ms=now_ms,
                        venue=venue,
                        predicted_move_bps=round(tp_pct * 10_000.0, 2),
                    )
                )

        if not candidates:
            return None

        # Select highest-conviction candidate
        candidates.sort(key=lambda s: s.confidence, reverse=True)
        return candidates[0]

    @staticmethod
    def _ny_now(ts_sec: Optional[float] = None) -> datetime:
        dt_utc = datetime.fromtimestamp(ts_sec, tz=timezone.utc) if ts_sec is not None else datetime.now(timezone.utc)
        if _NY_TZ is not None:
            return dt_utc.astimezone(_NY_TZ)
        offset_h = -4 if 3 <= dt_utc.month <= 10 else -5
        return dt_utc.astimezone(timezone(timedelta(hours=offset_h)))

    def evaluate_ny_open_5m_orb(
        self,
        ind_1m: IndicatorSnapshot,
        df_1m: Optional[pd.DataFrame],
        venue: str,
        ofi: Optional[OrderFlowSnapshot] = None,
    ) -> Optional[TradeSignal]:
        """9:30–9:35 AM ET First 5m Opening-Range Breakout + EMA-12 filter on US equities."""
        if venue != "ALPACA_US_EQUITIES" or df_1m is None or len(df_1m) < 10 or "timestamp" not in df_1m.columns:
            return None

        now_ny = self._ny_now()
        if now_ny.weekday() >= 5:
            return None
        hhmm = now_ny.hour * 100 + now_ny.minute
        if hhmm < 935 or hhmm > 1030:
            return None

        orb_bars = []
        today_ny = now_ny.date()
        for row in df_1m.tail(120).itertuples():
            ts_val = getattr(row, "timestamp", None)
            if ts_val is None or pd.isna(ts_val):
                continue
            ts_f = float(ts_val)
            if ts_f > 1e11:
                ts_f /= 1000.0
            bar_ny = self._ny_now(ts_f)
            if bar_ny.date() == today_ny and bar_ny.hour == 9 and 30 <= bar_ny.minute <= 34:
                orb_bars.append((
                    float(getattr(row, "high", 0.0) or 0.0),
                    float(getattr(row, "low", 0.0) or 0.0),
                    float(getattr(row, "close", 0.0) or 0.0),
                ))

        if len(orb_bars) < 2:
            return None

        orb_high = max(b[0] for b in orb_bars)
        orb_low = min(b[1] for b in orb_bars)
        orb_close = orb_bars[-1][2]
        if orb_high <= 0 or orb_low <= 0 or orb_close <= 0:
            return None

        price = ind_1m.close
        if orb_close > ind_1m.ema_12 and price >= orb_high:
            side = "LONG"
        elif orb_close < ind_1m.ema_12 and price <= orb_low:
            side = "SHORT"
        else:
            return None

        sl_pct = min(max((ind_1m.atr_14 * 3.5) / max(price, 1e-9), 0.008), 0.035)
        tp_pct = round(sl_pct * 3.0, 5)
        rr = round(tp_pct / max(sl_pct, 1e-9), 2)
        prec = 8 if price < 0.01 else 6
        sl_p = round(price * (1.0 - sl_pct if side == "LONG" else 1.0 + sl_pct), prec)
        tp_p = round(price * (1.0 + tp_pct if side == "LONG" else 1.0 - tp_pct), prec)
        ofi_z = ofi.ofi_zscore if ofi else 0.0

        return TradeSignal(
            signal_id=f"NYORB-{ind_1m.symbol.replace('/', '')}-{int(time.time() * 1000)}",
            symbol=ind_1m.symbol,
            side=side,
            strategy_name="NY_OPEN_5M_ORB",
            confidence=0.82,
            entry_price=round(price, prec),
            stop_loss_price=sl_p,
            take_profit_price=tp_p,
            stop_loss_pct=round(sl_pct, 5),
            take_profit_pct=tp_pct,
            reward_risk_ratio=rr,
            expected_move_pct=tp_pct,
            atr_value=ind_1m.atr_14,
            ofi_zscore=ofi_z,
            vwap_zscore=ind_1m.vwap_zscore,
            rsi_14=ind_1m.rsi_14,
            rvol_10=ind_1m.rvol_10,
            ribbon_state_1m=ind_1m.ribbon_state,
            ribbon_state_5m=ind_1m.ribbon_state,
            order_type_preference="MARKET_TAKER",
            rationale=f"NY Open 5m ORB ({orb_low:.2f}-{orb_high:.2f} vs EMA12 {ind_1m.ema_12:.2f})",
            timestamp_ms=int(time.time() * 1000),
            venue=venue,
            predicted_move_bps=round(tp_pct * 10_000.0, 2),
        )

    def build_best_directional_signal(
        self,
        ind_1m: IndicatorSnapshot,
        ind_5m: Optional[IndicatorSnapshot],
        ofi: Optional[OrderFlowSnapshot],
        mover: Optional[object] = None,
        df_1m: Optional[pd.DataFrame] = None,
        allow_blind_dex_snipe: bool = True,
    ) -> Optional[TradeSignal]:
        """
        Evaluates real 1m/5m technical structure, Stoikov Micro-Price Lead, L2 OFI,
        real tape velocity, and catalyst sentiment. Returns None if edge or predicted
        move does not clear the venue's real fee + spread hurdle (never forces bad trades).
        """
        venue = str(getattr(mover, "venue", "BYBIT_V5_PERP") or "BYBIT_V5_PERP")
        symbol = ind_1m.symbol
        price = ofi.mid_price if (ofi and ofi.mid_price > 0) else ind_1m.close
        if price <= 0:
            return None

        ofi_z = ofi.ofi_zscore if ofi else 0.0
        ribbon_5m = ind_5m.ribbon_state if ind_5m else ind_1m.ribbon_state
        now_ms = int(time.time() * 1000)
        prec = 8 if price < 0.01 else 6

        # =====================================================================
        # STRATEGY 5: Solana / Pump.fun On-Chain Meme Sniper (Spot LONG Only)
        # Strict Pre-Entry Anti-Rug Gate: locked/safe LP, real buy pressure > sell pressure
        # =====================================================================
        if venue == "SOLANA_DEX_JUPITER" or (mover is not None and getattr(mover, "asset_class", "") == "MEME_DEX"):
            if not allow_blind_dex_snipe or mover is None:
                return None
            rug_status = str(getattr(mover, "rug_status", "DANGER_RUG"))
            rug_score = float(getattr(mover, "rug_risk_score", 100.0) or 100.0)
            liq_usd = float(getattr(mover, "liquidity_usd", 0.0) or 0.0)
            buys_5m = int(getattr(mover, "buys_5m", 0) or 0)
            sells_5m = int(getattr(mover, "sells_5m", 0) or 0)
            vel_short = float(getattr(mover, "velocity_short_pct", 0.0) or 0.0)
            chg_24h = float(getattr(mover, "change_24h_pct", 0.0) or 0.0)
            fdv_usd = float(getattr(mover, "fdv_usd", 0.0) or 0.0)

            if rug_status not in ("SAFE_LOCKED", "LOW_RISK") or rug_score > 52.0:
                return None
            if liq_usd < 18_000.0 or buys_5m < max(10, int(sells_5m * 1.15)):
                return None
            # Hard Anti-Bagholder Gate: never chase stale +500%/+50,000% post-pump tops or thin FDV traps
            if vel_short <= 0.5:
                return None
            if chg_24h > 500.0 and vel_short < 2.5:
                return None
            if fdv_usd > 0.0 and (liq_usd / fdv_usd) < 0.02:
                return None
            if ofi_z < -0.15:
                return None

            sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(
                price, "LONG", ind_1m.atr_14, rr_target=2.2, venue="SOLANA_DEX_JUPITER"
            )
            conf = min(0.95, round(0.62 + min(0.18, max(vel_short, 0.0) * 0.015) + min(0.15, ofi_z * 0.05), 3))
            return TradeSignal(
                signal_id=f"MEME-{symbol.replace('/', '')}-{now_ms}",
                symbol=symbol,
                side="LONG",
                strategy_name="DEX_MEME_PUMP_SNIPER",
                confidence=conf,
                entry_price=round(price, prec),
                stop_loss_price=round(sl_p, prec),
                take_profit_price=round(tp_p, prec),
                stop_loss_pct=round(sl_pct, 5),
                take_profit_pct=round(tp_pct, 5),
                reward_risk_ratio=round(rr, 2),
                expected_move_pct=round(tp_pct, 5),
                atr_value=ind_1m.atr_14,
                ofi_zscore=ofi_z,
                vwap_zscore=ind_1m.vwap_zscore,
                rsi_14=ind_1m.rsi_14,
                rvol_10=ind_1m.rvol_10,
                ribbon_state_1m=ind_1m.ribbon_state,
                ribbon_state_5m=ribbon_5m,
                order_type_preference="MARKET_TAKER",
                rationale=(
                    f"Anti-Rug Verified Pump Snipe: {buys_5m}B/{sells_5m}S (5m), LP=${liq_usd/1000:.1f}k, "
                    f"RugCheck={rug_status} ({rug_score:.0f}/100)"
                ),
                timestamp_ms=now_ms,
                venue="SOLANA_DEX_JUPITER",
                predicted_move_bps=round(tp_pct * 10_000.0, 2),
            )

        spread_bps = float(ofi.spread_bps) if ofi else float(getattr(mover, "spread_bps", 2.0) or 2.0)
        # Path A Clean Liquid Quant Filter: reject illiquid wide-spread crypto junk for autonomous scalps
        if venue != "ALPACA_US_EQUITIES" and mover is not None:
            turnover_24h = float(getattr(mover, "turnover_24h_usd", 0.0) or 0.0)
            if turnover_24h > 0 and turnover_24h < 40_000_000.0:
                return None
            if spread_bps > 6.0:
                return None

        ny_orb = self.evaluate_ny_open_5m_orb(ind_1m, df_1m, venue, ofi=ofi) if venue == "ALPACA_US_EQUITIES" else None
        natural = ny_orb or self.evaluate(ind_1m, ind_5m, ofi, venue=venue)
        candidate_sig: Optional[TradeSignal] = natural

        if candidate_sig is None:
            side, predicted_move_bps, conf, pred_rationale = self.predict_microstructure_move_bps(
                ind_1m, ind_5m, ofi, mover=mover
            )

            # Fix Entry-vs-OFI conflict: never open against active L2 Order Flow pressure
            if side == "LONG" and ofi_z < -0.15:
                return None
            if side == "SHORT" and ofi_z > 0.15:
                return None

            hurdle_bps = max(12.0, spread_bps * 2.5 + 8.0) if venue == "ALPACA_US_EQUITIES" else max(24.0, spread_bps * 2.5 + 16.0)
            if conf < self.min_confidence or predicted_move_bps < hurdle_bps:
                return None

            m_tag = str(getattr(mover, "mover_tag", "MICRO_PREDICTION") or "MICRO_PREDICTION")
            news_sent = float(getattr(mover, "news_sentiment", 0.0) or 0.0)
            strat_name = "NEWS_CATALYST_PREDICT" if abs(news_sent) >= 0.45 else f"PRED_{m_tag}"

            sl_p, tp_p, sl_pct, tp_pct, rr = self._compute_sl_tp(
                price, side, ind_1m.atr_14, rr_target=2.0, venue=venue
            )

            candidate_sig = TradeSignal(
                signal_id=f"PRED-{symbol.replace('/', '')}-{now_ms}",
                symbol=symbol,
                side=side,
                strategy_name=strat_name,
                confidence=conf,
                entry_price=round(price, prec),
                stop_loss_price=round(sl_p, prec),
                take_profit_price=round(tp_p, prec),
                stop_loss_pct=round(sl_pct, 5),
                take_profit_pct=round(tp_pct, 5),
                reward_risk_ratio=round(rr, 2),
                expected_move_pct=round(tp_pct, 5),
                atr_value=ind_1m.atr_14,
                ofi_zscore=ofi_z,
                vwap_zscore=ind_1m.vwap_zscore,
                rsi_14=ind_1m.rsi_14,
                rvol_10=ind_1m.rvol_10,
                ribbon_state_1m=ind_1m.ribbon_state,
                ribbon_state_5m=ribbon_5m,
                order_type_preference="LIMIT_MAKER" if self.prefer_limit_maker else "MARKET_TAKER",
                rationale=pred_rationale,
                timestamp_ms=now_ms,
                venue=venue,
                predicted_move_bps=predicted_move_bps,
            )

        if candidate_sig is not None and df_1m is not None:
            rt_cost = (0.0001 + spread_bps / 10_000.0) if venue == "ALPACA_US_EQUITIES" else (0.0009 + spread_bps / 10_000.0)
            tm = evaluate_time_machine_odds(
                df_1m,
                candidate_sig.side,
                candidate_sig.stop_loss_pct,
                candidate_sig.take_profit_pct,
                rt_cost_pct=rt_cost,
            )
            if tm["paths"] >= 20 and not tm["passed"]:
                self._record_tm_refusal(symbol, candidate_sig.strategy_name, tm)
                return None
            candidate_sig.vol_target_scalar = float(tm.get("vol_target_scalar", 1.0) or 1.0)
            if tm["paths"] >= 20:
                candidate_sig.rationale = (
                    f"{candidate_sig.rationale} [TM: TP {tm['target_pct']}%/SL {tm['stop_pct']}% EV {tm['expected_r']:+.2f}R "
                    f"| GJR {tm.get('gjr_vol_1m_pct', 0.25):.2f}%/m VolTgt {candidate_sig.vol_target_scalar:.2f}x "
                    f"| ES5% {tm.get('es_5pct', 0.0):+.2f}%]"
                )

        return candidate_sig
