"""
Risk Management Engine (5 Isolated $50 Strategy Sleeves + Pre-Trade Risk Validator).

Each strategy/venue category trades out of its own isolated $50.00 wallet sleeve so
a losing strategy cannot drain margin, steal slots, or trip circuit breakers for
winning strategies:
1. hyperliquid_whales : Copied Hyperliquid leaderboard whales on crypto perps
2. solana_memes       : 2-wallet consensus Solana swaps (1% + $0.05/side honest DEX fees)
3. stocks_insiders    : Congress, SEC Form-4 insiders & NY Open 5m ORB (4x Reg-T)
4. neon_ai            : Breaking-news AI event-swing setups (NVDA/stocks/crypto)
5. quant_scalper      : Path A OFI/VWAP/GJR-GARCH/Kalman crypto scalps & manual jumps
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import time

from core.strategy_engine import TradeSignal


WALLET_DEFINITIONS = (
    ("hyperliquid_whales", "🐋 Hyperliquid Whales", "Copied Hyperliquid leaderboard whales on crypto perps"),
    ("solana_memes", "🪙 Solana Meme DEX", "2-wallet consensus Solana swaps (1% + $0.05/side honest DEX fees)"),
    ("stocks_insiders", "🏛️ US Stocks & Insiders", "Congress, SEC Form-4 insiders & NY Open 5m ORB (4x Reg-T)"),
    ("neon_ai", "🤖 Gemini 4 Neon AI", "Breaking-news AI event-swing setups (NVDA/stocks/crypto)"),
    ("quant_scalper", "🧠 Quant Scalper", "Path A OFI/VWAP/GJR-GARCH/Kalman crypto scalps & manual jumps"),
)


@dataclass
class WalletSleeve:
    """Isolated $50.00 strategy wallet sleeve with independent margin, fees, PnL, and circuit breaker."""
    wallet_id: str
    label: str
    description: str
    enabled: bool = True
    initial_capital_usd: float = 50.0
    cash_balance_usd: float = 50.0
    locked_margin_usd: float = 0.0
    realized_pnl_usd: float = 0.0
    unrealized_pnl_usd: float = 0.0
    total_fees_paid_usd: float = 0.0
    peak_equity_usd: float = 50.0
    max_drawdown_pct: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    won_usd: float = 0.0
    lost_usd: float = 0.0
    circuit_breaker_triggered_at: Optional[float] = None
    circuit_breaker_reason: str = ""

    @property
    def current_equity_usd(self) -> float:
        return round(self.cash_balance_usd + self.locked_margin_usd + self.unrealized_pnl_usd, 4)

    @property
    def available_margin_usd(self) -> float:
        return round(max(0.0, self.cash_balance_usd), 4)

    def reset(self, initial_cap: float) -> None:
        """Resets wallet balances, stats, and breaker state to `initial_cap` while keeping enabled state."""
        self.initial_capital_usd = float(initial_cap)
        self.cash_balance_usd = float(initial_cap)
        self.locked_margin_usd = 0.0
        self.realized_pnl_usd = 0.0
        self.unrealized_pnl_usd = 0.0
        self.total_fees_paid_usd = 0.0
        self.peak_equity_usd = float(initial_cap)
        self.max_drawdown_pct = 0.0
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.won_usd = 0.0
        self.lost_usd = 0.0
        self.circuit_breaker_triggered_at = None
        self.circuit_breaker_reason = ""

    def to_dict(self) -> Dict:
        eq = self.current_equity_usd
        net_pnl = round(eq - self.initial_capital_usd, 4)
        ret_pct = round((net_pnl / max(self.initial_capital_usd, 1e-9)) * 100.0, 3)
        win_rate = round((self.winning_trades / self.total_trades) * 100.0, 2) if self.total_trades > 0 else 0.0
        return {
            "wallet_id": self.wallet_id,
            "label": self.label,
            "description": self.description,
            "enabled": self.enabled,
            "initial_capital_usd": round(self.initial_capital_usd, 2),
            "cash_balance_usd": round(self.cash_balance_usd, 4),
            "locked_margin_usd": round(self.locked_margin_usd, 4),
            "available_margin_usd": self.available_margin_usd,
            "current_equity_usd": eq,
            "realized_pnl_usd": round(self.realized_pnl_usd, 4),
            "unrealized_pnl_usd": round(self.unrealized_pnl_usd, 4),
            "net_pnl_usd": net_pnl,
            "return_pct": ret_pct,
            "total_fees_paid_usd": round(self.total_fees_paid_usd, 4),
            "peak_equity_usd": round(self.peak_equity_usd, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct * 100.0, 3),
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "won_usd": round(self.won_usd, 4),
            "lost_usd": round(self.lost_usd, 4),
            "win_rate_pct": win_rate,
            "circuit_breaker_active": self.circuit_breaker_triggered_at is not None,
            "circuit_breaker_reason": self.circuit_breaker_reason,
        }


@dataclass
class RiskValidationResult:
    """Result returned by RiskManager.validate_signal()."""
    approved: bool
    reason: str
    symbol: str
    side: str
    entry_price: float
    stop_loss_price: float
    take_profit_price: float
    margin_allocated_usd: float
    notional_size_usd: float
    quantity_contracts: float
    effective_leverage: float
    max_loss_usd: float
    expected_profit_usd: float
    estimated_round_trip_fee_usd: float
    fee_hurdle_pct: float
    reward_risk_ratio: float
    wallet_id: str = "quant_scalper"

    def to_dict(self) -> Dict:
        return asdict(self)


class RiskManager:
    """
    Isolated 5-Sleeve Multi-Portfolio Virtual Ledger & Pre-Trade Risk Validator.
    """

    def __init__(self, config: Dict) -> None:
        self.config = config
        risk_cfg = config.get("risk", {})
        fee_cfg = config.get("fees", {})

        self.sleeve_initial_capital_usd: float = float(risk_cfg.get("initial_capital_usd", 50.00))
        self.sleeve_circuit_breaker_usd: float = float(risk_cfg.get("daily_circuit_breaker_usd", 20.00))
        self.max_positions_per_wallet: int = int(risk_cfg.get("max_positions_per_wallet", 8))

        self.max_capital_per_trade_pct: float = float(risk_cfg.get("max_capital_per_trade_pct", 0.09))
        self.max_leverage: float = float(risk_cfg.get("max_leverage", 10.0))
        self.max_risk_per_trade_pct: float = float(risk_cfg.get("max_risk_per_trade_pct", 0.025))
        self.min_stop_loss_pct: float = float(risk_cfg.get("min_stop_loss_pct", 0.0015))
        self.max_stop_loss_pct: float = float(risk_cfg.get("max_stop_loss_pct", 0.0150))
        self.min_reward_risk_ratio: float = float(risk_cfg.get("min_reward_risk_ratio", 1.6))
        self.daily_max_drawdown_pct: float = float(risk_cfg.get("daily_max_drawdown_pct", 0.20))
        self.max_concurrent_positions: int = int(risk_cfg.get("max_concurrent_positions", 30))
        self.cooldown_seconds_per_symbol: float = float(risk_cfg.get("cooldown_seconds_per_symbol", 3.0))

        self.maker_fee_rate: float = float(fee_cfg.get("maker_fee_rate", 0.00020))
        self.taker_fee_rate: float = float(fee_cfg.get("taker_fee_rate", 0.00055))
        self.round_trip_taker_hurdle: float = float(
            fee_cfg.get("round_trip_taker_hurdle", 2.0 * self.taker_fee_rate)
        )
        self.fee_filter_multiplier: float = float(fee_cfg.get("fee_filter_multiplier", 1.8))
        self.min_expected_move_pct: float = self.round_trip_taker_hurdle * self.fee_filter_multiplier

        # 5 Isolated $50.00 Strategy Sleeves
        self.wallets: Dict[str, WalletSleeve] = {
            wid: WalletSleeve(
                wallet_id=wid,
                label=label,
                description=desc,
                initial_capital_usd=self.sleeve_initial_capital_usd,
                cash_balance_usd=self.sleeve_initial_capital_usd,
                peak_equity_usd=self.sleeve_initial_capital_usd,
            )
            for wid, label, desc in WALLET_DEFINITIONS
        }
        self.initial_capital_usd: float = round(self.sleeve_initial_capital_usd * len(self.wallets), 2)
        self.daily_circuit_breaker_usd: float = round(self.sleeve_circuit_breaker_usd * len(self.wallets), 2)

        # Aggregate Portfolio State (strictly synced across all 5 sleeves)
        self.cash_balance_usd: float = self.initial_capital_usd
        self.locked_margin_usd: float = 0.0
        self.realized_pnl_usd: float = 0.0
        self.unrealized_pnl_usd: float = 0.0
        self.total_fees_paid_usd: float = 0.0
        self.peak_equity_usd: float = self.initial_capital_usd
        self.max_drawdown_pct: float = 0.0

        # Global Circuit Breaker & Kill Switch State
        self.kill_switch_engaged: bool = False
        self.circuit_breaker_triggered_at: Optional[float] = None
        self.circuit_breaker_reason: str = ""
        self.last_trade_time_by_symbol: Dict[str, float] = {}
        self.rejection_log: List[Dict] = []
        self._sync_aggregates()

    def _sync_aggregates(self) -> None:
        self.cash_balance_usd = round(sum(w.cash_balance_usd for w in self.wallets.values()), 4)
        self.locked_margin_usd = round(sum(w.locked_margin_usd for w in self.wallets.values()), 4)
        self.realized_pnl_usd = round(sum(w.realized_pnl_usd for w in self.wallets.values()), 4)
        self.unrealized_pnl_usd = round(sum(w.unrealized_pnl_usd for w in self.wallets.values()), 4)
        self.total_fees_paid_usd = round(sum(w.total_fees_paid_usd for w in self.wallets.values()), 4)
        agg_eq = self.current_equity_usd
        if agg_eq > self.peak_equity_usd:
            self.peak_equity_usd = agg_eq
        dd_pct = (self.peak_equity_usd - agg_eq) / max(self.peak_equity_usd, 1e-9)
        if dd_pct > self.max_drawdown_pct:
            self.max_drawdown_pct = dd_pct

    def resolve_wallet_id(self, strategy_name: str, venue: str = "") -> str:
        """Deterministically routes a trade signal to its isolated $50.00 wallet sleeve."""
        s = str(strategy_name or "").upper()
        v = str(venue or "").upper()
        if s.startswith("AI_NEON_"):
            return "neon_ai"
        if s == "COPY_HYPERLIQUID_WHALE":
            return "hyperliquid_whales"
        if s in ("COPY_SOLANA_WHALE", "DEX_MEME_PUMP_SNIPER") or v == "SOLANA_DEX_JUPITER":
            return "solana_memes"
        if s in ("COPY_SEC_FORM4_INSIDER", "COPY_CONGRESS_STOCK", "NY_OPEN_5M_ORB") or v == "ALPACA_US_EQUITIES":
            return "stocks_insiders"
        return "quant_scalper"

    def reset_wallet(self) -> None:
        """Resets all 5 isolated strategy wallets back to $50.00 USD ($250.00 total) clean state."""
        for w in self.wallets.values():
            w.reset(self.sleeve_initial_capital_usd)
        self.peak_equity_usd = self.initial_capital_usd
        self.max_drawdown_pct = 0.0
        self.kill_switch_engaged = False
        self.circuit_breaker_triggered_at = None
        self.circuit_breaker_reason = ""
        self.last_trade_time_by_symbol.clear()
        self.rejection_log.clear()
        self._sync_aggregates()

    def reset_single_wallet(self, wallet_id: str) -> Dict:
        """Resets one isolated sleeve back to $50.00 without affecting the other 4 wallets."""
        w = self.wallets.get(wallet_id)
        if not w:
            return {"ok": False, "error": f"Unknown wallet '{wallet_id}'"}
        w.reset(self.sleeve_initial_capital_usd)
        self._sync_aggregates()
        self.peak_equity_usd = max(self.current_equity_usd, self.initial_capital_usd)
        return {
            "ok": True,
            "wallet": w.to_dict(),
            "current_equity_usd": self.current_equity_usd,
        }

    def toggle_wallet(self, wallet_id: str) -> Dict:
        """Pauses or resumes trading for a single isolated strategy sleeve."""
        w = self.wallets.get(wallet_id)
        if not w:
            return {"ok": False, "error": f"Unknown wallet '{wallet_id}'"}
        w.enabled = not w.enabled
        return {
            "ok": True,
            "wallet_id": wallet_id,
            "enabled": w.enabled,
            "label": w.label,
        }

    def record_wallet_trade_result(self, wallet_id: str, net_pnl_usd: float) -> None:
        """Attributes closed trade profit/loss cleanly to the owning wallet sleeve."""
        w = self.wallets.get(wallet_id) or self.wallets["quant_scalper"]
        pnl = round(float(net_pnl_usd), 4)
        w.realized_pnl_usd = round(w.realized_pnl_usd + pnl, 4)
        w.total_trades += 1
        if pnl > 0:
            w.winning_trades += 1
            w.won_usd = round(w.won_usd + pnl, 4)
        else:
            w.losing_trades += 1
            w.lost_usd = round(w.lost_usd + abs(pnl), 4)
        self._sync_aggregates()

    def set_wallet_unrealized(self, unrealized_by_wallet: Dict[str, float]) -> None:
        """Updates floating unrealized PnL per wallet sleeve and recomputes portfolio totals."""
        for wid, w in self.wallets.items():
            w.unrealized_pnl_usd = round(float(unrealized_by_wallet.get(wid, 0.0)), 4)
        self._sync_aggregates()

    @property
    def current_equity_usd(self) -> float:
        return round(self.cash_balance_usd + self.locked_margin_usd + self.unrealized_pnl_usd, 4)

    @property
    def available_margin_usd(self) -> float:
        return round(max(0.0, self.cash_balance_usd), 4)

    def check_wallet_circuit_breaker(self, wallet_id: str) -> bool:
        """Evaluates circuit breaker state strictly for one isolated sleeve."""
        if self.kill_switch_engaged:
            return True
        w = self.wallets.get(wallet_id)
        if not w:
            return False

        equity = w.current_equity_usd
        if equity > w.peak_equity_usd:
            w.peak_equity_usd = equity

        dd_pct = (w.peak_equity_usd - equity) / max(w.peak_equity_usd, 1e-9)
        if dd_pct > w.max_drawdown_pct:
            w.max_drawdown_pct = dd_pct

        now = time.time()
        if w.circuit_breaker_triggered_at is not None:
            if now - w.circuit_breaker_triggered_at < 86400:
                return True
            w.circuit_breaker_triggered_at = None
            w.circuit_breaker_reason = ""

        if equity <= self.sleeve_circuit_breaker_usd:
            w.circuit_breaker_triggered_at = now
            w.circuit_breaker_reason = (
                f"{w.label} breaker tripped: Equity ${equity:.2f} <= floor ${self.sleeve_circuit_breaker_usd:.2f}"
            )
            return True
        if dd_pct >= self.daily_max_drawdown_pct:
            w.circuit_breaker_triggered_at = now
            w.circuit_breaker_reason = (
                f"{w.label} breaker tripped: Trailing drawdown {dd_pct * 100:.1f}% >= {self.daily_max_drawdown_pct * 100:.0f}% "
                f"from peak ${w.peak_equity_usd:.2f}"
            )
            return True

        return False

    def any_wallet_breaker_active(self) -> bool:
        return self.kill_switch_engaged or any(
            w.circuit_breaker_triggered_at is not None for w in self.wallets.values()
        )

    def check_circuit_breaker(self) -> bool:
        if self.kill_switch_engaged:
            return True

        for wid in self.wallets:
            self.check_wallet_circuit_breaker(wid)
        self._sync_aggregates()

        enabled_wallets = [w for w in self.wallets.values() if w.enabled]
        if not enabled_wallets:
            return False

        all_tripped = all(w.circuit_breaker_triggered_at is not None for w in enabled_wallets)
        if all_tripped:
            self.circuit_breaker_triggered_at = time.time()
            self.circuit_breaker_reason = "All enabled strategy wallets are currently halted by circuit breakers"
            return True

        self.circuit_breaker_triggered_at = None
        self.circuit_breaker_reason = ""
        return False

    def set_kill_switch(self, active: bool, reason: str = "Manual operator override") -> None:
        self.kill_switch_engaged = active
        self.circuit_breaker_reason = reason if active else ""
        if not active:
            self.circuit_breaker_triggered_at = None

    def unfreeze_circuit_breaker(self, wallet_id: Optional[str] = None) -> Dict:
        """Clears circuit breaker for one wallet (or all wallets + kill switch) and re-anchors peak equity."""
        if wallet_id and wallet_id in self.wallets:
            w = self.wallets[wallet_id]
            w.circuit_breaker_triggered_at = None
            w.circuit_breaker_reason = ""
            w.peak_equity_usd = max(w.current_equity_usd, self.sleeve_circuit_breaker_usd + 1.0)
            self._sync_aggregates()
            return {
                "wallet_id": wallet_id,
                "current_equity_usd": w.current_equity_usd,
                "peak_equity_usd": round(w.peak_equity_usd, 4),
                "circuit_breaker_active": self.check_wallet_circuit_breaker(wallet_id),
            }

        self.kill_switch_engaged = False
        self.circuit_breaker_triggered_at = None
        self.circuit_breaker_reason = ""
        for w in self.wallets.values():
            w.circuit_breaker_triggered_at = None
            w.circuit_breaker_reason = ""
            w.peak_equity_usd = max(w.current_equity_usd, self.sleeve_circuit_breaker_usd + 1.0)
        self._sync_aggregates()
        self.peak_equity_usd = max(self.current_equity_usd, self.daily_circuit_breaker_usd + 1.0)
        return {
            "current_equity_usd": self.current_equity_usd,
            "peak_equity_usd": round(self.peak_equity_usd, 4),
            "circuit_breaker_active": self.check_circuit_breaker(),
        }

    def validate_signal(
        self,
        signal: TradeSignal,
        open_positions: Dict[str, Dict],
        current_spread_bps: float = 1.0,
        size_multiplier: float = 1.0,
    ) -> RiskValidationResult:
        venue = str(getattr(signal, "venue", "BYBIT_V5_PERP") or "BYBIT_V5_PERP")
        wallet_id = self.resolve_wallet_id(signal.strategy_name, venue)
        wallet = self.wallets[wallet_id]

        def reject(reason: str) -> RiskValidationResult:
            entry = {
                "timestamp_ms": int(time.time() * 1000),
                "symbol": signal.symbol,
                "side": signal.side,
                "strategy": signal.strategy_name,
                "wallet_id": wallet_id,
                "reason": reason,
            }
            self.rejection_log.append(entry)
            if len(self.rejection_log) > 100:
                self.rejection_log.pop(0)
            return RiskValidationResult(
                approved=False,
                reason=reason,
                symbol=signal.symbol,
                side=signal.side,
                entry_price=signal.entry_price,
                stop_loss_price=signal.stop_loss_price,
                take_profit_price=signal.take_profit_price,
                margin_allocated_usd=0.0,
                notional_size_usd=0.0,
                quantity_contracts=0.0,
                effective_leverage=0.0,
                max_loss_usd=0.0,
                expected_profit_usd=0.0,
                estimated_round_trip_fee_usd=0.0,
                fee_hurdle_pct=self.min_expected_move_pct,
                reward_risk_ratio=signal.reward_risk_ratio,
                wallet_id=wallet_id,
            )

        if self.kill_switch_engaged:
            return reject(self.circuit_breaker_reason or "Emergency Kill-Switch active")

        if not wallet.enabled:
            return reject(f"Wallet '{wallet.label}' is paused (OFF)")

        if self.check_wallet_circuit_breaker(wallet_id):
            return reject(wallet.circuit_breaker_reason or f"Wallet '{wallet.label}' circuit breaker active")

        if signal.symbol in open_positions:
            return reject(f"Position already open for {signal.symbol}")

        wallet_open_count = 0
        for p in open_positions.values():
            p_wid = p.get("wallet_id") if isinstance(p, dict) else getattr(p, "wallet_id", None)
            if not p_wid:
                p_strat = p.get("strategy_name", "") if isinstance(p, dict) else getattr(p, "strategy_name", "")
                p_ven = p.get("execution_venue", "") if isinstance(p, dict) else getattr(p, "execution_venue", "")
                p_wid = self.resolve_wallet_id(p_strat, p_ven)
            if p_wid == wallet_id:
                wallet_open_count += 1

        if wallet_open_count >= self.max_positions_per_wallet:
            return reject(
                f"Max positions reached for {wallet.label} ({wallet_open_count}/{self.max_positions_per_wallet})"
            )

        if len(open_positions) >= self.max_concurrent_positions:
            return reject(
                f"Max concurrent positions reached ({len(open_positions)}/{self.max_concurrent_positions})"
            )

        is_copy_trade = str(signal.strategy_name or "").startswith("COPY_")
        now = time.time()
        effective_cooldown = 5.0 if is_copy_trade else self.cooldown_seconds_per_symbol
        if effective_cooldown > 0.0:
            last_ts = self.last_trade_time_by_symbol.get(signal.symbol, 0.0)
            if now - last_ts < effective_cooldown:
                rem = round(effective_cooldown - (now - last_ts), 1)
                return reject(f"Symbol cooldown active for {signal.symbol} ({rem}s remaining)")

        if signal.expected_move_pct < self.min_expected_move_pct:
            return reject(
                f"Fee Filter rejected: expected move {signal.expected_move_pct * 100:.3f}% < "
                f"hurdle ({self.min_expected_move_pct * 100:.3f}%)"
            )

        max_allowed_spread = (55.0 if is_copy_trade else 45.0) if venue == "SOLANA_DEX_JUPITER" else 25.0
        if current_spread_bps > max_allowed_spread:
            return reject(f"L2 Bid-Ask spread too wide ({current_spread_bps:.2f} bps)")

        sl_pct = abs(signal.entry_price - signal.stop_loss_price) / max(signal.entry_price, 1e-9)
        tp_pct = abs(signal.take_profit_price - signal.entry_price) / max(signal.entry_price, 1e-9)

        is_swing = str(signal.strategy_name or "").startswith(("AI_NEON_", "NY_OPEN_"))
        venue_min_sl = 0.0012 if venue == "ALPACA_US_EQUITIES" else self.min_stop_loss_pct
        if venue == "SOLANA_DEX_JUPITER":
            venue_max_sl = 0.0850 if is_copy_trade else 0.0500
        elif is_swing:
            venue_max_sl = max(self.max_stop_loss_pct, 0.040)
        elif is_copy_trade:
            venue_max_sl = max(self.max_stop_loss_pct, 0.0250)
        else:
            venue_max_sl = self.max_stop_loss_pct
        if sl_pct > venue_max_sl * 1.001:
            return reject(f"Stop-Loss distance {sl_pct * 100:.2f}% exceeds venue {venue_max_sl * 100:.2f}% cap")
        if sl_pct < venue_min_sl * 0.95:
            return reject(f"Stop-Loss distance {sl_pct * 100:.3f}% tighter than floor")

        rr = tp_pct / max(sl_pct, 1e-9)
        if rr < self.min_reward_risk_ratio - 0.05:
            return reject(f"Asymmetric R:R check failed: {rr:.2f} < minimum {self.min_reward_risk_ratio:.2f}")

        size_mult = max(0.35, min(1.65, float(size_multiplier or 1.0)))
        equity = wallet.current_equity_usd
        per_wallet_pct = max(self.max_capital_per_trade_pct, 0.09)
        max_margin_usd = min(
            equity * per_wallet_pct * size_mult,
            equity * 0.14,
            wallet.available_margin_usd,
        )
        if venue == "SOLANA_DEX_JUPITER":
            max_margin_usd = min(max_margin_usd, equity * 0.10)
        if max_margin_usd < 0.45:
            return reject(
                f"Insufficient available margin in {wallet.label} (${wallet.available_margin_usd:.2f})"
            )

        # Enforce real venue leverage caps: 1x Spot on DEX Meme, 4x Reg-T US Equities, 15x Crypto Perps
        if venue == "SOLANA_DEX_JUPITER":
            venue_leverage_cap = 1.0
        elif venue == "ALPACA_US_EQUITIES":
            venue_leverage_cap = 4.0
        else:
            venue_leverage_cap = 15.0
        allowed_leverage = min(self.max_leverage, venue_leverage_cap)

        # Model exact exchange / regulatory fees + live spread friction
        spread_pct = max(0.0, current_spread_bps) / 10_000.0
        max_leveraged_notional = max_margin_usd * allowed_leverage
        if venue == "SOLANA_DEX_JUPITER":
            # Realistic 1.0% PumpSwap/Jupiter swap fee x2 + $0.05 Jito priority gas x2
            rt_fee_rate = (0.010 * 2.0) + (0.10 / max(max_leveraged_notional, 1.0))
        elif venue == "ALPACA_US_EQUITIES":
            # Zero commission + SEC Section 31 (0.00278% on sell) + FINRA TAF ($0.000166/share on sell)
            rt_fee_rate = 0.0000278 + (0.000166 / max(signal.entry_price, 1e-6))
        elif venue == "BINANCE_FUTURES_PERP":
            entry_r = 0.00020 if signal.order_type_preference == "LIMIT_MAKER" else 0.00050
            exit_r = 0.5 * 0.00020 + 0.5 * 0.00050
            rt_fee_rate = entry_r + exit_r
        else:
            entry_r = self.maker_fee_rate if signal.order_type_preference == "LIMIT_MAKER" else self.taker_fee_rate
            exit_r = 0.5 * self.maker_fee_rate + 0.5 * self.taker_fee_rate
            rt_fee_rate = entry_r + exit_r

        modeled_rt_cost_pct = rt_fee_rate + spread_pct
        if tp_pct <= modeled_rt_cost_pct * 1.8:
            return reject(
                f"Venue Cost Filter ({venue}): TP {tp_pct * 100:.3f}% <= 1.8x RT fee+spread hurdle ({modeled_rt_cost_pct * 180:.3f}%)"
            )

        dollar_risk_budget = max(equity * self.max_risk_per_trade_pct, 0.50) * size_mult
        risk_based_notional = dollar_risk_budget / max(sl_pct + modeled_rt_cost_pct, 1e-9)

        notional_usd = min(risk_based_notional, max_leveraged_notional)
        margin_allocated_usd = max_margin_usd
        effective_leverage = round(notional_usd / max(margin_allocated_usd, 1e-9), 2)

        quantity_contracts = notional_usd / max(signal.entry_price, 1e-9)
        est_fee_usd = notional_usd * rt_fee_rate
        est_total_friction_usd = notional_usd * modeled_rt_cost_pct
        max_loss_usd = notional_usd * sl_pct + est_total_friction_usd
        expected_profit_usd = notional_usd * tp_pct - est_total_friction_usd

        if expected_profit_usd <= est_total_friction_usd * 1.2 or est_total_friction_usd > expected_profit_usd * 0.30:
            return reject(
                f"Net expected profit (${expected_profit_usd:.4f}) <= hurdle vs friction (${est_total_friction_usd:.4f})"
            )

        return RiskValidationResult(
            approved=True,
            reason=f"Approved by {wallet.label} Sleeve",
            symbol=signal.symbol,
            side=signal.side,
            entry_price=round(signal.entry_price, 6),
            stop_loss_price=round(signal.stop_loss_price, 6),
            take_profit_price=round(signal.take_profit_price, 6),
            margin_allocated_usd=round(margin_allocated_usd, 4),
            notional_size_usd=round(notional_usd, 4),
            quantity_contracts=round(quantity_contracts, 6),
            effective_leverage=effective_leverage,
            max_loss_usd=round(max_loss_usd, 4),
            expected_profit_usd=round(expected_profit_usd, 4),
            estimated_round_trip_fee_usd=round(est_fee_usd, 4),
            fee_hurdle_pct=round(self.min_expected_move_pct, 5),
            reward_risk_ratio=round(rr, 2),
            wallet_id=wallet_id,
        )

    def lock_margin(
        self,
        symbol: str,
        margin_usd: float,
        entry_fee_usd: float,
        wallet_id: str = "quant_scalper",
    ) -> None:
        w = self.wallets.get(wallet_id) or self.wallets["quant_scalper"]
        w.cash_balance_usd -= (margin_usd + entry_fee_usd)
        w.locked_margin_usd += margin_usd
        w.total_fees_paid_usd += entry_fee_usd
        self.last_trade_time_by_symbol[symbol] = time.time()
        self._sync_aggregates()

    def release_margin_on_close(
        self,
        symbol: str,
        margin_usd: float,
        gross_pnl_usd: float,
        exit_fee_usd: float,
        wallet_id: str = "quant_scalper",
    ) -> float:
        w = self.wallets.get(wallet_id) or self.wallets["quant_scalper"]
        w.locked_margin_usd = max(0.0, w.locked_margin_usd - margin_usd)
        w.cash_balance_usd += margin_usd + gross_pnl_usd - exit_fee_usd
        w.total_fees_paid_usd += exit_fee_usd
        self.last_trade_time_by_symbol[symbol] = time.time()
        self.check_wallet_circuit_breaker(w.wallet_id)
        self._sync_aggregates()
        return round(gross_pnl_usd - exit_fee_usd, 4)

    def get_telemetry(self) -> Dict:
        equity = self.current_equity_usd
        total_return_pct = ((equity - self.initial_capital_usd) / max(self.initial_capital_usd, 1e-9)) * 100.0
        distance_to_breaker_usd = max(0.0, equity - self.daily_circuit_breaker_usd)
        return {
            "initial_capital_usd": round(self.initial_capital_usd, 2),
            "sleeve_initial_capital_usd": round(self.sleeve_initial_capital_usd, 2),
            "max_positions_per_wallet": self.max_positions_per_wallet,
            "current_equity_usd": round(equity, 4),
            "cash_balance_usd": round(self.cash_balance_usd, 4),
            "locked_margin_usd": round(self.locked_margin_usd, 4),
            "available_margin_usd": round(self.available_margin_usd, 4),
            "realized_pnl_usd": round(self.realized_pnl_usd, 4),
            "unrealized_pnl_usd": round(self.unrealized_pnl_usd, 4),
            "total_fees_paid_usd": round(self.total_fees_paid_usd, 4),
            "total_return_pct": round(total_return_pct, 3),
            "peak_equity_usd": round(self.peak_equity_usd, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct * 100.0, 3),
            "daily_circuit_breaker_usd": round(self.daily_circuit_breaker_usd, 2),
            "distance_to_breaker_usd": round(distance_to_breaker_usd, 4),
            "max_position_cap_usd": round(self.sleeve_initial_capital_usd * max(self.max_capital_per_trade_pct, 0.09), 2),
            "max_leverage": self.max_leverage,
            "max_concurrent_positions": self.max_concurrent_positions,
            "fee_hurdle_pct": round(self.min_expected_move_pct * 100.0, 3),
            "circuit_breaker_active": self.check_circuit_breaker(),
            "any_wallet_breaker_active": self.any_wallet_breaker_active(),
            "kill_switch_engaged": self.kill_switch_engaged,
            "circuit_breaker_reason": self.circuit_breaker_reason,
            "wallets": {wid: w.to_dict() for wid, w in self.wallets.items()},
            "recent_rejections": self.rejection_log[-10:],
        }
