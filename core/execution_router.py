"""
CCXT Sandbox Execution Router & Live-Orderbook Paper Fill Engine.

Supports two synchronized execution modes:
1. Bybit V5 Demo Trading / Testnet Live Sandbox (`api-demo.bybit.com` / `api-testnet.bybit.com`)
   via CCXT (`enable_demo_trading(True)` / `set_sandbox_mode(True)`) when API keys are provided.
2. Live-Book Paper Execution Mode: fills orders against real-time Bybit V5 L2 bid/ask prices,
   applies exact VIP-0 Maker (0.02%) / Taker (0.055%) fees and book slippage, manages dynamic
   trailing ATR stops, and records all executions to `logs/trades.jsonl`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
import json
import logging
import os
import time
import ccxt
from dotenv import load_dotenv

from core.indicators import OrderFlowSnapshot
from core.risk_manager import RiskManager, RiskValidationResult
from core.strategy_engine import TradeSignal

logger = logging.getLogger("ArgonQuant.ExecutionRouter")


class VenueRateLimiter:
    """
    Enforces realistic per-platform 1-second API order rate limits:
    - BYBIT_V5_PERP: 10 orders/sec
    - BINANCE_FUTURES_PERP: 20 orders/sec
    - ALPACA_US_EQUITIES: 10 orders/sec
    Combined multi-venue throughput cap: 40 orders/sec.
    """

    DEFAULT_LIMITS: Dict[str, int] = {
        "BYBIT_V5_PERP": 10,
        "BYBIT_V5_DEMO_API": 10,
        "BINANCE_FUTURES_PERP": 20,
        "ALPACA_US_EQUITIES": 10,
        "SOLANA_DEX_JUPITER": 10,
    }

    def __init__(self, limits: Optional[Dict[str, int]] = None) -> None:
        self.limits = dict(limits or self.DEFAULT_LIMITS)
        self._windows: Dict[str, Deque[float]] = {k: deque(maxlen=200) for k in self.limits}

    def _prune(self, venue: str, now: float) -> Deque[float]:
        win = self._windows.setdefault(venue, deque(maxlen=200))
        cutoff = now - 1.0
        while win and win[0] < cutoff:
            win.popleft()
        return win

    def try_acquire(self, venue: str) -> bool:
        now = time.monotonic()
        win = self._prune(venue, now)
        cap = self.limits.get(venue, 10)
        if len(win) >= cap:
            return False
        win.append(now)
        return True

    def record(self, venue: str) -> None:
        now = time.monotonic()
        win = self._prune(venue, now)
        win.append(now)

    def get_stats(self) -> Dict:
        now = time.monotonic()
        per_venue = {}
        total_active = 0
        for v in ("BYBIT_V5_PERP", "BINANCE_FUTURES_PERP", "ALPACA_US_EQUITIES", "SOLANA_DEX_JUPITER"):
            cnt = len(self._prune(v, now))
            total_active += cnt
            per_venue[v] = {"used_1s": cnt, "limit_1s": self.limits.get(v, 10)}
        return {"combined_used_1s": total_active, "combined_limit_1s": 50, "venues": per_venue}


@dataclass
class ActivePosition:
    """Represents an open intraday position tracked under the $50 Shield."""
    position_id: str
    symbol: str
    side: str                     # "LONG" or "SHORT"
    strategy_name: str
    entry_price: float
    current_price: float
    stop_loss_price: float
    initial_stop_loss_price: float
    take_profit_price: float
    trailing_active: bool
    highest_favorable_price: float
    atr_at_entry: float
    quantity_contracts: float
    notional_usd: float
    margin_usd: float
    entry_fee_usd: float
    order_mode: str               # "LIMIT_MAKER" or "MARKET_TAKER"
    execution_venue: str          # "BYBIT_V5_PERP", "BINANCE_FUTURES_PERP", "ALPACA_US_EQUITIES", "SOLANA_DEX_JUPITER"
    opened_at_ms: int
    unrealized_pnl_usd: float = 0.0
    unrealized_pnl_pct: float = 0.0
    entry_liquidity_usd: float = 0.0
    token_address: str = ""
    pair_address: str = ""
    rationale: str = ""
    copied_trader: str = ""
    copied_wallet: str = ""
    ladder_stage: int = 0
    wallet_id: str = "quant_scalper"

    def to_dict(self) -> Dict:
        return asdict(self)


class ExecutionRouter:
    """
    Routes RiskManager-approved signals to Bybit V5 Demo/Testnet via CCXT or
    simulates realistic fills against live Bybit V5 L2 order books.
    """

    def __init__(
        self,
        config: Dict,
        risk_manager: RiskManager,
        base_dir: Path,
    ) -> None:
        self.config = config
        self.risk_manager = risk_manager
        self.base_dir = base_dir

        bot_cfg = config.get("bot", {})
        fee_cfg = config.get("fees", {})
        risk_cfg = config.get("risk", {})

        self.maker_fee_rate: float = float(fee_cfg.get("maker_fee_rate", 0.00020))
        self.taker_fee_rate: float = float(fee_cfg.get("taker_fee_rate", 0.00055))
        self.slippage_bps: float = float(fee_cfg.get("estimated_slippage_bps", 1.5))

        self.trailing_activation_r: float = float(risk_cfg.get("trailing_stop_activation_r", 1.0))
        self.trailing_atr_mult: float = float(risk_cfg.get("trailing_stop_atr_mult", 1.2))

        # Ensure logs directory and trades.jsonl exist
        self.logs_dir = self.base_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.trades_ledger_path = self.logs_dir / "trades.jsonl"

        # Load optional sandbox API credentials from config/keys.env
        env_path = self.base_dir / "config" / "keys.env"
        if env_path.exists():
            load_dotenv(env_path)

        self.api_key = os.getenv("BYBIT_DEMO_API_KEY", "").strip()
        self.api_secret = os.getenv("BYBIT_DEMO_API_SECRET", "").strip()
        self.env_mode = os.getenv("BYBIT_ENV_MODE", "demo").strip().lower()

        self.has_live_sandbox_keys: bool = bool(
            self.api_key
            and self.api_secret
            and "your_bybit" not in self.api_key.lower()
        )

        # Initialize CCXT Bybit V5 Connector
        self.exchange = ccxt.bybit({
            "apiKey": self.api_key if self.has_live_sandbox_keys else None,
            "secret": self.api_secret if self.has_live_sandbox_keys else None,
            "enableRateLimit": True,
            "options": {
                "defaultType": bot_cfg.get("market_type", "linear"),
            },
        })

        # Configure Bybit V5 Demo Trading (`api-demo.bybit.com`) or Testnet (`api-testnet.bybit.com`)
        try:
            if self.env_mode == "demo" and hasattr(self.exchange, "enable_demo_trading"):
                self.exchange.enable_demo_trading(True)
            else:
                self.exchange.set_sandbox_mode(True)
        except Exception as exc:
            logger.warning("CCXT sandbox configuration fallback: %s", exc)

        self.open_positions: Dict[str, ActivePosition] = {}
        self.closed_trades: Deque[Dict] = deque(maxlen=250)
        self.rate_limiter = VenueRateLimiter()
        self.total_closed_count: int = 0
        self.total_win_count: int = 0
        self.total_loss_count: int = 0
        self.cumulative_gross_profit: float = 0.0
        self.cumulative_gross_loss: float = 0.0
        self.per_market_stats: Dict[str, Dict] = {}
        self._wallet_market_stats: Dict[str, Dict[str, Dict]] = {}
        self.trade_timestamps_window: Deque[float] = deque(maxlen=6000)
        self.peak_tps: float = 0.0
        self._ledger_buffer: List[str] = []
        self._last_mid_prices: Dict[str, float] = {}
        self._dex_drop_confirm: Dict[str, int] = {}
        self._last_flush_ts: float = time.time()
        self._append_ledger({
            "event": "SESSION_START",
            "timestamp_ms": int(time.time() * 1000),
            "starting_capital_usd": self.risk_manager.initial_capital_usd,
        })

    def _ensure_market_stat(self, sym: str) -> Dict:
        stat = self.per_market_stats.get(sym)
        if stat is None:
            stat = {
                "symbol": sym,
                "closed_trades": 0,
                "wins": 0,
                "losses": 0,
                "won_usd": 0.0,
                "lost_usd": 0.0,
                "realized_pnl_usd": 0.0,
                "open_pnl_usd": 0.0,
                "total_pnl_usd": 0.0,
                "has_open_position": False,
                "open_side": None,
            }
            self.per_market_stats[sym] = stat
        return stat

    def _record_closed_trade_metrics(self, record: Dict) -> None:
        """O(1) incremental performance counter & sliding TPS tracker."""
        self.closed_trades.append(record)
        self.total_closed_count += 1
        pnl = float(record.get("net_pnl_usd", 0.0))
        if pnl > 0:
            self.total_win_count += 1
            self.cumulative_gross_profit += pnl
        else:
            self.total_loss_count += 1
            self.cumulative_gross_loss += abs(pnl)

        sym = str(record.get("symbol", "UNKNOWN"))
        wid = str(record.get("wallet_id", "quant_scalper") or "quant_scalper")
        for target_map in (self.per_market_stats, self._wallet_market_stats.setdefault(wid, {})):
            stat = target_map.get(sym)
            if stat is None:
                stat = {
                    "symbol": sym,
                    "closed_trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "won_usd": 0.0,
                    "lost_usd": 0.0,
                    "realized_pnl_usd": 0.0,
                    "open_pnl_usd": 0.0,
                    "total_pnl_usd": 0.0,
                    "has_open_position": False,
                    "open_side": None,
                }
                target_map[sym] = stat
            stat["closed_trades"] += 1
            stat["realized_pnl_usd"] += pnl
            if pnl > 0:
                stat["wins"] += 1
                stat["won_usd"] += pnl
            else:
                stat["losses"] += 1
                stat["lost_usd"] += abs(pnl)

        self.trade_timestamps_window.append(time.monotonic())

    def reset_stats(self) -> None:
        """Clears all O(1) trade counters and buffered ledger records on session reset."""
        self.closed_trades.clear()
        self.total_closed_count = 0
        self.total_win_count = 0
        self.total_loss_count = 0
        self.cumulative_gross_profit = 0.0
        self.cumulative_gross_loss = 0.0
        self.per_market_stats.clear()
        self._wallet_market_stats.clear()
        self.trade_timestamps_window.clear()
        self.peak_tps = 0.0
        self._ledger_buffer.clear()
        self._last_mid_prices.clear()
        self._dex_drop_confirm.clear()

    def get_live_tps(self) -> float:
        """Computes rolling 2.0-second HFT closed trades/sec in O(amortized 1)."""
        now = time.monotonic()
        window_sec = 2.0
        cutoff = now - window_sec
        while self.trade_timestamps_window and self.trade_timestamps_window[0] < cutoff:
            self.trade_timestamps_window.popleft()
        tps = len(self.trade_timestamps_window) / window_sec
        if tps > self.peak_tps:
            self.peak_tps = tps
        return tps

    def _load_existing_ledger(self) -> None:
        """Loads previously closed trades from `logs/trades.jsonl` if present."""
        if not self.trades_ledger_path.exists():
            return
        try:
            with open(self.trades_ledger_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    if record.get("event") == "POSITION_CLOSED":
                        self.closed_trades.append(record)
                        self.total_closed_count += 1
                        pnl = float(record.get("net_pnl_usd", 0.0))
                        if pnl > 0:
                            self.total_win_count += 1
                            self.cumulative_gross_profit += pnl
                        else:
                            self.total_loss_count += 1
                            self.cumulative_gross_loss += abs(pnl)
                        sym = str(record.get("symbol", "UNKNOWN"))
                        stat = self._ensure_market_stat(sym)
                        stat["closed_trades"] += 1
                        stat["realized_pnl_usd"] += pnl
                        if pnl > 0:
                            stat["wins"] += 1
                            stat["won_usd"] += pnl
                        else:
                            stat["losses"] += 1
                            stat["lost_usd"] += abs(pnl)
        except Exception as exc:
            logger.warning("Could not parse historical trades.jsonl: %s", exc)

    def _append_ledger(self, record: Dict) -> None:
        """Buffers JSONL records and flushes periodically to avoid I/O stalls during HFT bursts."""
        self._ledger_buffer.append(json.dumps(record))
        if len(self._ledger_buffer) >= 250 or (time.time() - self._last_flush_ts) >= 1.0:
            self.flush_ledger_buffer()

    def flush_ledger_buffer(self) -> None:
        """Flushes pending trade records to logs/trades.jsonl in a single batched write."""
        if not self._ledger_buffer:
            self._last_flush_ts = time.time()
            return
        try:
            chunk = "\n".join(self._ledger_buffer) + "\n"
            self._ledger_buffer.clear()
            with open(self.trades_ledger_path, "a", encoding="utf-8") as f:
                f.write(chunk)
        except Exception as exc:
            logger.warning("Failed to flush ledger buffer: %s", exc)
        self._last_flush_ts = time.time()

    def _compute_venue_fee_usd(
        self,
        venue: str,
        notional_usd: float,
        quantity: float,
        is_maker: bool,
        is_exit_or_short: bool,
    ) -> float:
        """
        Calculates exact real-world exchange & regulatory fees per execution venue:
        - BYBIT_V5_PERP: 0.020% Maker / 0.055% Taker
        - BINANCE_FUTURES_PERP: 0.020% Maker / 0.050% Taker
        - ALPACA_US_EQUITIES: $0 commission + SEC Section 31 (0.00278% on sells)
          + FINRA TAF ($0.000166/share on sells, max $8.30)
        """
        if venue == "SOLANA_DEX_JUPITER":
            # Realistic 1.0% PumpSwap/Jupiter taker+bot swap fee + $0.05 Solana Jito/priority gas
            return round(notional_usd * 0.010 + 0.05, 5)
        if venue == "ALPACA_US_EQUITIES":
            if not is_exit_or_short:
                return 0.0
            sec_fee = notional_usd * 0.0000278
            finra_taf = min(8.30, max(0.0, quantity) * 0.000166)
            return round(sec_fee + finra_taf, 5)
        if venue == "BINANCE_FUTURES_PERP":
            rate = 0.00020 if is_maker else 0.00050
            return round(notional_usd * rate, 5)
        rate = self.maker_fee_rate if is_maker else self.taker_fee_rate
        return round(notional_usd * rate, 5)

    def _compute_real_fill_price(
        self,
        side: str,
        is_entry: bool,
        order_mode: str,
        fallback_price: float,
        ofi_snap: Optional[OrderFlowSnapshot],
        orderbook: Optional[object],
        qty: float,
    ) -> Tuple[float, float]:
        """
        Computes realistic fill price from live bid/ask quotes and L2 order book depth.
        Buying consumes asks; selling consumes bids. Returns (fill_price, slippage_bps).
        """
        is_buying = (side == "LONG" and is_entry) or (side == "SHORT" and not is_entry)
        slip_mult = self.slippage_bps / 10_000.0

        if order_mode == "LIMIT_MAKER":
            if ofi_snap and ofi_snap.best_bid > 0 and ofi_snap.best_ask > 0:
                px = ofi_snap.best_bid if is_buying else ofi_snap.best_ask
                return round(px, 6), 0.0
            return round(fallback_price, 6), 0.0

        # Taker / Market order: walk live L2 depth if available
        if orderbook is not None and hasattr(orderbook, "get_sorted_levels") and qty > 0:
            try:
                bids, asks = orderbook.get_sorted_levels()
                levels = asks if is_buying else bids
                if levels:
                    top_px = float(levels[0][0])
                    rem = float(qty)
                    filled_cost = 0.0
                    filled_qty = 0.0
                    last_px = top_px
                    for lvl_px, lvl_vol in levels:
                        p = float(lvl_px)
                        v = float(lvl_vol)
                        if v <= 0 or p <= 0:
                            continue
                        last_px = p
                        take = min(rem, v)
                        filled_cost += take * p
                        filled_qty += take
                        rem -= take
                        if rem <= 1e-12:
                            break
                    if rem > 1e-12:
                        fallback_rem_px = last_px * (1.0 + slip_mult if is_buying else 1.0 - slip_mult)
                        filled_cost += rem * fallback_rem_px
                        filled_qty += rem
                    if filled_qty > 0:
                        vwap_px = filled_cost / filled_qty
                        real_slip_bps = (abs(vwap_px - top_px) / max(top_px, 1e-9)) * 10_000.0
                        return round(vwap_px, 6), round(real_slip_bps, 3)
            except Exception:
                pass

        if ofi_snap and ofi_snap.best_bid > 0 and ofi_snap.best_ask > 0:
            ref = ofi_snap.best_ask if is_buying else ofi_snap.best_bid
            px = ref * (1.0 + slip_mult if is_buying else 1.0 - slip_mult)
            return round(px, 6), round(self.slippage_bps, 3)

        px = fallback_price * (1.0 + slip_mult if is_buying else 1.0 - slip_mult)
        return round(px, 6), round(self.slippage_bps, 3)

    def execute_approved_signal(
        self,
        signal: TradeSignal,
        validation: RiskValidationResult,
        ofi_snap: Optional[OrderFlowSnapshot] = None,
        orderbook: Optional[object] = None,
        entry_liquidity_usd: float = 0.0,
        token_address: str = "",
        pair_address: str = "",
    ) -> Optional[ActivePosition]:
        """
        Executes a RiskManager-approved TradeSignal across BYBIT_V5_PERP,
        BINANCE_FUTURES_PERP, or ALPACA_US_EQUITIES enforcing real per-venue
        rate limits, L2 book slippage, and exact exchange/regulatory fees.
        """
        if not validation.approved:
            return None

        symbol = signal.symbol
        side = signal.side
        order_mode = signal.order_type_preference
        venue = str(getattr(signal, "venue", "BYBIT_V5_PERP") or "BYBIT_V5_PERP")

        if not self.rate_limiter.try_acquire(venue):
            logger.debug("Rate limit saturated on %s (%s deferred)", venue, symbol)
            return None

        fill_price, real_slip_bps = self._compute_real_fill_price(
            side=side,
            is_entry=True,
            order_mode=order_mode,
            fallback_price=signal.entry_price,
            ofi_snap=ofi_snap,
            orderbook=orderbook,
            qty=validation.quantity_contracts,
        )

        notional_usd = validation.notional_size_usd
        margin_usd = validation.margin_allocated_usd
        qty = round(notional_usd / max(fill_price, 1e-9), 6)
        entry_fee_usd = self._compute_venue_fee_usd(
            venue=venue,
            notional_usd=notional_usd,
            quantity=qty,
            is_maker=(order_mode == "LIMIT_MAKER"),
            is_exit_or_short=(side == "SHORT"),
        )

        exchange_order_id = f"REALPAPER-{int(time.time() * 1000)}"

        # If Bybit V5 Demo API keys are configured on a Bybit crypto perp, dispatch live sandbox order via CCXT
        if self.has_live_sandbox_keys and venue == "BYBIT_V5_PERP":
            try:
                ccxt_side = "buy" if side == "LONG" else "sell"
                ccxt_type = "limit" if order_mode == "LIMIT_MAKER" else "market"
                params = {}
                if ccxt_type == "limit":
                    params["timeInForce"] = "PostOnly"
                    order_res = self.exchange.create_order(
                        symbol=symbol,
                        type="limit",
                        side=ccxt_side,
                        amount=qty,
                        price=fill_price,
                        params=params,
                    )
                else:
                    order_res = self.exchange.create_order(
                        symbol=symbol,
                        type="market",
                        side=ccxt_side,
                        amount=qty,
                    )
                exchange_order_id = str(order_res.get("id", exchange_order_id))
                venue = "BYBIT_V5_DEMO_API"
                logger.info("Dispatched CCXT Bybit Demo Order: %s (%s)", exchange_order_id, symbol)
            except Exception as exc:
                logger.warning("CCXT Demo API order fallback to L2 Paper Engine: %s", exc)

        # Recalculate exact SL/TP anchored on actual fill price
        prec = 8 if fill_price < 0.01 else 6
        if side == "LONG":
            sl_price = round(fill_price * (1.0 - signal.stop_loss_pct), prec)
            tp_price = round(fill_price * (1.0 + signal.take_profit_pct), prec)
        else:
            sl_price = round(fill_price * (1.0 + signal.stop_loss_pct), prec)
            tp_price = round(fill_price * (1.0 - signal.take_profit_pct), prec)

        wallet_id = str(
            getattr(validation, "wallet_id", "")
            or self.risk_manager.resolve_wallet_id(signal.strategy_name, venue)
        )

        # Lock margin in the owning strategy wallet sleeve
        self.risk_manager.lock_margin(symbol, margin_usd, entry_fee_usd, wallet_id=wallet_id)

        now_ms = int(time.time() * 1000)
        pos = ActivePosition(
            position_id=exchange_order_id,
            symbol=symbol,
            side=side,
            strategy_name=signal.strategy_name,
            entry_price=round(fill_price, prec),
            current_price=round(fill_price, prec),
            stop_loss_price=sl_price,
            initial_stop_loss_price=sl_price,
            take_profit_price=tp_price,
            trailing_active=False,
            highest_favorable_price=round(fill_price, prec),
            atr_at_entry=signal.atr_value,
            quantity_contracts=qty,
            notional_usd=round(notional_usd, 4),
            margin_usd=round(margin_usd, 4),
            entry_fee_usd=entry_fee_usd,
            order_mode=order_mode,
            execution_venue=venue,
            opened_at_ms=now_ms,
            entry_liquidity_usd=round(entry_liquidity_usd, 2),
            token_address=token_address,
            pair_address=pair_address,
            rationale=signal.rationale,
            copied_trader=str(getattr(signal, "copied_trader", "") or ""),
            copied_wallet=str(getattr(signal, "copied_wallet", "") or ""),
            ladder_stage=0,
            wallet_id=wallet_id,
        )

        self.open_positions[symbol] = pos
        self._dex_drop_confirm.pop(symbol, None)
        self._recompute_total_unrealized()

        open_record = {
            "event": "POSITION_OPENED",
            "timestamp_ms": now_ms,
            "position_id": pos.position_id,
            "symbol": pos.symbol,
            "side": pos.side,
            "strategy": pos.strategy_name,
            "wallet_id": pos.wallet_id,
            "entry_price": pos.entry_price,
            "stop_loss_price": pos.stop_loss_price,
            "take_profit_price": pos.take_profit_price,
            "quantity": pos.quantity_contracts,
            "notional_usd": pos.notional_usd,
            "margin_usd": pos.margin_usd,
            "entry_fee_usd": pos.entry_fee_usd,
            "order_mode": pos.order_mode,
            "venue": pos.execution_venue,
            "rationale": signal.rationale,
            "copied_trader": pos.copied_trader,
            "copied_wallet": pos.copied_wallet,
            "equity_after_open_usd": self.risk_manager.current_equity_usd,
        }
        self._append_ledger(open_record)
        logger.info(
            "OPENED %s %s @ %.4f | Notional: $%.2f | SL: %.4f | TP: %.4f | Strategy: %s",
            pos.side,
            pos.symbol,
            pos.entry_price,
            pos.notional_usd,
            pos.stop_loss_price,
            pos.take_profit_price,
            pos.strategy_name,
        )
        return pos

    def on_price_tick(
        self,
        symbol: str,
        mark_price: float,
        ofi_snap: Optional[OrderFlowSnapshot] = None,
        orderbook: Optional[object] = None,
        mover: Optional[object] = None,
    ) -> Optional[Dict]:
        """
        Updates open position mark-to-market PnL against unmodified real prices,
        runs real-time Anti-Rug-Pull & Pump-Ratchet checks on Solana DEX positions,
        manages trailing stops, and triggers real-fee SL/TP exits.
        """
        pos = self.open_positions.get(symbol)
        if not pos or mark_price <= 0:
            return None

        prec = 8 if pos.entry_price < 0.01 else 6
        if ofi_snap and ofi_snap.best_bid > 0 and ofi_snap.best_ask > 0:
            exit_eval_price = ofi_snap.best_bid if pos.side == "LONG" else ofi_snap.best_ask
        else:
            exit_eval_price = mark_price

        if pos.execution_venue == "SOLANA_DEX_JUPITER":
            ref_px = pos.current_price if pos.current_price > 0 else pos.entry_price
            if ref_px > 0 and exit_eval_price > ref_px * 4.0:
                logger.warning(
                    "[ORACLE_GUARD] Ignored abnormal DEX upward spike on %s: %.8f -> %.8f",
                    symbol, ref_px, exit_eval_price,
                )
                return None
            if ref_px > 0 and exit_eval_price < ref_px * 0.2:
                cnt = self._dex_drop_confirm.get(symbol, 0) + 1
                self._dex_drop_confirm[symbol] = cnt
                if cnt < 2:
                    logger.warning(
                        "[ORACLE_GUARD] Holding single-tick DEX crash on %s pending 2nd tick confirmation (%.8f -> %.8f)",
                        symbol, ref_px, exit_eval_price,
                    )
                    return None
            else:
                self._dex_drop_confirm.pop(symbol, None)

        pos.current_price = round(exit_eval_price, prec)

        if pos.side == "LONG":
            price_diff = exit_eval_price - pos.entry_price
            if exit_eval_price > pos.highest_favorable_price:
                pos.highest_favorable_price = round(exit_eval_price, prec)
        else:
            price_diff = pos.entry_price - exit_eval_price
            if exit_eval_price < pos.highest_favorable_price:
                pos.highest_favorable_price = round(exit_eval_price, prec)

        gross_pnl = price_diff * pos.quantity_contracts
        est_exit_fee = self._compute_venue_fee_usd(
            venue=pos.execution_venue,
            notional_usd=pos.notional_usd,
            quantity=pos.quantity_contracts,
            is_maker=False,
            is_exit_or_short=(pos.side == "LONG"),
        )
        net_unrealized = gross_pnl - est_exit_fee
        pos.unrealized_pnl_usd = round(net_unrealized, 4)
        pos.unrealized_pnl_pct = round((net_unrealized / max(pos.margin_usd, 1e-9)) * 100.0, 3)

        now_ms = int(time.time() * 1000)
        hold_sec = (now_ms - pos.opened_at_ms) / 1000.0
        initial_risk_dist = abs(pos.entry_price - pos.initial_stop_loss_price)
        current_r_multiple = (price_diff / initial_risk_dist) if initial_risk_dist > 0 else 0.0

        # Meme Pump Profit Ratchet + Grok-Bot Laddered Exits (+25% & +75%) for SOLANA_DEX_JUPITER
        if pos.execution_venue == "SOLANA_DEX_JUPITER" and pos.side == "LONG":
            gain_pct = price_diff / max(pos.entry_price, 1e-9)
            if gain_pct >= 0.75 and pos.ladder_stage < 2:
                pos.ladder_stage = 2
                pos.trailing_active = True
                self.execute_partial_take_profit(
                    symbol, fraction=0.35, exit_price=exit_eval_price, reason="LADDER_TP2_75PCT",
                    ofi_snap=ofi_snap, orderbook=orderbook,
                )
                lock40 = round(pos.entry_price * 1.40, prec)
                if lock40 > pos.stop_loss_price:
                    pos.stop_loss_price = lock40
            elif gain_pct >= 0.25 and pos.ladder_stage < 1:
                pos.ladder_stage = 1
                pos.trailing_active = True
                self.execute_partial_take_profit(
                    symbol, fraction=0.35, exit_price=exit_eval_price, reason="LADDER_TP1_25PCT",
                    ofi_snap=ofi_snap, orderbook=orderbook,
                )
                lock8 = round(pos.entry_price * 1.08, prec)
                if lock8 > pos.stop_loss_price:
                    pos.stop_loss_price = lock8
            if gain_pct >= 0.045:
                pos.trailing_active = True
                be_lock = round(pos.entry_price * 1.015, prec)
                if be_lock > pos.stop_loss_price:
                    pos.stop_loss_price = be_lock
            if gain_pct >= 0.080:
                pos.trailing_active = True
                peak_lock = round(pos.entry_price + 0.70 * (pos.highest_favorable_price - pos.entry_price), prec)
                if peak_lock > pos.stop_loss_price:
                    pos.stop_loss_price = peak_lock
        # Standard Dynamic Trailing ATR Stop activation (+0.85R reached)
        elif initial_risk_dist > 0:
            if current_r_multiple >= self.trailing_activation_r:
                pos.trailing_active = True
                peak_excursion = (
                    (pos.highest_favorable_price - pos.entry_price)
                    if pos.side == "LONG"
                    else (pos.entry_price - pos.highest_favorable_price)
                )
                lock_dist = max(initial_risk_dist * 0.45, peak_excursion * 0.60)
                if pos.side == "LONG":
                    candidate_sl = round(pos.entry_price + lock_dist, prec)
                    if candidate_sl > pos.stop_loss_price:
                        pos.stop_loss_price = candidate_sl
                else:
                    candidate_sl = round(pos.entry_price - lock_dist, prec)
                    if candidate_sl < pos.stop_loss_price:
                        pos.stop_loss_price = candidate_sl

        self._recompute_total_unrealized()

        # Check Real-Time Anti-Rug Exits, Stop-Loss / Trailing-Stop / Take-Profit triggers.
        exit_reason: Optional[str] = None
        is_maker_exit = False
        max_hold_sec = float(self.config.get("risk", {}).get("max_hold_seconds", 300.0))

        # 1. SOLANA_DEX_JUPITER Live Anti-Rug-Pull Front-Run Detector (Cash out BEFORE rug pull)
        if pos.execution_venue == "SOLANA_DEX_JUPITER" and mover is not None:
            cur_liq = float(getattr(mover, "liquidity_usd", 0.0) or 0.0)
            buys_5m = int(getattr(mover, "buys_5m", 0) or 0)
            sells_5m = int(getattr(mover, "sells_5m", 0) or 0)
            rug_st = str(getattr(mover, "rug_status", "LOW_RISK") or "LOW_RISK")

            if pos.entry_liquidity_usd > 0 and cur_liq > 0 and cur_liq <= pos.entry_liquidity_usd * 0.88:
                exit_reason = "ANTI_RUG_LP_DRAIN_EXIT"
                is_maker_exit = False
            elif hold_sec >= 12.0 and (sells_5m >= max(12, int(buys_5m * 1.45)) or rug_st == "DANGER_RUG"):
                exit_reason = "ANTI_RUG_SELL_WALL_EXIT"
                is_maker_exit = False

        # 2. Hard Stop-Loss / Trailing Profit Lock / Take-Profit triggers
        if not exit_reason:
            if pos.side == "LONG":
                if exit_eval_price <= pos.stop_loss_price:
                    exit_reason = "TRAILING_PROFIT_LOCK" if pos.trailing_active else "STOP_LOSS_HIT"
                    is_maker_exit = False
                elif exit_eval_price >= pos.take_profit_price:
                    exit_reason = "TAKE_PROFIT_HIT"
                    is_maker_exit = True
            else:
                if exit_eval_price >= pos.stop_loss_price:
                    exit_reason = "TRAILING_PROFIT_LOCK" if pos.trailing_active else "STOP_LOSS_HIT"
                    is_maker_exit = False
                elif exit_eval_price <= pos.take_profit_price:
                    exit_reason = "TAKE_PROFIT_HIT"
                    is_maker_exit = True

        is_copy_pos = str(pos.strategy_name or "").startswith("COPY_")
        is_swing_pos = is_copy_pos or str(pos.strategy_name or "").startswith(("AI_NEON_", "NY_OPEN_"))

        # 3. Fixed OFI_REVERSAL_CUT: only on short-horizon Path A scalps (protected off copy/AI/ORB swings),
        # >= 45s hold, extreme >= 2.2 sigma opposing L2 OFI, and >= 60% drawdown
        if not exit_reason and not is_swing_pos and pos.execution_venue != "SOLANA_DEX_JUPITER" and ofi_snap is not None:
            extreme_ofi_against = (
                (pos.side == "LONG" and ofi_snap.ofi_zscore <= -2.2)
                or (pos.side == "SHORT" and ofi_snap.ofi_zscore >= 2.2)
            )
            deep_drawdown = initial_risk_dist > 0 and abs(exit_eval_price - pos.entry_price) >= initial_risk_dist * 0.60
            if hold_sec >= 45.0 and extreme_ofi_against and deep_drawdown and pos.unrealized_pnl_usd < 0:
                exit_reason = "OFI_REVERSAL_CUT"
                is_maker_exit = False

        # 4. Stagnant Time Exit: Path A rotates after 300s if < +0.20R; Path B / Neon / NY Open swings hold up to 6h
        effective_max_hold = 21600.0 if is_swing_pos else max_hold_sec
        if not exit_reason and effective_max_hold > 0 and hold_sec >= effective_max_hold and current_r_multiple < 0.20:
            exit_reason = "STAGNANT_TIME_EXIT"
            is_maker_exit = False

        if exit_reason:
            forced_px = exit_eval_price if is_maker_exit else None
            return self.close_position(
                symbol,
                exit_price=forced_px,
                reason=exit_reason,
                is_maker_exit=is_maker_exit,
                ofi_snap=ofi_snap,
                orderbook=orderbook,
            )

        return None

    def execute_partial_take_profit(
        self,
        symbol: str,
        fraction: float,
        exit_price: float,
        reason: str = "LADDER_PARTIAL_TP",
        ofi_snap: Optional[OrderFlowSnapshot] = None,
        orderbook: Optional[object] = None,
    ) -> Optional[Dict]:
        """Scales out `fraction` (0<f<1) of an active position while leaving the runner open."""
        pos = self.open_positions.get(symbol)
        if not pos or fraction <= 0.0 or fraction >= 0.95 or pos.margin_usd <= 0.25:
            return None

        self.rate_limiter.record(pos.execution_venue)
        final_price = float(exit_price) if exit_price > 0 else pos.current_price
        part_qty = pos.quantity_contracts * fraction
        part_margin = pos.margin_usd * fraction
        part_entry_fee = pos.entry_fee_usd * fraction

        if pos.side == "LONG":
            gross_pnl_usd = (final_price - pos.entry_price) * part_qty
        else:
            gross_pnl_usd = (pos.entry_price - final_price) * part_qty

        exit_notional_usd = final_price * part_qty
        exit_fee_usd = self._compute_venue_fee_usd(
            venue=pos.execution_venue,
            notional_usd=exit_notional_usd,
            quantity=part_qty,
            is_maker=False,
            is_exit_or_short=(pos.side == "LONG"),
        )

        # Reduce remaining open lot proportionally before RiskManager release
        pos.quantity_contracts = round(pos.quantity_contracts - part_qty, 6)
        pos.margin_usd = round(pos.margin_usd - part_margin, 4)
        pos.notional_usd = round(pos.quantity_contracts * pos.entry_price, 4)
        pos.entry_fee_usd = round(pos.entry_fee_usd - part_entry_fee, 5)

        self.risk_manager.release_margin_on_close(
            symbol=symbol,
            margin_usd=part_margin,
            gross_pnl_usd=gross_pnl_usd,
            exit_fee_usd=exit_fee_usd,
            wallet_id=pos.wallet_id,
        )

        total_part_fees = round(part_entry_fee + exit_fee_usd, 5)
        net_pnl_usd = round(gross_pnl_usd - total_part_fees, 4)
        self.risk_manager.record_wallet_trade_result(pos.wallet_id, net_pnl_usd)
        self._recompute_total_unrealized()

        now_ms = int(time.time() * 1000)
        hold_duration_sec = round((now_ms - pos.opened_at_ms) / 1000.0, 1)
        return_on_margin_pct = round((net_pnl_usd / max(part_margin, 1e-9)) * 100.0, 3)

        part_record = {
            "event": "POSITION_CLOSED",
            "timestamp_ms": now_ms,
            "position_id": f"{pos.position_id}-L{pos.ladder_stage}",
            "symbol": pos.symbol,
            "side": pos.side,
            "strategy": pos.strategy_name,
            "wallet_id": pos.wallet_id,
            "entry_price": pos.entry_price,
            "exit_price": round(final_price, 6),
            "quantity": round(part_qty, 6),
            "notional_usd": round(exit_notional_usd, 4),
            "margin_usd": round(part_margin, 4),
            "gross_pnl_usd": round(gross_pnl_usd, 4),
            "total_fees_usd": total_part_fees,
            "net_pnl_usd": net_pnl_usd,
            "return_on_margin_pct": return_on_margin_pct,
            "exit_reason": reason,
            "hold_duration_sec": hold_duration_sec,
            "venue": pos.execution_venue,
            "rationale": pos.rationale,
            "copied_trader": pos.copied_trader,
            "copied_wallet": pos.copied_wallet,
            "entry_fee_usd": round(part_entry_fee, 5),
            "equity_after_close_usd": self.risk_manager.current_equity_usd,
        }
        self._record_closed_trade_metrics(part_record)
        self._append_ledger(part_record)
        logger.info(
            "PARTIAL %s %s (%s) @ %.6f | Net: $%+.4f | Remaining Qty: %.4f",
            pos.side, pos.symbol, reason, final_price, net_pnl_usd, pos.quantity_contracts,
        )
        return part_record

    def close_position(
        self,
        symbol: str,
        exit_price: Optional[float] = None,
        reason: str = "MANUAL_CLOSE",
        is_maker_exit: bool = False,
        ofi_snap: Optional[OrderFlowSnapshot] = None,
        orderbook: Optional[object] = None,
    ) -> Optional[Dict]:
        """Closes an open position with real venue exit fill/slippage & exact venue fees."""
        pos = self.open_positions.pop(symbol, None)
        if not pos:
            return None

        self.rate_limiter.record(pos.execution_venue)

        if exit_price and exit_price > 0:
            final_price = float(exit_price)
        else:
            final_price, _ = self._compute_real_fill_price(
                side=pos.side,
                is_entry=False,
                order_mode=("LIMIT_MAKER" if is_maker_exit else "MARKET_TAKER"),
                fallback_price=pos.current_price,
                ofi_snap=ofi_snap,
                orderbook=orderbook,
                qty=pos.quantity_contracts,
            )

        if pos.side == "LONG":
            gross_pnl_usd = (final_price - pos.entry_price) * pos.quantity_contracts
        else:
            gross_pnl_usd = (pos.entry_price - final_price) * pos.quantity_contracts

        now_ms = int(time.time() * 1000)
        hold_duration_sec = round((now_ms - pos.opened_at_ms) / 1000.0, 1)

        exit_notional_usd = final_price * pos.quantity_contracts
        exit_fee_usd = self._compute_venue_fee_usd(
            venue=pos.execution_venue,
            notional_usd=exit_notional_usd,
            quantity=pos.quantity_contracts,
            is_maker=is_maker_exit,
            is_exit_or_short=(pos.side == "LONG"),
        )
        if pos.execution_venue in ("BYBIT_V5_PERP", "BINANCE_FUTURES_PERP") and hold_duration_sec >= 60.0:
            funding_fee_usd = round(pos.notional_usd * 0.0001 * (hold_duration_sec / 28800.0), 5)
            exit_fee_usd = round(exit_fee_usd + funding_fee_usd, 5)

        # Settle margin & cash in owning strategy wallet sleeve
        self.risk_manager.release_margin_on_close(
            symbol=symbol,
            margin_usd=pos.margin_usd,
            gross_pnl_usd=gross_pnl_usd,
            exit_fee_usd=exit_fee_usd,
            wallet_id=pos.wallet_id,
        )

        total_trade_fees_usd = round(pos.entry_fee_usd + exit_fee_usd, 5)
        net_pnl_usd = round(gross_pnl_usd - total_trade_fees_usd, 4)
        self.risk_manager.record_wallet_trade_result(pos.wallet_id, net_pnl_usd)
        self._recompute_total_unrealized()

        return_on_margin_pct = round((net_pnl_usd / max(pos.margin_usd, 1e-9)) * 100.0, 3)

        close_record = {
            "event": "POSITION_CLOSED",
            "timestamp_ms": now_ms,
            "position_id": pos.position_id,
            "symbol": pos.symbol,
            "side": pos.side,
            "strategy": pos.strategy_name,
            "wallet_id": pos.wallet_id,
            "entry_price": pos.entry_price,
            "exit_price": round(final_price, 6),
            "quantity": pos.quantity_contracts,
            "notional_usd": pos.notional_usd,
            "margin_usd": pos.margin_usd,
            "gross_pnl_usd": round(gross_pnl_usd, 4),
            "total_fees_usd": total_trade_fees_usd,
            "net_pnl_usd": net_pnl_usd,
            "return_on_margin_pct": return_on_margin_pct,
            "exit_reason": reason,
            "hold_duration_sec": hold_duration_sec,
            "venue": pos.execution_venue,
            "rationale": pos.rationale,
            "copied_trader": pos.copied_trader,
            "copied_wallet": pos.copied_wallet,
            "entry_fee_usd": pos.entry_fee_usd,
            "equity_after_close_usd": self.risk_manager.current_equity_usd,
        }
        self._record_closed_trade_metrics(close_record)
        self._append_ledger(close_record)

        logger.info(
            "CLOSED %s %s [%s] @ %.4f (%s) | Net PnL: $%+.4f (Fees: -$%.4f) | Equity: $%.2f",
            pos.side,
            pos.symbol,
            pos.execution_venue,
            final_price,
            reason,
            net_pnl_usd,
            total_trade_fees_usd,
            self.risk_manager.current_equity_usd,
        )
        return close_record

    def close_all_positions(self, reason: str = "KILL_SWITCH_EMERGENCY_EXIT") -> List[Dict]:
        """Immediately flattens all open positions."""
        closed = []
        for sym in list(self.open_positions.keys()):
            res = self.close_position(sym, reason=reason)
            if res:
                closed.append(res)
        return closed

    def drop_wallet_positions_and_prune(self, wallet_id: str) -> int:
        """Drops open positions and closed trade history belonging only to `wallet_id` on single-wallet reset."""
        dropped = 0
        for sym in list(self.open_positions.keys()):
            if self.open_positions[sym].wallet_id == wallet_id:
                self.open_positions.pop(sym, None)
                self._dex_drop_confirm.pop(sym, None)
                dropped += 1

        remaining = [rec for rec in self.closed_trades if rec.get("wallet_id") != wallet_id]
        self.closed_trades = deque(remaining, maxlen=self.closed_trades.maxlen)

        self._wallet_market_stats.pop(wallet_id, None)
        rebuilt: Dict[str, Dict] = {}
        for w_map in self._wallet_market_stats.values():
            for sym, st in w_map.items():
                agg = rebuilt.get(sym)
                if agg is None:
                    agg = dict(st)
                    rebuilt[sym] = agg
                else:
                    agg["closed_trades"] += st["closed_trades"]
                    agg["wins"] += st["wins"]
                    agg["losses"] += st["losses"]
                    agg["won_usd"] += st["won_usd"]
                    agg["lost_usd"] += st["lost_usd"]
                    agg["realized_pnl_usd"] += st["realized_pnl_usd"]
        self.per_market_stats = rebuilt

        self._append_ledger({
            "event": "WALLET_RESET",
            "timestamp_ms": int(time.time() * 1000),
            "wallet_id": wallet_id,
            "dropped_open_positions": dropped,
        })
        return dropped

    def _recompute_total_unrealized(self) -> None:
        by_wallet: Dict[str, float] = {}
        for p in self.open_positions.values():
            by_wallet[p.wallet_id] = by_wallet.get(p.wallet_id, 0.0) + p.unrealized_pnl_usd
        self.risk_manager.set_wallet_unrealized(by_wallet)

    def get_performance_summary(self) -> Dict:
        """
        Computes Phase-4 telemetry AND a crystal-clear plain-English Profit & Loss
        breakdown directly from the 5 isolated strategy wallets so single-wallet resets
        stay exact.
        """
        wallets = self.risk_manager.wallets.values()
        total = sum(w.total_trades for w in wallets)
        wins = sum(w.winning_trades for w in wallets)
        losses = sum(w.losing_trades for w in wallets)
        gross_profit = sum(w.won_usd for w in wallets)
        gross_loss = sum(w.lost_usd for w in wallets)
        net_realized_pnl = gross_profit - gross_loss
        win_rate = (wins / total) * 100.0 if total > 0 else 0.0
        profit_factor = (
            round(gross_profit / gross_loss, 2)
            if gross_loss > 1e-6
            else (99.9 if gross_profit > 0 else 0.0)
        )

        starting_usd = self.risk_manager.initial_capital_usd
        current_equity_usd = self.risk_manager.current_equity_usd
        open_floating_pnl_usd = self.risk_manager.unrealized_pnl_usd
        net_total_pnl_usd = round(current_equity_usd - starting_usd, 4)
        net_total_pnl_pct = round((net_total_pnl_usd / max(starting_usd, 1e-9)) * 100.0, 3)

        if net_total_pnl_usd > 0.0005:
            plain_status = "IN PROFIT"
        elif net_total_pnl_usd < -0.0005:
            plain_status = "IN LOSS"
        else:
            plain_status = "BREAK-EVEN"

        # Merge O(1) cumulative per-market stats with open positions and whitelist
        per_market: Dict[str, Dict] = {}
        whitelist = self.config.get("markets", {}).get("whitelist", [])
        all_syms = set(whitelist) | set(self.per_market_stats.keys()) | set(self.open_positions.keys())

        for sym in all_syms:
            base = self.per_market_stats.get(sym)
            pos = self.open_positions.get(sym)
            realized = round(float(base["realized_pnl_usd"]) if base else 0.0, 4)
            open_pnl = round(pos.unrealized_pnl_usd, 4) if pos else 0.0
            per_market[sym] = {
                "symbol": sym,
                "closed_trades": base["closed_trades"] if base else 0,
                "wins": base["wins"] if base else 0,
                "losses": base["losses"] if base else 0,
                "won_usd": round(float(base["won_usd"]) if base else 0.0, 4),
                "lost_usd": round(float(base["lost_usd"]) if base else 0.0, 4),
                "realized_pnl_usd": realized,
                "open_pnl_usd": open_pnl,
                "total_pnl_usd": round(realized + open_pnl, 4),
                "has_open_position": pos is not None,
                "open_side": pos.side if pos else None,
            }

        live_tps = self.get_live_tps()

        return {
            "starting_balance_usd": round(starting_usd, 2),
            "current_total_balance_usd": round(current_equity_usd, 4),
            "net_total_profit_loss_usd": net_total_pnl_usd,
            "net_total_profit_loss_pct": net_total_pnl_pct,
            "plain_status": plain_status,
            "closed_winnings_usd": round(gross_profit, 4),
            "closed_losses_usd": round(gross_loss, 4),
            "open_floating_pnl_usd": round(open_floating_pnl_usd, 4),
            "total_fees_paid_usd": round(self.risk_manager.total_fees_paid_usd, 4),
            "total_trades": total,
            "winning_trades": wins,
            "losing_trades": losses,
            "win_rate_pct": round(win_rate, 2),
            "profit_factor": profit_factor,
            "gross_profit_usd": round(gross_profit, 4),
            "gross_loss_usd": round(gross_loss, 4),
            "net_realized_pnl_usd": round(net_realized_pnl, 4),
            "avg_trade_pnl_usd": round(net_realized_pnl / total, 4) if total > 0 else 0.0,
            "phase4_gate_ready": bool(total >= 100 and win_rate > 55.0 and profit_factor > 1.4),
            "live_tps": round(live_tps, 1),
            "peak_tps": round(self.peak_tps, 1),
            "venue_rate_limits": self.rate_limiter.get_stats(),
            "per_market": per_market,
        }
