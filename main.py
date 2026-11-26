"""
Argon Quant V5 — Dynamic Full-Market Mover Hopper & News-Catalyst HFT Bot (`main.py`).

Launches:
1. Full-Exchange Dynamic Market Scanner (`core/market_scanner.py`) scanning 400+ Bybit
   Linear USDT pairs + Live Multi-Channel Breaking News & Trending Feeds.
2. Automatic Symbol Hot-Swapping ("Mover Hopper") that jumps out of cold markets
   and into the biggest gainers, dumpers, velocity breakouts, and news catalysts.
3. Bybit V5 Real-Time WebSocket Data Ingestion with dynamic topic subscribe/unsubscribe.
4. 250ms (4 Hz) High-Frequency Strategy & Velocity Rotation Loop.
5. Real-Time Mission Control Web Interface on http://127.0.0.1:8420 (NOT 8080).
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional
import aiohttp
import yaml

try:
    from zoneinfo import ZoneInfo
    _NY_TZ = ZoneInfo("America/New_York")
except Exception:
    _NY_TZ = None

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.ai_analyst import NeonAIAnalyst
from core.copy_trader import CrossAssetCopyTradingEngine, CopyTradeSignal
from core.data_ingestion import MarketDataIngestion
from core.execution_router import ExecutionRouter
from core.market_scanner import DynamicMarketScanner, STOCK_SYMBOL_SET
from core.risk_manager import RiskManager, RiskValidationResult
from core.strategy_engine import StrategyEngine, TradeSignal
from web.server import MissionControlServer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ArgonQuant.Main")


class ArgonTradingOrchestrator:
    """Central high-frequency coordinator for dynamic market-mover hopping, news adaptation, and telemetry."""

    def __init__(self, config: Dict, base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        bot_cfg = config.get("bot", {})

        self.loop_interval_sec: float = float(bot_cfg.get("loop_interval_sec", 0.05))
        self.speed_mode: str = str(bot_cfg.get("speed_mode", "REAL_QUANT_HFT"))
        self.web_host: str = str(bot_cfg.get("web_host", "0.0.0.0"))
        self.web_port: int = int(bot_cfg.get("web_port", 8420))

        self.risk_manager = RiskManager(config)
        self.router = ExecutionRouter(config, self.risk_manager, base_dir)
        self.strategy = StrategyEngine(config)
        self.scanner = DynamicMarketScanner(config)
        self.copy_trader = CrossAssetCopyTradingEngine(config, self.scanner)
        self.ai_analyst = NeonAIAnalyst(config)
        self.ingestion = MarketDataIngestion(config, on_tick_callback=self.on_market_tick)
        self.web_server = MissionControlServer(self, host=self.web_host, port=self.web_port)

        self.bot_running: bool = True
        self.fast_parallel_autopilot: bool = True
        self.path_a_enabled: bool = True
        self.path_b_enabled: bool = True
        self.recent_signals: List[Dict] = []
        self.equity_history: List[Dict] = []
        self.started_at_ms: int = int(time.time() * 1000)
        self._running: bool = False
        self.last_regime_state: Dict = {
            "regime_name": "LOW_VOL_PATIENCE",
            "profitability_index": 25.0,
            "max_orders_per_sec": 40,
            "target_trades_per_sec": 10,
            "hot_frenzy_symbols": [],
            "catalyst_count": 0,
            "social_channels": [],
        }
        self.set_speed_mode(self.speed_mode)

    def set_speed_mode(self, mode: str) -> Dict:
        """
        Switches live trading velocity across 100% real-fee, real-price profiles:
        REAL_QUANT_HFT (10x crypto / 4x US stocks), AGGRESSIVE_SCALP (15x / 4x), CONSERVATIVE_SHIELD (3x).
        """
        mode = mode.upper()
        self.speed_mode = mode
        if mode == "AGGRESSIVE_SCALP":
            self.risk_manager.max_leverage = 15.0
            self.risk_manager.max_concurrent_positions = 30
            self.risk_manager.max_capital_per_trade_pct = 0.12
            self.risk_manager.max_risk_per_trade_pct = 0.035
            self.risk_manager.min_stop_loss_pct = 0.0015
            self.risk_manager.cooldown_seconds_per_symbol = 2.0
            self.strategy.min_sl_pct = 0.0015
            self.strategy.atr_sl_mult = 1.0
            self.config.setdefault("risk", {})["max_hold_seconds"] = 90
            self.loop_interval_sec = 0.05
        elif mode == "CONSERVATIVE_SHIELD":
            self.risk_manager.max_leverage = 3.0
            self.risk_manager.max_concurrent_positions = 15
            self.risk_manager.max_capital_per_trade_pct = 0.07
            self.risk_manager.max_risk_per_trade_pct = 0.015
            self.risk_manager.min_stop_loss_pct = 0.0030
            self.risk_manager.cooldown_seconds_per_symbol = 10.0
            self.strategy.min_sl_pct = 0.0030
            self.strategy.atr_sl_mult = 1.4
            self.config.setdefault("risk", {})["max_hold_seconds"] = 180
            self.loop_interval_sec = 0.25
        else:
            self.speed_mode = "REAL_QUANT_HFT"
            self.risk_manager.max_leverage = 10.0
            self.risk_manager.max_concurrent_positions = 30
            self.risk_manager.max_capital_per_trade_pct = 0.09
            self.risk_manager.max_risk_per_trade_pct = 0.025
            self.risk_manager.min_stop_loss_pct = 0.0015
            self.risk_manager.cooldown_seconds_per_symbol = 45.0
            self.strategy.min_sl_pct = 0.0015
            self.strategy.atr_sl_mult = 1.1
            self.config.setdefault("risk", {})["max_hold_seconds"] = 300
            self.loop_interval_sec = 0.05

        return {
            "speed_mode": self.speed_mode,
            "max_leverage": self.risk_manager.max_leverage,
            "max_concurrent_positions": self.risk_manager.max_concurrent_positions,
        }

    def reset_session(self) -> None:
        """Closes all open trades, resets all 5 wallets ($250 total / $50 each), and clears all stats and logs."""
        self.router.open_positions.clear()
        self.router.reset_stats()
        if self.router.trades_ledger_path.exists():
            try:
                self.router.trades_ledger_path.unlink()
            except Exception:
                pass
        self.risk_manager.reset_wallet()
        self.copy_trader.reset_stats()
        self.ai_analyst.reset_stats()
        self.strategy.time_machine_refusals.clear()
        self.scanner.filtered_rugs_log.clear()
        self.scanner.rotation_history.clear()
        self.recent_signals.clear()
        self.started_at_ms = int(time.time() * 1000)
        self.ingestion.ws_messages_received = 0
        self.equity_history = [
            {"timestamp_ms": self.started_at_ms, "equity_usd": self.risk_manager.initial_capital_usd}
        ]

    def reset_single_wallet(self, wallet_id: str) -> Dict:
        """Resets one isolated $50 strategy wallet sleeve and prunes only its open/closed records."""
        if wallet_id not in self.risk_manager.wallets:
            return {"ok": False, "error": f"Unknown wallet '{wallet_id}'"}
        dropped = self.router.drop_wallet_positions_and_prune(wallet_id)
        res = self.risk_manager.reset_single_wallet(wallet_id)
        self.router._recompute_total_unrealized()
        self.equity_history.append({
            "timestamp_ms": int(time.time() * 1000),
            "equity_usd": self.risk_manager.current_equity_usd,
        })
        if len(self.equity_history) > 200:
            self.equity_history.pop(0)
        return {**res, "dropped_open_positions": dropped}

    def on_market_tick(self, symbol: str) -> None:
        """Called immediately when an L2 orderbook or kline frame arrives for `symbol`."""
        ofi = self.ingestion.orderflow_snapshots.get(symbol)
        ind_1m = self.ingestion.indicators_1m.get(symbol)
        mark_price = ofi.mid_price if ofi else (ind_1m.close if ind_1m else 0.0)
        if mark_price > 0 and symbol in self.router.open_positions:
            ob = self.ingestion.orderbooks.get(symbol)
            mv = self.scanner.get_mover_for_symbol(symbol)
            self.router.on_price_tick(symbol, mark_price, ofi, orderbook=ob, mover=mv)

    def record_signal_event(self, sig: TradeSignal, val: RiskValidationResult) -> None:
        entry = {
            "signal_id": sig.signal_id,
            "timestamp_ms": sig.timestamp_ms,
            "symbol": sig.symbol,
            "side": sig.side,
            "strategy_name": sig.strategy_name,
            "confidence": sig.confidence,
            "entry_price": sig.entry_price,
            "stop_loss_price": sig.stop_loss_price,
            "take_profit_price": sig.take_profit_price,
            "rationale": sig.rationale,
            "approved": val.approved,
            "reason": val.reason,
            "margin_usd": val.margin_allocated_usd,
            "wallet_id": val.wallet_id,
        }
        self.recent_signals.append(entry)
        if len(self.recent_signals) > 100:
            self.recent_signals.pop(0)

    def launch_parallel_wave(self, max_new_trades: int = 8, force_symbols: Optional[List[str]] = None) -> List[Dict]:
        """
        Evaluates active dynamic movers (crypto + US stocks + Solana/DEX meme coins)
        whose live feed is fresh, opening real-fee positions only on verified edge.
        """
        # Launch Path B Copy-Trading signals when path_b_enabled
        if self.bot_running and self.path_b_enabled and force_symbols is None:
            for csig in self.copy_trader.pop_pending_signals():
                asyncio.create_task(self.execute_copy_signal(csig))

        if not self.path_a_enabled and force_symbols is None:
            return []

        now_ms = int(time.time() * 1000)
        candidates: List[tuple[float, TradeSignal]] = []
        mover_by_sym: Dict[str, object] = {}
        pool = force_symbols if force_symbols is not None else self.ingestion.whitelist

        for sym in pool:
            if sym in self.router.open_positions:
                continue
            mv = self.scanner.get_mover_for_symbol(sym)
            sq = self.scanner.stock_quotes_cache.get(sym)
            dq = self.scanner.dex_meme_cache.get(sym)
            if mv is not None:
                mover_by_sym[sym] = mv
                self.ingestion.fast_seed_from_mover(sym, mv, stock_quote=sq, dex_quote=dq)

            last_chg = self.ingestion.last_price_change_ms.get(sym, 0)
            if last_chg > 0 and (now_ms - last_chg) > 300_000 and force_symbols is None:
                if sym in STOCK_SYMBOL_SET and sq and not sq.get("price_changed"):
                    continue

            ind_1m = self.ingestion.indicators_1m.get(sym)
            ind_5m = self.ingestion.indicators_5m.get(sym)
            ofi = self.ingestion.orderflow_snapshots.get(sym)
            if not ind_1m or not ofi:
                continue

            sig = self.strategy.build_best_directional_signal(
                ind_1m,
                ind_5m,
                ofi,
                mover=mv,
                df_1m=self.ingestion.klines_1m.get(sym),
                allow_blind_dex_snipe=(not self.path_b_enabled),
            )
            if sig is None:
                continue
            priority = sig.confidence + ((sig.predicted_move_bps * 0.002) if sig.predicted_move_bps else 0.0)
            candidates.append((priority, sig))

        candidates.sort(key=lambda item: item[0], reverse=True)
        opened: List[Dict] = []

        for _, sig in candidates[:max_new_trades]:
            if len(self.router.open_positions) >= self.risk_manager.max_concurrent_positions:
                break
            ofi = self.ingestion.orderflow_snapshots.get(sig.symbol)
            ob = self.ingestion.orderbooks.get(sig.symbol)
            mv = mover_by_sym.get(sig.symbol) or self.scanner.get_mover_for_symbol(sig.symbol)
            spread_bps = ofi.spread_bps if ofi else 1.5

            size_mult = float(getattr(sig, "vol_target_scalar", 1.0) or 1.0)
            if self.ai_analyst.enabled:
                cached_vet = self.ai_analyst.get_cached_vet(sig.symbol, sig.side)
                if cached_vet is not None:
                    if cached_vet.get("decision") == "VETO":
                        continue
                    size_mult *= float(cached_vet.get("size_multiplier", 1.0) or 1.0)
                else:
                    base_tok = sig.symbol.split("/")[0].lower()
                    headlines = [
                        n.title for n in self.scanner.news_feed[:15]
                        if sig.symbol in (n.matched_symbols or []) or base_tok in n.title.lower()
                    ]
                    quant_summary = {
                        "strategy": sig.strategy_name,
                        "confidence": sig.confidence,
                        "rr": sig.reward_risk_ratio,
                        "ofi_z": sig.ofi_zscore,
                        "rsi": sig.rsi_14,
                        "vol_target_scalar": size_mult,
                    }
                    self.ai_analyst.schedule_background_vet(
                        sig.symbol, sig.side, sig.strategy_name, sig.venue, quant_summary, headlines
                    )

            val = self.risk_manager.validate_signal(
                sig, self.router.open_positions, spread_bps, size_multiplier=size_mult
            )
            self.record_signal_event(sig, val)
            if val.approved:
                pos = self.router.execute_approved_signal(
                    sig,
                    val,
                    ofi,
                    orderbook=ob,
                    entry_liquidity_usd=float(getattr(mv, "liquidity_usd", 0.0) or 0.0) if mv else 0.0,
                    token_address=str(getattr(mv, "token_address", "") or "") if mv else "",
                    pair_address=str((self.scanner.dex_meme_cache.get(sig.symbol) or {}).get("pair_address") or ""),
                )
                if pos:
                    opened.append(pos.to_dict())

        return opened

    async def force_jump_to_top_movers(self) -> Dict:
        """
        Immediately scans all 400+ Bybit markets + live news channels, closes any
        non-top-mover positions, hot-swaps the active radar to the 12 hottest movers
        on the market right now, and opens fresh parallel positions on them.
        """
        await self.scanner.scan_entire_bybit_market()
        await self.scanner.fetch_live_news_channels()

        top_12_movers = [m.symbol for m in self.scanner.all_ranked_movers[: self.scanner.target_active_slots]]
        if not top_12_movers:
            return {"ok": False, "reason": "No movers returned"}

        # Settle positions on symbols that are no longer in the top 12 movers
        closed_old = 0
        for sym in list(self.router.open_positions.keys()):
            if sym not in top_12_movers:
                pos = self.router.open_positions.get(sym)
                if pos:
                    res = self.router.close_position(
                        sym, exit_price=pos.current_price, reason="MOVER_HOP_ROTATION", is_maker_exit=True
                    )
                    if res:
                        closed_old += 1

        new_whitelist, rotations = self.scanner.select_optimal_active_symbols(
            current_whitelist=self.ingestion.whitelist,
            open_position_symbols=set(self.router.open_positions.keys()),
            max_rotations_per_cycle=12,
        )
        await self.ingestion.sync_dynamic_whitelist(new_whitelist, self.scanner.get_mover_for_symbol)
        self.config.setdefault("markets", {})["whitelist"] = list(self.ingestion.whitelist)

        opened = self.launch_parallel_wave(max_new_trades=self.risk_manager.max_concurrent_positions)
        return {
            "ok": True,
            "universe_scanned": self.scanner.total_universe_scanned,
            "active_movers": self.ingestion.whitelist,
            "rotations_count": len(rotations),
            "closed_old_count": closed_old,
            "opened_new_count": len(opened),
        }

    def execute_rapid_burst(self, burst_count: int = 25) -> Dict:
        """
        Evaluates all current top exchange & stock movers against real indicators and live quotes,
        opening real-fill parallel positions on qualifying setups up to slot & venue limits.
        Zero synthetic random fills.
        """
        pool = [mv.symbol for mv in self.scanner.all_ranked_movers[:24]] if self.scanner.all_ranked_movers else list(self.ingestion.whitelist)
        opened = self.launch_parallel_wave(
            max_new_trades=min(burst_count, self.risk_manager.max_concurrent_positions),
            force_symbols=pool,
        )
        return {
            "ok": True,
            "completed": len(opened),
            "wins": 0,
            "losses": 0,
            "net_burst_pnl_usd": 0.0,
            "current_equity_usd": self.risk_manager.current_equity_usd,
        }

    def _update_open_positions_from_real_feeds(self) -> None:
        """
        Updates every open position strictly from live unmodified Bybit WebSocket prices,
        Yahoo Finance US stock quotes, and DexScreener on-chain meme prices + liquidity.
        """
        for sym in list(self.router.open_positions.keys()):
            pos = self.router.open_positions.get(sym)
            if not pos:
                continue
            ofi = self.ingestion.orderflow_snapshots.get(sym)
            ob = self.ingestion.orderbooks.get(sym)
            sq = self.scanner.stock_quotes_cache.get(sym)
            mv = self.scanner.get_mover_for_symbol(sym)
            ind_1m = self.ingestion.indicators_1m.get(sym)

            if pos.execution_venue == "SOLANA_DEX_JUPITER":
                dq = None
                if pos.pair_address:
                    dq = self.scanner.dex_pair_quotes.get(pos.pair_address)
                if not dq and pos.token_address:
                    dq = self.scanner.dex_mint_quotes.get(pos.token_address)
                if not dq:
                    cand = self.scanner.dex_meme_cache.get(sym)
                    if cand and (not pos.token_address or cand.get("token_address") == pos.token_address):
                        dq = cand
                real_px = float(dq["price"]) if (dq and float(dq.get("price", 0.0)) > 0) else pos.current_price
            elif sq and float(sq.get("price", 0.0)) > 0:
                real_px = float(sq["price"])
            elif ofi and ofi.mid_price > 0:
                real_px = float(ofi.mid_price)
            elif ind_1m and ind_1m.close > 0:
                real_px = float(ind_1m.close)
            else:
                real_px = pos.current_price

            if real_px > 0:
                self.router.on_price_tick(sym, real_px, ofi, orderbook=ob, mover=mv)

    async def execute_copy_signal(self, copy_sig: CopyTradeSignal, force: bool = False) -> Optional[Dict]:
        """Executes a verified live Path B copy-trade (Hyperliquid Whale / Solana / Congress / SEC Form-4)."""
        if not force and (not self.bot_running or not self.path_b_enabled or self.risk_manager.check_circuit_breaker()):
            return None
        sym = copy_sig.symbol
        if sym in self.router.open_positions:
            self.copy_trader.mark_signal_status(copy_sig.signal_id, "ALREADY_OPEN")
            return None

        venue = copy_sig.venue
        ofi = self.ingestion.orderflow_snapshots.get(sym)
        ob = self.ingestion.orderbooks.get(sym)
        ind_1m = self.ingestion.indicators_1m.get(sym)
        mv = self.scanner.get_mover_for_symbol(sym)
        price = 0.0
        liq_usd = 0.0
        spread_bps = 2.0

        if venue == "ALPACA_US_EQUITIES":
            if copy_sig.side == "LONG":
                flag = self.copy_trader.sec_8k_red_flags.get(copy_sig.raw_ticker.upper())
                if flag:
                    self.copy_trader.mark_signal_status(copy_sig.signal_id, "BLOCKED_8K")
                    return None
            sq = self.scanner.stock_quotes_cache.get(sym)
            if not sq or (time.time() - float(sq.get("ts") or 0.0)) > 120.0:
                sq = await self.scanner.fetch_single_stock_quote_now(copy_sig.raw_ticker)
            if sq and float(sq.get("price") or 0.0) > 0:
                price = float(sq["price"])
                spread_bps = float(sq.get("spread_bps") or 1.8)
            else:
                price = float(copy_sig.price or 0.0)
            if mv is not None:
                self.ingestion.fast_seed_from_mover(sym, mv, stock_quote=sq)
                ofi = self.ingestion.orderflow_snapshots.get(sym)
                ind_1m = self.ingestion.indicators_1m.get(sym)
        elif venue == "SOLANA_DEX_JUPITER":
            dq = None
            if copy_sig.pair_address:
                dq = self.scanner.dex_pair_quotes.get(copy_sig.pair_address)
            if not dq and copy_sig.token_address:
                dq = self.scanner.dex_mint_quotes.get(copy_sig.token_address)
            if not dq:
                cand = self.scanner.dex_meme_cache.get(sym)
                if cand and (not copy_sig.token_address or cand.get("token_address") == copy_sig.token_address):
                    dq = cand
            if dq and float(dq.get("price") or 0.0) > 0:
                price = float(dq["price"])
                liq_usd = float(dq.get("liquidity_usd") or 0.0)
                spread_bps = float(dq.get("spread_bps") or 12.0)
            else:
                price = float(copy_sig.price or 0.0)
                liq_usd = 35_000.0
                spread_bps = 15.0
            if mv is not None:
                self.ingestion.fast_seed_from_mover(sym, mv, dex_quote=dq)
                ofi = self.ingestion.orderflow_snapshots.get(sym)
                ind_1m = self.ingestion.indicators_1m.get(sym)
        else:
            if sym not in self.ingestion.whitelist:
                new_wl = list(self.ingestion.whitelist) + [sym]
                await self.ingestion.sync_dynamic_whitelist(new_wl[:20], self.scanner.get_mover_for_symbol)
            ofi = self.ingestion.orderflow_snapshots.get(sym)
            ob = self.ingestion.orderbooks.get(sym)
            ind_1m = self.ingestion.indicators_1m.get(sym)
            if ofi and ofi.mid_price > 0:
                price = float(ofi.mid_price)
                spread_bps = float(ofi.spread_bps or 1.5)
            elif ind_1m and ind_1m.close > 0:
                price = float(ind_1m.close)
            elif mv and mv.last_price > 0:
                price = float(mv.last_price)
            else:
                price = float(copy_sig.price or 0.0)

        if price <= 0.0:
            self.copy_trader.mark_signal_status(copy_sig.signal_id, "NO_LIVE_PRICE")
            return None

        atr_val = float(ind_1m.atr_14) if (ind_1m and ind_1m.atr_14 > 0) else price * 0.005
        prec = 8 if price < 0.01 else 6
        if venue == "SOLANA_DEX_JUPITER":
            sl_pct = 0.080
            tp_pct = 1.200
        elif venue == "ALPACA_US_EQUITIES":
            raw_sl = (atr_val * 1.6) / max(price, 1e-9)
            sl_pct = min(max(raw_sl, 0.004), 0.020)
            tp_pct = round(sl_pct * 2.4, 5)
        else:
            raw_sl = (atr_val * 1.5) / max(price, 1e-9)
            sl_pct = min(max(raw_sl, 0.004), 0.022)
            tp_pct = round(sl_pct * 2.4, 5)

        if copy_sig.side == "LONG":
            sl_p = round(price * (1.0 - sl_pct), prec)
            tp_p = round(price * (1.0 + tp_pct), prec)
        else:
            sl_p = round(price * (1.0 + sl_pct), prec)
            tp_p = round(price * (1.0 - tp_pct), prec)

        sig = TradeSignal(
            signal_id=copy_sig.signal_id,
            symbol=sym,
            side=copy_sig.side,
            strategy_name=f"COPY_{copy_sig.source_type}",
            confidence=copy_sig.confidence,
            entry_price=round(price, prec),
            stop_loss_price=sl_p,
            take_profit_price=tp_p,
            stop_loss_pct=round(sl_pct, 5),
            take_profit_pct=round(tp_pct, 5),
            reward_risk_ratio=round(tp_pct / max(sl_pct, 1e-9), 2),
            expected_move_pct=round(tp_pct, 5),
            atr_value=atr_val,
            ofi_zscore=ofi.ofi_zscore if ofi else 0.0,
            vwap_zscore=ind_1m.vwap_zscore if ind_1m else 0.0,
            rsi_14=ind_1m.rsi_14 if ind_1m else 50.0,
            rvol_10=ind_1m.rvol_10 if ind_1m else 1.0,
            ribbon_state_1m=ind_1m.ribbon_state if ind_1m else "COPY_MIRROR",
            ribbon_state_5m="COPY_MIRROR",
            order_type_preference="MARKET_TAKER" if venue == "SOLANA_DEX_JUPITER" else "LIMIT_MAKER",
            rationale=copy_sig.rationale,
            timestamp_ms=int(time.time() * 1000),
            venue=venue,
            predicted_move_bps=round(tp_pct * 10_000.0, 2),
            copied_trader=copy_sig.trader_name,
            copied_wallet=copy_sig.trader_id,
        )

        val = self.risk_manager.validate_signal(sig, self.router.open_positions, spread_bps)
        self.record_signal_event(sig, val)
        if not val.approved:
            self.copy_trader.mark_signal_status(copy_sig.signal_id, f"SKIPPED: {val.reason[:28]}")
            return None

        pos = self.router.execute_approved_signal(
            sig,
            val,
            ofi,
            orderbook=ob,
            entry_liquidity_usd=liq_usd,
            token_address=copy_sig.token_address,
            pair_address=copy_sig.pair_address or str((dq or {}).get("pair_address") or "") if venue == "SOLANA_DEX_JUPITER" else "",
        )
        if pos:
            self.copy_trader.mark_signal_status(copy_sig.signal_id, "AUTO_COPIED")
            return pos.to_dict()
        return None

    async def execute_ai_catalyst(self, cat: Dict) -> Optional[Dict]:
        """Executes a Gemini 4 Neon breaking-news catalyst setup with event-swing stops/targets."""
        if not self.bot_running or not self.ai_analyst.enabled or self.risk_manager.check_circuit_breaker():
            return None
        sym = str(cat.get("symbol", "")).strip()
        side = str(cat.get("side", "")).strip().upper()
        if not sym or side not in ("LONG", "SHORT") or sym in self.router.open_positions:
            return None

        base_t = sym.split("/")[0].upper()
        mv = self.scanner.get_mover_for_symbol(sym)
        ofi = self.ingestion.orderflow_snapshots.get(sym)
        ob = self.ingestion.orderbooks.get(sym)
        ind_1m = self.ingestion.indicators_1m.get(sym)
        price = 0.0
        spread_bps = 2.0
        venue = "BINANCE_FUTURES_PERP"

        if sym in STOCK_SYMBOL_SET or (not mv and sym not in self.ingestion.orderflow_snapshots and base_t.isalpha() and len(base_t) <= 5):
            venue = "ALPACA_US_EQUITIES"
            if sym not in STOCK_SYMBOL_SET:
                sym = self.scanner.register_dynamic_stock_ticker(base_t, base_t)
            sq = self.scanner.stock_quotes_cache.get(sym)
            if not sq or (time.time() - float(sq.get("ts") or 0.0)) > 60.0:
                sq = await self.scanner.fetch_single_stock_quote_now(base_t)
            if sq and float(sq.get("price") or 0.0) > 0:
                price = float(sq["price"])
                spread_bps = float(sq.get("spread_bps") or 2.0)
                if mv is not None:
                    self.ingestion.fast_seed_from_mover(sym, mv, stock_quote=sq)
                    ofi = self.ingestion.orderflow_snapshots.get(sym)
                    ind_1m = self.ingestion.indicators_1m.get(sym)
        else:
            if mv and getattr(mv, "venue", ""):
                venue = str(mv.venue)
            if sym not in self.ingestion.whitelist:
                new_wl = list(self.ingestion.whitelist) + [sym]
                await self.ingestion.sync_dynamic_whitelist(new_wl[:20], self.scanner.get_mover_for_symbol)
            ofi = self.ingestion.orderflow_snapshots.get(sym)
            ob = self.ingestion.orderbooks.get(sym)
            ind_1m = self.ingestion.indicators_1m.get(sym)
            if ofi and ofi.mid_price > 0:
                price = float(ofi.mid_price)
                spread_bps = float(ofi.spread_bps or 1.8)
            elif ind_1m and ind_1m.close > 0:
                price = float(ind_1m.close)
            elif mv and mv.last_price > 0:
                price = float(mv.last_price)

        if price <= 0.0:
            return None

        hold_mode = str(cat.get("hold_mode", "EVENT_SWING")).upper()
        sl_pct = 0.025 if hold_mode == "EVENT_SWING" else 0.012
        tp_pct = 0.150 if hold_mode == "EVENT_SWING" else 0.036
        prec = 8 if price < 0.01 else 6
        sl_p = round(price * (1.0 - sl_pct if side == "LONG" else 1.0 + sl_pct), prec)
        tp_p = round(price * (1.0 + tp_pct if side == "LONG" else 1.0 - tp_pct), prec)
        atr_val = float(ind_1m.atr_14) if (ind_1m and ind_1m.atr_14 > 0) else price * 0.008
        conv = float(cat.get("conviction", 0.78) or 0.78)

        sig = TradeSignal(
            signal_id=f"NEON-{base_t}-{int(time.time() * 1000)}",
            symbol=sym,
            side=side,
            strategy_name="AI_NEON_CATALYST_SWING",
            confidence=conv,
            entry_price=round(price, prec),
            stop_loss_price=sl_p,
            take_profit_price=tp_p,
            stop_loss_pct=sl_pct,
            take_profit_pct=tp_pct,
            reward_risk_ratio=round(tp_pct / sl_pct, 2),
            expected_move_pct=tp_pct,
            atr_value=atr_val,
            ofi_zscore=ofi.ofi_zscore if ofi else 0.0,
            vwap_zscore=ind_1m.vwap_zscore if ind_1m else 0.0,
            rsi_14=ind_1m.rsi_14 if ind_1m else 50.0,
            rvol_10=ind_1m.rvol_10 if ind_1m else 1.2,
            ribbon_state_1m=ind_1m.ribbon_state if ind_1m else "NEON_EVENT",
            ribbon_state_5m="NEON_EVENT",
            order_type_preference="MARKET_TAKER",
            rationale=f"Gemini 4 Neon ({hold_mode}): {cat.get('thesis', '')}",
            timestamp_ms=int(time.time() * 1000),
            venue=venue,
            predicted_move_bps=round(tp_pct * 10_000.0, 2),
        )
        size_mult = min(1.5, max(0.8, conv * 1.4))
        val = self.risk_manager.validate_signal(sig, self.router.open_positions, spread_bps, size_multiplier=size_mult)
        self.record_signal_event(sig, val)
        if not val.approved:
            return None
        pos = self.router.execute_approved_signal(
            sig,
            val,
            ofi,
            orderbook=ob,
            entry_liquidity_usd=float(getattr(mv, "liquidity_usd", 0.0) or 0.0) if mv else 0.0,
            token_address=str(getattr(mv, "token_address", "") or "") if mv else "",
        )
        return pos.to_dict() if pos else None

    async def ai_catalyst_loop(self) -> None:
        """Evaluates unseen Yahoo Finance, CNBC, SEC & crypto headlines with Gemini 4 Neon every 45s."""
        await asyncio.sleep(8.0)
        while self._running:
            try:
                if self.bot_running and self.ai_analyst.enabled and self.scanner.news_feed:
                    allowed = list(dict.fromkeys([m.symbol for m in self.scanner.all_ranked_movers[:25]] + list(STOCK_SYMBOL_SET)))
                    await self.ai_analyst.evaluate_breaking_news(
                        list(self.scanner.news_feed[:15]),
                        allowed_symbols=allowed,
                    )
                    for cat in self.ai_analyst.pop_pending_catalysts():
                        await self.execute_ai_catalyst(cat)
                await asyncio.sleep(45.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Neon AI catalyst loop warning: %s", exc)
                await asyncio.sleep(15.0)

    async def copy_trading_loop(self) -> None:
        """
        Path B continuous live intelligence loop:
        - Hyperliquid Top Whale Leaderboard every 600s & live positions/fills every 8s
        - Solana on-chain RPC smart-money swap decoder every 15s
        - U.S. Congress + SEC EDGAR Form-4 insiders every 90s
        """
        last_hl_lb = 0.0
        last_hl_poll = 0.0
        last_sol_poll = 0.0
        last_insider_poll = 0.0
        async with aiohttp.ClientSession() as session:
            while self._running:
                try:
                    now_s = time.time()
                    if (now_s - last_hl_lb) >= 600.0 or not self.copy_trader.hyperliquid_whales:
                        last_hl_lb = now_s
                        await self.copy_trader.refresh_hyperliquid_leaderboard(session)

                    if (now_s - last_hl_poll) >= 6.0 and (self.copy_trader.hyperliquid_whales or self.copy_trader.custom_wallets):
                        last_hl_poll = now_s
                        await self.copy_trader.poll_hyperliquid_whales(session)

                    if (now_s - last_sol_poll) >= 12.0:
                        last_sol_poll = now_s
                        await self.copy_trader.poll_solana_smart_money(session, self.router.open_positions)

                    if (now_s - last_insider_poll) >= 90.0:
                        last_insider_poll = now_s
                        await self.copy_trader.poll_congress_and_sec_insiders(session)

                    await asyncio.sleep(2.0)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.warning("CopyTrading loop warning: %s", exc)
                    await asyncio.sleep(5.0)

    async def dynamic_market_and_news_loop(self) -> None:
        """
        Polls live Yahoo Finance 1m US stocks every 3s, DexScreener/Pump.fun + RugCheck every 4s,
        scans all 800+ crypto markets every 6s, and updates X/Telegram//biz//News every 20s.
        """
        last_news_poll = 0.0
        last_full_scan = 0.0
        last_stock_poll = 0.0
        last_dex_poll = 0.0
        while self._running:
            try:
                now_s = time.time()

                # Poll live US equities every 3.0s and refresh their real 1m OHLCV indicators
                if (now_s - last_stock_poll) >= 3.0:
                    last_stock_poll = now_s
                    quotes = await self.scanner.poll_live_stocks_only()
                    for sym, sq in quotes.items():
                        if sym in self.ingestion.whitelist or sym in self.router.open_positions:
                            mv = self.scanner.get_mover_for_symbol(sym)
                            if mv is not None:
                                self.ingestion.fast_seed_from_mover(sym, mv, stock_quote=sq)

                # Poll DexScreener / Pump.fun / GeckoTerminal + RugCheck every 4.0s
                if (now_s - last_dex_poll) >= 4.0:
                    last_dex_poll = now_s
                    open_syms = set(self.router.open_positions.keys())
                    dex_quotes = await self.scanner.poll_dex_and_pumpfun_movers(open_symbols=open_syms)
                    for sym, dq in dex_quotes.items():
                        if sym in self.ingestion.whitelist or sym in open_syms:
                            mv = self.scanner.get_mover_for_symbol(sym)
                            if mv is not None:
                                self.ingestion.fast_seed_from_mover(sym, mv, dex_quote=dq)

                if (now_s - last_full_scan) >= self.scanner.scan_interval_sec:
                    last_full_scan = now_s
                    await self.scanner.scan_entire_bybit_market()

                    if self.scanner.dynamic_hopping_enabled:
                        new_whitelist, rotations = self.scanner.select_optimal_active_symbols(
                            current_whitelist=self.ingestion.whitelist,
                            open_position_symbols=set(self.router.open_positions.keys()),
                            max_rotations_per_cycle=4,
                        )
                        if rotations or set(new_whitelist) != set(self.ingestion.whitelist):
                            await self.ingestion.sync_dynamic_whitelist(new_whitelist, self.scanner.get_mover_for_symbol)
                            self.config.setdefault("markets", {})["whitelist"] = list(self.ingestion.whitelist)
                            logger.info(
                                "Dynamic Mover Hop: Rotated %d symbols -> Active Radar: %s",
                                len(rotations),
                                self.ingestion.whitelist,
                            )

                if (now_s - last_news_poll) >= self.scanner.news_interval_sec:
                    await self.scanner.fetch_live_news_channels()
                    last_news_poll = now_s

                await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Dynamic scanner loop warning: %s", exc)
                await asyncio.sleep(3.0)

    async def strategy_evaluation_loop(self) -> None:
        """High-frequency 20 Hz real-price evaluation loop across crypto, US stocks & Solana meme DEX."""
        self._running = True
        logger.info(
            "Real Multi-Venue Quant Engine active (%s | max %d parallel trades @ %.0fx | %.0fms loop | 50 orders/s cap)...",
            self.speed_mode,
            self.risk_manager.max_concurrent_positions,
            self.risk_manager.max_leverage,
            self.loop_interval_sec * 1000.0,
        )

        await asyncio.sleep(0.5)
        if self.bot_running and self.fast_parallel_autopilot:
            self.launch_parallel_wave(max_new_trades=self.risk_manager.max_concurrent_positions)

        last_flush_s = time.time()
        last_wave_s = 0.0
        last_equity_sample_s = 0.0
        last_eod_check_s = 0.0

        while self._running:
            try:
                now_s = time.time()

                if self.bot_running and not self.risk_manager.check_circuit_breaker():
                    # 0. Process Path B Copy-Trade exits & entries immediately without blocking 20 Hz ticks
                    for exit_sym, exit_wallet, exit_reason in self.copy_trader.pop_pending_exits():
                        pos = self.router.open_positions.get(exit_sym)
                        if pos and (not exit_wallet or pos.copied_wallet == exit_wallet):
                            self.router.close_position(
                                exit_sym, exit_price=pos.current_price, reason=exit_reason, is_maker_exit=False
                            )

                    if self.path_b_enabled:
                        for csig in self.copy_trader.pop_pending_signals():
                            asyncio.create_task(self.execute_copy_signal(csig))

                    # 1. Tick all open parallel positions at 20 Hz against 100% real unmodified feeds
                    self._update_open_positions_from_real_feeds()

                    # 1b. Pre-close US equities EOD flatten (15:55–16:00 ET) for non-copy positions
                    if (now_s - last_eod_check_s) >= 5.0:
                        last_eod_check_s = now_s
                        if _NY_TZ is not None:
                            now_ny = datetime.now(_NY_TZ)
                        else:
                            now_utc = datetime.now(timezone.utc)
                            # Fallback US DST heuristic (Mar-Nov EDT UTC-4, else EST UTC-5)
                            offset_h = -4 if 3 <= now_utc.month <= 10 else -5
                            now_ny = now_utc.astimezone(timezone(timedelta(hours=offset_h)))
                        if now_ny.weekday() < 5 and now_ny.hour == 15 and now_ny.minute >= 55:
                            for eq_sym, eq_pos in list(self.router.open_positions.items()):
                                if (
                                    eq_pos.execution_venue == "ALPACA_US_EQUITIES"
                                    and not str(eq_pos.strategy_name or "").startswith("COPY_")
                                ):
                                    self.router.close_position(
                                        eq_sym,
                                        exit_price=eq_pos.current_price,
                                        reason="EOD_STOCK_FLATTEN_1555ET",
                                        is_maker_exit=False,
                                    )

                    # 2. Compute live market regime from real velocity, OFI & catalysts
                    self.last_regime_state = self.scanner.compute_regime_state(
                        speed_mode=self.speed_mode,
                        orderflow_map=self.ingestion.orderflow_snapshots,
                    )

                    # 3. Evaluate new Path A predictive setups every 250ms (isolated quant_scalper sleeve up to 8 slots)
                    quant_open = sum(
                        1 for p in self.router.open_positions.values() if p.wallet_id == "quant_scalper"
                    )
                    if (
                        self.path_a_enabled
                        and self.fast_parallel_autopilot
                        and (now_s - last_wave_s) >= 0.25
                        and quant_open < self.risk_manager.max_positions_per_wallet
                        and len(self.router.open_positions) < self.risk_manager.max_concurrent_positions
                    ):
                        last_wave_s = now_s
                        needed = min(
                            self.risk_manager.max_positions_per_wallet - quant_open,
                            self.risk_manager.max_concurrent_positions - len(self.router.open_positions),
                        )
                        if needed > 0:
                            self.launch_parallel_wave(max_new_trades=needed)

                # Flush ledger buffer every 1.0s
                if (now_s - last_flush_s) >= 1.0:
                    last_flush_s = now_s
                    self.router.flush_ledger_buffer()

                # Sample equity curve at 4 Hz
                if (now_s - last_equity_sample_s) >= 0.25:
                    last_equity_sample_s = now_s
                    self.equity_history.append({
                        "timestamp_ms": int(now_s * 1000),
                        "equity_usd": self.risk_manager.current_equity_usd,
                    })
                    if len(self.equity_history) > 200:
                        self.equity_history.pop(0)

                await asyncio.sleep(self.loop_interval_sec)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Strategy loop exception: %s", exc)
                await asyncio.sleep(0.25)

    def get_dashboard_payload(self) -> Dict:
        """Builds real-time telemetry state for the Mission Control Web UI."""
        orderbooks_dict = {}
        for sym in self.ingestion.whitelist:
            ob = self.ingestion.orderbooks.get(sym)
            if ob:
                bids, asks = ob.get_sorted_levels()
                orderbooks_dict[sym] = {"bids": bids[:8], "asks": asks[:8]}

        perf = self.router.get_performance_summary()
        return {
            "timestamp_ms": int(time.time() * 1000),
            "uptime_sec": round((int(time.time() * 1000) - self.started_at_ms) / 1000.0, 1),
            "bot_running": self.bot_running,
            "path_a_enabled": self.path_a_enabled,
            "path_b_enabled": self.path_b_enabled,
            "copy_trading": self.copy_trader.get_telemetry(),
            "ai_analyst": self.ai_analyst.get_telemetry(),
            "speed_mode": self.speed_mode,
            "ws_connected": self.ingestion.ws_connected,
            "ws_messages_received": self.ingestion.ws_messages_received,
            "has_live_sandbox_keys": self.router.has_live_sandbox_keys,
            "fast_parallel_autopilot": self.fast_parallel_autopilot,
            "live_tps": perf.get("live_tps", 0.0),
            "peak_tps": perf.get("peak_tps", 0.0),
            "regime_state": self.last_regime_state,
            "whitelist": self.ingestion.whitelist,
            "scanner": self.scanner.get_telemetry(),
            "risk": self.risk_manager.get_telemetry(),
            "performance": perf,
            "indicators_1m": {k: v.to_dict() for k, v in self.ingestion.indicators_1m.items()},
            "indicators_5m": {k: v.to_dict() for k, v in self.ingestion.indicators_5m.items()},
            "orderflow": {k: v.to_dict() for k, v in self.ingestion.orderflow_snapshots.items()},
            "orderbooks": orderbooks_dict,
            "open_positions": {k: v.to_dict() for k, v in self.router.open_positions.items()},
            "closed_trades": list(self.router.closed_trades)[-80:],
            "recent_signals": self.recent_signals[-40:],
            "time_machine_refusals": self.strategy.time_machine_refusals[:25],
            "equity_history": self.equity_history[-120:],
        }

    async def run(self, max_runtime_sec: int = 0) -> None:
        # 1. Scan all 400+ Bybit markets + live news FIRST so we start on today's actual biggest movers!
        logger.info("Scanning 400+ Bybit markets and live news feeds for initial hot movers...")
        await self.scanner.scan_entire_bybit_market()
        await self.scanner.fetch_live_news_channels()

        if self.scanner.all_ranked_movers:
            initial_movers = [m.symbol for m in self.scanner.all_ranked_movers[: self.scanner.target_active_slots]]
            self.ingestion.whitelist = initial_movers
            self.config.setdefault("markets", {})["whitelist"] = list(initial_movers)
            for m in self.scanner.all_ranked_movers[: self.scanner.target_active_slots]:
                self.ingestion.fast_seed_from_mover(
                    m.symbol,
                    m,
                    stock_quote=self.scanner.stock_quotes_cache.get(m.symbol),
                    dex_quote=self.scanner.dex_meme_cache.get(m.symbol),
                )
            logger.info("Selected Top %d Live Market Movers: %s", len(initial_movers), initial_movers)

        # 2. Start Web UI immediately so browser connects right away, while background OHLCV loads
        await self.web_server.start()
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, self.ingestion.bootstrap_historical_data)

        self._running = True
        tasks = [
            asyncio.create_task(self.ingestion.start_websocket_stream()),
            asyncio.create_task(self.dynamic_market_and_news_loop()),
            asyncio.create_task(self.copy_trading_loop()),
            asyncio.create_task(self.ai_catalyst_loop()),
            asyncio.create_task(self.strategy_evaluation_loop()),
            asyncio.create_task(self.web_server.broadcast_loop()),
        ]

        print("=" * 88)
        print(
            f" ARGON QUANT V5 | DYNAMIC 400+ MARKET MOVER-HOPPER & NEWS AI | http://{self.web_host}:{self.web_port}"
        )
        print("=" * 88)

        try:
            if max_runtime_sec > 0:
                await asyncio.sleep(max_runtime_sec)
            else:
                await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass
        finally:
            self._running = False
            self.router.flush_ledger_buffer()
            self.ingestion.stop()
            for t in tasks:
                t.cancel()
            await self.web_server.stop()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Argon Quant V5 Dynamic Mover-Hopper Trading Bot")
    parser.add_argument("--port", type=int, default=8420, help="Web UI port (default: 8420, never 8080)")
    parser.add_argument("--duration", type=int, default=0, help="Optional run duration in seconds (0 = continuous)")
    args = parser.parse_args()

    cfg_path = BASE_DIR / "config" / "settings.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.port == 8080:
        logger.warning("Port 8080 is explicitly disallowed; switching to port 8420.")
        args.port = 8420
    config.setdefault("bot", {})["web_port"] = args.port

    orchestrator = ArgonTradingOrchestrator(config, BASE_DIR)
    try:
        asyncio.run(orchestrator.run(max_runtime_sec=args.duration))
    except KeyboardInterrupt:
        logger.info("Shutting down Argon Quant V5 gracefully...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
