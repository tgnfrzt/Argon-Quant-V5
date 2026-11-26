"""
Argon Quant Mission Control Web Server (`web/server.py`).

Runs on port 8420 (explicitly avoiding port 8080) inside the same asyncio loop
as the Bybit V5 WebSocket feed, Dynamic 400+ Market Scanner, and Live News Sentinel.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Set
from aiohttp import web, WSMsgType

from backtesting.historical_eval import run_backtest
from core.strategy_engine import TradeSignal

logger = logging.getLogger("ArgonQuant.WebServer")


class MissionControlServer:
    """Real-time aiohttp web server + WebSocket telemetry broadcaster on port 8420."""

    def __init__(self, orchestrator: Any, host: str = "0.0.0.0", port: int = 23847) -> None:
        self.orchestrator = orchestrator
        self.host = host
        self.port = port
        self.static_dir = Path(__file__).resolve().parent / "static"
        self.app = web.Application()
        self.ws_clients: Set[web.WebSocketResponse] = set()
        self._runner: web.AppRunner | None = None
        self._setup_routes()

    def _setup_routes(self) -> None:
        self.app.router.add_get("/", self.handle_index)
        self.app.router.add_get("/ws", self.handle_ws)
        self.app.router.add_get("/api/state", self.handle_state)
        self.app.router.add_get("/api/candles", self.handle_candles)
        self.app.router.add_post("/api/paper-order", self.handle_paper_order)
        self.app.router.add_post("/api/parallel-wave", self.handle_parallel_wave)
        self.app.router.add_post("/api/burst-trades", self.handle_burst_trades)
        self.app.router.add_post("/api/jump-movers", self.handle_jump_movers)
        self.app.router.add_post("/api/toggle-dynamic-hopping", self.handle_toggle_dynamic_hopping)
        self.app.router.add_post("/api/toggle-bot", self.handle_toggle_bot)
        self.app.router.add_post("/api/speed-mode", self.handle_speed_mode)
        self.app.router.add_post("/api/reset-session", self.handle_reset_session)
        self.app.router.add_post("/api/toggle-autopilot", self.handle_toggle_autopilot)
        self.app.router.add_post("/api/close-position", self.handle_close_position)
        self.app.router.add_post("/api/close-all", self.handle_close_all)
        self.app.router.add_post("/api/kill-switch", self.handle_kill_switch)
        self.app.router.add_post("/api/backtest", self.handle_backtest)
        self.app.router.add_post("/api/toggle-path", self.handle_toggle_path)
        self.app.router.add_post("/api/toggle-ai", self.handle_toggle_ai)
        self.app.router.add_post("/api/toggle-wallet", self.handle_toggle_wallet)
        self.app.router.add_post("/api/reset-wallet", self.handle_reset_wallet)
        self.app.router.add_post("/api/copy-wallets/add", self.handle_add_copy_wallet)
        self.app.router.add_post("/api/copy-wallets/remove", self.handle_remove_copy_wallet)
        self.app.router.add_post("/api/copy-mirror", self.handle_copy_mirror)
        self.app.router.add_post("/api/unfreeze-breaker", self.handle_unfreeze_breaker)

    async def handle_index(self, request: web.Request) -> web.FileResponse:
        return web.FileResponse(self.static_dir / "index.html")

    async def handle_state(self, request: web.Request) -> web.Response:
        payload = self.orchestrator.get_dashboard_payload()
        return web.json_response(payload)

    async def handle_candles(self, request: web.Request) -> web.Response:
        symbol = request.query.get("symbol", "SOL/USDT")
        timeframe = request.query.get("timeframe", "1m")
        mv = self.orchestrator.scanner.get_mover_for_symbol(symbol)
        if mv is not None and symbol not in self.orchestrator.ingestion.klines_1m:
            self.orchestrator.ingestion.fast_seed_from_mover(symbol, mv)
        candles = self.orchestrator.ingestion.get_recent_candles(symbol, timeframe, limit=80)
        return web.json_response({"symbol": symbol, "timeframe": timeframe, "candles": candles})

    async def handle_jump_movers(self, request: web.Request) -> web.Response:
        res = await self.orchestrator.force_jump_to_top_movers()
        return web.json_response(res)

    async def handle_toggle_dynamic_hopping(self, request: web.Request) -> web.Response:
        self.orchestrator.scanner.dynamic_hopping_enabled = not self.orchestrator.scanner.dynamic_hopping_enabled
        return web.json_response({
            "ok": True,
            "dynamic_hopping_enabled": self.orchestrator.scanner.dynamic_hopping_enabled,
        })

    async def handle_toggle_bot(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        if "running" in body:
            self.orchestrator.bot_running = bool(body["running"])
        else:
            self.orchestrator.bot_running = not self.orchestrator.bot_running

        if self.orchestrator.bot_running:
            self.orchestrator.risk_manager.set_kill_switch(False)
            self.orchestrator.fast_parallel_autopilot = True
            self.orchestrator.launch_parallel_wave(
                max_new_trades=self.orchestrator.risk_manager.max_concurrent_positions
            )
        return web.json_response({
            "ok": True,
            "bot_running": self.orchestrator.bot_running,
        })

    async def handle_speed_mode(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        mode = body.get("mode", "TURBO_HFT")
        info = self.orchestrator.set_speed_mode(mode)
        return web.json_response({"ok": True, **info})

    async def handle_burst_trades(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        count = int(body.get("count", 25))
        res = self.orchestrator.execute_rapid_burst(burst_count=count)
        return web.json_response(res)

    async def handle_reset_session(self, request: web.Request) -> web.Response:
        self.orchestrator.reset_session()
        return web.json_response({
            "ok": True,
            "current_equity_usd": self.orchestrator.risk_manager.current_equity_usd,
            "total_trades": 0,
        })

    async def handle_paper_order(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}

        symbol = body.get("symbol", "SOL/USDT")
        side = body.get("side", "LONG").upper()

        # If operator clicks any coin from the 400+ Market Radar or News Feed, hot-seed it immediately!
        mv = self.orchestrator.scanner.get_mover_for_symbol(symbol)
        if mv is not None:
            self.orchestrator.ingestion.fast_seed_from_mover(symbol, mv)
            if symbol not in self.orchestrator.ingestion.whitelist:
                new_wl = [symbol] + list(self.orchestrator.ingestion.whitelist[:-1])
                await self.orchestrator.ingestion.sync_dynamic_whitelist(
                    new_wl, self.orchestrator.scanner.get_mover_for_symbol
                )

        ind_1m = self.orchestrator.ingestion.indicators_1m.get(symbol)
        ofi = self.orchestrator.ingestion.orderflow_snapshots.get(symbol)

        if not ind_1m or not ofi:
            return web.json_response({"ok": False, "error": f"Market feed not ready for {symbol}"}, status=400)

        price = ofi.mid_price
        sl_p, tp_p, sl_pct, tp_pct, rr = self.orchestrator.strategy._compute_sl_tp(
            price, side, ind_1m.atr_14, rr_target=1.85
        )

        manual_sig = TradeSignal(
            signal_id=f"JUMP-{symbol.replace('/', '')}-{int(time.time() * 1000)}",
            symbol=symbol,
            side=side,
            strategy_name="DYNAMIC_MOVER_JUMP",
            confidence=0.90,
            entry_price=round(price, 6),
            stop_loss_price=round(sl_p, 6),
            take_profit_price=round(tp_p, 6),
            stop_loss_pct=round(sl_pct, 5),
            take_profit_pct=round(tp_pct, 5),
            reward_risk_ratio=round(rr, 2),
            expected_move_pct=round(tp_pct, 5),
            atr_value=ind_1m.atr_14,
            ofi_zscore=ofi.ofi_zscore,
            vwap_zscore=ind_1m.vwap_zscore,
            rsi_14=ind_1m.rsi_14,
            rvol_10=ind_1m.rvol_10,
            ribbon_state_1m=ind_1m.ribbon_state,
            ribbon_state_5m=self.orchestrator.ingestion.indicators_5m.get(symbol, ind_1m).ribbon_state,
            order_type_preference="LIMIT_MAKER",
            rationale=f"Direct Mover Jump {side} on {symbol}",
            timestamp_ms=int(time.time() * 1000),
        )

        self.orchestrator.risk_manager.last_trade_time_by_symbol[symbol] = 0.0
        val = self.orchestrator.risk_manager.validate_signal(
            manual_sig, self.orchestrator.router.open_positions, ofi.spread_bps
        )
        self.orchestrator.record_signal_event(manual_sig, val)

        if not val.approved:
            return web.json_response({"ok": False, "error": val.reason, "validation": val.to_dict()})

        pos = self.orchestrator.router.execute_approved_signal(manual_sig, val, ofi)
        return web.json_response({
            "ok": True,
            "position": pos.to_dict() if pos else None,
            "validation": val.to_dict(),
        })

    async def handle_parallel_wave(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        count = int(body.get("count", 10))
        opened = self.orchestrator.launch_parallel_wave(max_new_trades=count)
        return web.json_response({
            "ok": True,
            "opened_count": len(opened),
            "opened_positions": opened,
            "total_open": len(self.orchestrator.router.open_positions),
        })

    async def handle_toggle_autopilot(self, request: web.Request) -> web.Response:
        self.orchestrator.fast_parallel_autopilot = not self.orchestrator.fast_parallel_autopilot
        if self.orchestrator.fast_parallel_autopilot:
            self.orchestrator.launch_parallel_wave(
                max_new_trades=self.orchestrator.risk_manager.max_concurrent_positions
            )
        return web.json_response({
            "ok": True,
            "fast_parallel_autopilot": self.orchestrator.fast_parallel_autopilot,
        })

    async def handle_close_position(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        symbol = body.get("symbol", "SOL/USDT")
        pos = self.orchestrator.router.open_positions.get(symbol)
        exit_price = pos.current_price if pos else None
        closed = self.orchestrator.router.close_position(symbol, exit_price=exit_price, reason="OPERATOR_MANUAL_EXIT", is_maker_exit=True)
        if not closed:
            return web.json_response({"ok": False, "error": f"No open position for {symbol}"}, status=404)
        return web.json_response({"ok": True, "closed": closed})

    async def handle_close_all(self, request: web.Request) -> web.Response:
        closed = []
        for sym in list(self.orchestrator.router.open_positions.keys()):
            pos = self.orchestrator.router.open_positions.get(sym)
            exit_price = pos.current_price if pos else None
            res = self.orchestrator.router.close_position(sym, exit_price=exit_price, reason="CASH_OUT_ALL_PARALLEL", is_maker_exit=True)
            if res:
                closed.append(res)
        return web.json_response({"ok": True, "closed_count": len(closed), "closed": closed})

    async def handle_kill_switch(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        active = bool(body.get("active", not self.orchestrator.risk_manager.kill_switch_engaged))
        self.orchestrator.risk_manager.set_kill_switch(
            active, reason="Emergency Kill-Switch engaged via Mission Control UI" if active else ""
        )
        closed = []
        if active:
            self.orchestrator.bot_running = False
            self.orchestrator.fast_parallel_autopilot = False
            closed = self.orchestrator.router.close_all_positions("EMERGENCY_KILL_SWITCH")
        else:
            self.orchestrator.bot_running = True
            self.orchestrator.fast_parallel_autopilot = True
        return web.json_response({
            "ok": True,
            "kill_switch_engaged": self.orchestrator.risk_manager.kill_switch_engaged,
            "closed_positions": closed,
        })

    async def handle_backtest(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        symbol = body.get("symbol", "ALL_PARALLEL")
        days = int(body.get("days", 1))
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, run_backtest, self.orchestrator.config, symbol, days, 3
        )
        return web.json_response(result)

    async def handle_toggle_path(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        path = str(body.get("path", "")).strip().upper()
        if path == "A":
            self.orchestrator.path_a_enabled = not self.orchestrator.path_a_enabled
        elif path == "B":
            self.orchestrator.path_b_enabled = not self.orchestrator.path_b_enabled
            self.orchestrator.copy_trader.enabled = self.orchestrator.path_b_enabled
        else:
            return web.json_response({"ok": False, "error": "Specify path 'A' or 'B'."}, status=400)
        return web.json_response({
            "ok": True,
            "path_a_enabled": self.orchestrator.path_a_enabled,
            "path_b_enabled": self.orchestrator.path_b_enabled,
        })

    async def handle_toggle_ai(self, request: web.Request) -> web.Response:
        self.orchestrator.ai_analyst.enabled = not self.orchestrator.ai_analyst.enabled
        return web.json_response({
            "ok": True,
            "ai_enabled": self.orchestrator.ai_analyst.enabled,
            "model": self.orchestrator.ai_analyst.model,
        })

    async def handle_add_copy_wallet(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        addr = str(body.get("address", "")).strip()
        chain = str(body.get("chain", "hyperliquid")).strip().lower()
        label = str(body.get("label", "")).strip()
        res = self.orchestrator.copy_trader.add_custom_wallet(addr, chain, label)
        status = 200 if res.get("ok") else 400
        return web.json_response(res, status=status)

    async def handle_remove_copy_wallet(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        addr = str(body.get("address", "")).strip()
        res = self.orchestrator.copy_trader.remove_custom_wallet(addr)
        status = 200 if res.get("ok") else 404
        return web.json_response(res, status=status)

    async def handle_copy_mirror(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        sig_id = str(body.get("signal_id", "")).strip()
        csig = self.orchestrator.copy_trader.get_signal_by_id(sig_id)
        if not csig:
            return web.json_response({"ok": False, "error": "Copy signal not found or expired."}, status=404)
        pos = await self.orchestrator.execute_copy_signal(csig, force=True)
        if not pos:
            return web.json_response({"ok": False, "error": f"Could not mirror {csig.symbol} ({csig.copied_status})"}, status=400)
        return web.json_response({"ok": True, "position": pos})

    async def handle_toggle_wallet(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        wallet_id = str(body.get("wallet_id", "")).strip()
        res = self.orchestrator.risk_manager.toggle_wallet(wallet_id)
        status = 200 if res.get("ok") else 400
        return web.json_response(res, status=status)

    async def handle_reset_wallet(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        wallet_id = str(body.get("wallet_id", "")).strip()
        res = self.orchestrator.reset_single_wallet(wallet_id)
        status = 200 if res.get("ok") else 400
        return web.json_response(res, status=status)

    async def handle_unfreeze_breaker(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        wallet_id = str(body.get("wallet_id", "") or "").strip() or None
        res = self.orchestrator.risk_manager.unfreeze_circuit_breaker(wallet_id=wallet_id)
        return web.json_response({"ok": True, **res})

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        self.ws_clients.add(ws)
        try:
            await ws.send_json(self.orchestrator.get_dashboard_payload())
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    if msg.data == "ping":
                        await ws.send_str("pong")
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            self.ws_clients.discard(ws)
        return ws

    async def broadcast_loop(self) -> None:
        """Broadcasts live telemetry to all connected Mission Control browsers at 4 Hz (250ms)."""
        while True:
            try:
                if self.ws_clients:
                    payload = self.orchestrator.get_dashboard_payload()
                    dead = []
                    for ws in list(self.ws_clients):
                        try:
                            await ws.send_json(payload)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        self.ws_clients.discard(ws)
                await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("WS broadcast warning: %s", exc)
                await asyncio.sleep(0.5)

    async def start(self) -> None:
        self._runner = web.AppRunner(self.app, access_log=None)
        await self._runner.setup()

        primary_port = 8420 if self.port == 8080 else self.port
        site_primary = web.TCPSite(self._runner, self.host, primary_port)
        await site_primary.start()
        logger.info(
            "Mission Control Web UI online at http://127.0.0.1:%d (Port %d != 8080)",
            primary_port,
            primary_port,
        )

        # Dual-bind secondary port (23847 or 8420) for zero-downtime compatibility across links
        secondary_port = 23847 if primary_port != 23847 else 8420
        if secondary_port != 8080:
            try:
                site_secondary = web.TCPSite(self._runner, self.host, secondary_port)
                await site_secondary.start()
                logger.info(
                    "Mission Control Secondary Alias online at http://127.0.0.1:%d (Port %d != 8080)",
                    secondary_port,
                    secondary_port,
                )
            except Exception as exc:
                logger.warning("Could not bind secondary alias port %d: %s", secondary_port, exc)

    async def stop(self) -> None:
        for ws in list(self.ws_clients):
            await ws.close()
        if self._runner:
            await self._runner.cleanup()
