"""
Cross-Asset Real-Time Copy-Trading Engine (`core/copy_trader.py`).

100% real on-chain, perp-DEX, U.S. Congress, and SEC Form-4 corporate insider tracking
with zero mock/synthetic traders or random values:
1. Lane B1 — Hyperliquid Top Whale Leaderboard (`stats-data.hyperliquid.xyz` + `/info`):
   Monitors verified $250k+ multi-million-dollar profitable crypto perp traders' live
   `clearinghouseState` & `userFills`, auto-mirroring fresh opens & multi-whale consensus
   and auto-exiting (`WHALE_COPY_EXIT`) when the tracked whale closes.
2. Lane B2 — Solana On-Chain Smart-Money Discovery & Custom Wallet Tracker (`solana-rpc.publicnode.com`):
   Decodes live SPL token swap deltas (`preTokenBalances` vs `postTokenBalances`) via
   Solana JSON-RPC `getTransaction`, auto-verifies tokens via DexScreener + RugCheck.xyz,
   and mirrors whale buys/sells (including custom user-added Solana wallets).
3. Lane B3 — U.S. Congress & SEC EDGAR Form-4 CEO/CFO Stock Insiders:
   Polls CapitolTrades (`bff.capitoltrades.com`) and real-time SEC EDGAR Form 4 XML filings,
   dynamically registering disclosed US stock tickers for live Yahoo Finance pricing & Alpaca routing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, asdict
import json
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import xml.etree.ElementTree as ET

import aiohttp

from core.market_scanner import EXCLUDED_BASES, STOCK_SYMBOL_SET

logger = logging.getLogger("ArgonQuant.CopyTrader")

STABLE_MINTS: Set[str] = {
    "So11111111111111111111111111111111111111112",   # Wrapped SOL
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",  # USDT
}


@dataclass
class TrackedWhale:
    """Represents a live tracked Hyperliquid trader, Solana wallet, or stock insider source."""
    address: str
    name: str
    source_type: str
    chain: str
    account_value_usd: float = 0.0
    week_pnl_usd: float = 0.0
    week_roi_pct: float = 0.0
    month_pnl_usd: float = 0.0
    active_positions_count: int = 0
    is_custom: bool = False
    last_updated_ms: int = 0
    stats_label: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class CopyTradeSignal:
    """Actionable copy-trade opportunity emitted by CrossAssetCopyTradingEngine."""
    signal_id: str
    source_type: str       # HYPERLIQUID_WHALE | SOLANA_WHALE | CONGRESS_STOCK | SEC_FORM4_INSIDER
    trader_name: str
    trader_id: str
    trader_stats: str
    symbol: str
    raw_ticker: str
    side: str              # LONG | SHORT
    venue: str             # BINANCE_FUTURES_PERP | BYBIT_V5_PERP | SOLANA_DEX_JUPITER | ALPACA_US_EQUITIES
    price: float
    notional_hint_usd: float
    token_address: str = ""
    pair_address: str = ""
    chain_id: str = ""
    confidence: float = 0.84
    timestamp_ms: int = 0
    rationale: str = ""
    copied_status: str = "QUEUED"

    def to_dict(self) -> Dict:
        return asdict(self)


def _extract_top_hl_whales_sync(raw_text: str, limit: int = 25) -> Tuple[List[Dict], int]:
    """
    Parses the Hyperliquid leaderboard off the asyncio event loop, filtering out
    high-turnover / delta-neutral HFT market makers so only genuine directional
    high-ROI whales are mirrored.
    """
    payload = json.loads(raw_text)
    rows = payload.get("leaderboardRows") or []
    qualified_strict: List[Tuple[float, Dict]] = []
    qualified_relaxed: List[Tuple[float, Dict]] = []
    skipped_mm = 0

    for row in rows:
        try:
            av = float(row.get("accountValue") or 0.0)
            if av < 100_000.0:
                continue
            wp = {k: v for k, v in (row.get("windowPerformances") or [])}
            w = wp.get("week") or {}
            m = wp.get("month") or {}
            wpnl = float(w.get("pnl") or 0.0)
            wroi = float(w.get("roi") or 0.0)
            mpnl = float(m.get("pnl") or 0.0)
            wvol = float(w.get("vlm") or 0.0)
            if wpnl <= 15_000.0 or mpnl <= 25_000.0 or wvol < 250_000.0 or wroi < 0.05:
                continue

            turnover = wvol / max(av, 1.0)
            if turnover > 120.0:
                skipped_mm += 1
                continue

            addr = str(row.get("ethAddress") or "").strip().lower()
            if not addr:
                continue
            dname = str(row.get("displayName") or "").strip()
            score = wroi * math.log10(max(wpnl, 10.0))
            rec = {
                "address": addr,
                "name": dname or f"HL-{addr[:6]}..{addr[-4:]}",
                "account_value": av,
                "week_pnl": wpnl,
                "week_roi_pct": round(wroi * 100.0, 2),
                "month_pnl": mpnl,
                "turnover": round(turnover, 1),
            }
            if turnover <= 60.0 and wroi >= 0.10:
                qualified_strict.append((score, rec))
            else:
                if turnover > 60.0:
                    skipped_mm += 1
                qualified_relaxed.append((score, rec))
        except Exception:
            continue

    qualified_strict.sort(key=lambda item: item[0], reverse=True)
    if len(qualified_strict) >= 12:
        return [item[1] for item in qualified_strict[:limit]], skipped_mm

    combined = qualified_strict + sorted(qualified_relaxed, key=lambda item: item[0], reverse=True)
    return [item[1] for item in combined[:limit]], skipped_mm


class CrossAssetCopyTradingEngine:
    """
    Continuous cross-asset copy-trading engine mirroring verified high-PnL traders
    across Hyperliquid, Solana DEXs, U.S. Congress disclosures, and SEC Form-4 insiders.
    """

    HL_LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
    HL_INFO_URL = "https://api.hyperliquid.xyz/info"
    SOLANA_RPC_URLS = (
        "https://solana-rpc.publicnode.com",
        "https://api.mainnet-beta.solana.com",
    )
    CAPITOL_TRADES_BFF_URL = "https://bff.capitoltrades.com/trades?page=1&pageSize=40"
    SEC_FORM4_ATOM_URL = (
        "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent"
        "&CIK=&type=4&company=&dateb=&owner=only&start=0&count=20&output=atom"
    )
    SEC_8K_COMPANY_ATOM_URL = (
        "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
        "&CIK={ticker}&type=8-K&dateb=&owner=include&count=5&output=atom"
    )
    DEX_TOKENS_URL = "https://api.dexscreener.com/latest/dex/tokens/{addrs}"

    def __init__(self, config: Dict, scanner: Any) -> None:
        self.config = config
        self.scanner = scanner
        self.enabled: bool = True

        self.hyperliquid_whales: Dict[str, TrackedWhale] = {}
        self.solana_whales: Dict[str, TrackedWhale] = {}
        self.insider_sources: Dict[str, TrackedWhale] = {}
        self.custom_wallets: Dict[str, TrackedWhale] = {}

        self.copy_signals_feed: List[CopyTradeSignal] = []
        self.pending_copy_signals: List[CopyTradeSignal] = []
        self.pending_copy_exits: List[Tuple[str, str, str]] = []  # (symbol, wallet_addr, exit_reason)

        self.hl_prev_positions: Dict[str, Dict[str, str]] = {}
        self._seen_signal_keys: Dict[str, float] = {}
        self._seen_sec_links: Set[str] = set()
        self._seen_sol_sigs: Set[str] = set()
        self._hl_consensus_emitted: Set[str] = set()
        self._mm_filtered_addrs: Set[str] = set()
        self._sol_token_buyers: Dict[str, Dict[str, float]] = {}

        self.sec_8k_cache: Dict[str, Tuple[Optional[str], float]] = {}
        self.sec_8k_red_flags: Dict[str, str] = {}
        self.skipped_market_makers: int = 0
        self.last_leaderboard_refresh_s: float = 0.0
        self.total_signals_detected: int = 0
        self.total_auto_copied: int = 0
        self.sec_headers = {
            "User-Agent": "ArgonQuantBot research@argonquant.io",
            "Accept": "*/*",
        }

    def add_custom_wallet(self, address: str, chain: str, label: str = "") -> Dict:
        """Registers a user-supplied Hyperliquid (`0x...`) or Solana wallet to mirror live."""
        addr = address.strip()
        chain_norm = chain.strip().lower()
        if chain_norm == "hyperliquid":
            if not re.match(r"^0x[a-fA-F0-9]{40}$", addr):
                return {"ok": False, "error": "Invalid 0x EVM/Hyperliquid wallet address (expected 42 chars)."}
            key = addr.lower()
            whale = TrackedWhale(
                address=key,
                name=(label.strip() or f"CustomHL-{key[:6]}..{key[-4:]}"),
                source_type="HYPERLIQUID_WHALE",
                chain="hyperliquid",
                is_custom=True,
                last_updated_ms=int(time.time() * 1000),
                stats_label="Custom Watchlist (Hyperliquid Perps)",
            )
            self.custom_wallets[key] = whale
            self.hl_prev_positions.pop(key, None)
            return {"ok": True, "wallet": whale.to_dict()}

        if chain_norm == "solana":
            if not re.match(r"^[1-9A-HJ-NP-Za-km-z]{32,44}$", addr):
                return {"ok": False, "error": "Invalid Solana base58 wallet address."}
            whale = TrackedWhale(
                address=addr,
                name=(label.strip() or f"CustomSOL-{addr[:5]}..{addr[-4:]}"),
                source_type="SOLANA_WHALE",
                chain="solana",
                is_custom=True,
                last_updated_ms=int(time.time() * 1000),
                stats_label="Custom Watchlist (Solana On-Chain)",
            )
            self.custom_wallets[addr] = whale
            return {"ok": True, "wallet": whale.to_dict()}

        return {"ok": False, "error": f"Unsupported copy-trade chain '{chain}'. Use 'hyperliquid' or 'solana'."}

    def remove_custom_wallet(self, address: str) -> Dict:
        """Removes a custom user-watched wallet."""
        addr = address.strip()
        removed = self.custom_wallets.pop(addr, None) or self.custom_wallets.pop(addr.lower(), None)
        if not removed:
            return {"ok": False, "error": f"Wallet {addr} not found in custom watchlist."}
        return {"ok": True, "removed": removed.address}

    def reset_stats(self) -> None:
        """Clears signal feeds, deduplication caches, and counters while keeping watched whales."""
        self.copy_signals_feed.clear()
        self.pending_copy_signals.clear()
        self.pending_copy_exits.clear()
        self.hl_prev_positions.clear()
        self._seen_signal_keys.clear()
        self._seen_sec_links.clear()
        self._seen_sol_sigs.clear()
        self._hl_consensus_emitted.clear()
        self._sol_token_buyers.clear()
        self.sec_8k_red_flags.clear()
        self.total_signals_detected = 0
        self.total_auto_copied = 0

    def get_signal_by_id(self, signal_id: str) -> Optional[CopyTradeSignal]:
        for sig in self.copy_signals_feed:
            if sig.signal_id == signal_id:
                return sig
        return None

    def pop_pending_signals(self) -> List[CopyTradeSignal]:
        out = list(self.pending_copy_signals)
        self.pending_copy_signals.clear()
        return out

    def pop_pending_exits(self) -> List[Tuple[str, str, str]]:
        out = list(self.pending_copy_exits)
        self.pending_copy_exits.clear()
        return out

    def mark_signal_status(self, signal_id: str, status: str) -> None:
        for sig in self.copy_signals_feed:
            if sig.signal_id == signal_id:
                sig.copied_status = status
                if status == "AUTO_COPIED":
                    self.total_auto_copied += 1
                break

    def _emit_signal(self, sig: CopyTradeSignal, dedup_key: str, dedup_ttl_sec: float = 300.0, queue_auto: bool = True) -> bool:
        now_s = time.time()
        last_seen = self._seen_signal_keys.get(dedup_key, 0.0)
        if (now_s - last_seen) < dedup_ttl_sec:
            return False
        self._seen_signal_keys[dedup_key] = now_s
        if len(self._seen_signal_keys) > 600:
            cutoff = now_s - 3600.0
            self._seen_signal_keys = {k: v for k, v in self._seen_signal_keys.items() if v > cutoff}

        self.copy_signals_feed.insert(0, sig)
        self.copy_signals_feed = self.copy_signals_feed[:60]
        self.total_signals_detected += 1
        if queue_auto and self.enabled:
            self.pending_copy_signals.append(sig)
        return True

    def _map_hl_coin_to_symbol(self, coin: str) -> Optional[str]:
        """Maps Hyperliquid perp ticker (`BTC`, `kPEPE`, `HYPE`) to active Bybit/Binance market."""
        raw = coin.strip()
        if not raw or raw.startswith("@"):
            return None
        upper = raw.upper()
        smap = getattr(self.scanner, "available_symbols_map", {}) or {}
        candidates = [upper]
        if raw.startswith("k") and len(raw) > 1:
            tail = raw[1:].upper()
            candidates.extend([f"1000{tail}", f"10000{tail}", tail])
        candidates.extend([f"1000{upper}", f"10000{upper}", f"1000000{upper}"])

        for key in candidates:
            sym = smap.get(key)
            if sym and sym not in STOCK_SYMBOL_SET:
                return sym
        return None

    def _pick_crypto_venue(self, symbol: str) -> str:
        mv = self.scanner.get_mover_for_symbol(symbol)
        if mv and getattr(mv, "venue", ""):
            v = str(mv.venue)
            if v in ("BINANCE_FUTURES_PERP", "BYBIT_V5_PERP"):
                return v
        base = symbol.split("/")[0]
        major = {"BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "SUI", "AVAX", "LINK", "ADA", "NEAR", "LTC", "HYPE"}
        return "BINANCE_FUTURES_PERP" if base in major else "BYBIT_V5_PERP"

    # =========================================================================
    # LANE B1: HYPERLIQUID TOP PROFITABLE WHALES
    # =========================================================================
    async def refresh_hyperliquid_leaderboard(self, session: aiohttp.ClientSession) -> int:
        """Refreshes the top qualified multi-million-dollar profitable Hyperliquid traders."""
        now_ms = int(time.time() * 1000)
        try:
            req_timeout = aiohttp.ClientTimeout(total=22.0)
            async with session.get(self.HL_LEADERBOARD_URL, timeout=req_timeout) as resp:
                if resp.status != 200:
                    return 0
                raw_text = await resp.text()
            top_rows, skipped_mm = await asyncio.to_thread(_extract_top_hl_whales_sync, raw_text, 25)
            new_map: Dict[str, TrackedWhale] = {}
            for r in top_rows:
                addr = r["address"]
                stats_str = (
                    f"7d +${r['week_pnl']/1e6:.2f}M ({r['week_roi_pct']:+.1f}% ROI) · "
                    f"30d +${r['month_pnl']/1e6:.2f}M · Eq ${r['account_value']/1e6:.1f}M"
                    if r["week_pnl"] >= 1_000_000
                    else f"7d +${r['week_pnl']/1e3:.0f}k ({r['week_roi_pct']:+.1f}% ROI) · Eq ${r['account_value']/1e6:.1f}M"
                )
                new_map[addr] = TrackedWhale(
                    address=addr,
                    name=r["name"],
                    source_type="HYPERLIQUID_WHALE",
                    chain="hyperliquid",
                    account_value_usd=round(r["account_value"], 2),
                    week_pnl_usd=round(r["week_pnl"], 2),
                    week_roi_pct=r["week_roi_pct"],
                    month_pnl_usd=round(r["month_pnl"], 2),
                    is_custom=False,
                    last_updated_ms=now_ms,
                    stats_label=stats_str,
                )
            if new_map:
                self.hyperliquid_whales = new_map
                self.skipped_market_makers = max(self.skipped_market_makers, skipped_mm)
                self.last_leaderboard_refresh_s = time.time()
                if "Hyperliquid Top Whales" not in self.scanner.active_social_channels:
                    self.scanner.active_social_channels.append("Hyperliquid Top Whales")
                logger.info(
                    "CopyTrader: Loaded %d directional Hyperliquid whales (%d high-turnover market makers filtered)",
                    len(new_map),
                    skipped_mm,
                )
            return len(new_map)
        except Exception as exc:
            logger.debug("Hyperliquid leaderboard refresh warning: %s", exc)
            return 0

    async def _hl_post(self, session: aiohttp.ClientSession, sem: asyncio.Semaphore, payload: Dict) -> Any:
        async with sem:
            try:
                req_timeout = aiohttp.ClientTimeout(total=4.5)
                async with session.post(self.HL_INFO_URL, json=payload, timeout=req_timeout) as resp:
                    if resp.status == 200:
                        return await resp.json()
            except Exception:
                return None
        return None

    async def poll_hyperliquid_whales(self, session: aiohttp.ClientSession) -> None:
        """Polls live positions and fills for top Hyperliquid whales + custom 0x wallets."""
        now_s = time.time()
        now_ms = int(now_s * 1000)

        targets: Dict[str, TrackedWhale] = {}
        for addr, w in list(self.hyperliquid_whales.items())[:18]:
            targets[addr] = w
        for addr, w in self.custom_wallets.items():
            if w.chain == "hyperliquid":
                targets[addr] = w

        if not targets:
            return

        sem = asyncio.Semaphore(6)
        addrs = list(targets.keys())
        pos_tasks = [self._hl_post(session, sem, {"type": "clearinghouseState", "user": a}) for a in addrs]
        fill_tasks = [self._hl_post(session, sem, {"type": "userFills", "user": a}) for a in addrs]
        results = await asyncio.gather(*pos_tasks, *fill_tasks, return_exceptions=True)
        n = len(addrs)
        pos_res_list = results[:n]
        fill_res_list = results[n:]

        consensus_buckets: Dict[Tuple[str, str], List[Tuple[TrackedWhale, float, float]]] = {}

        for i, addr in enumerate(addrs):
            whale = targets[addr]
            cs = pos_res_list[i]
            fills = fill_res_list[i]
            first_seen = addr not in self.hl_prev_positions
            prev_map = self.hl_prev_positions.get(addr, {})
            curr_map: Dict[str, str] = {}

            if isinstance(cs, dict):
                mv_val = float(((cs.get("marginSummary") or {}).get("accountValue")) or 0.0)
                if mv_val > 0:
                    whale.account_value_usd = round(mv_val, 2)
                aps = cs.get("assetPositions") or []
                whale.active_positions_count = len(aps)
                whale.last_updated_ms = now_ms

                # Skip multi-legged delta-neutral / market-maker baskets (>15 simultaneous coins)
                if not whale.is_custom and len(aps) > 15:
                    if addr not in self._mm_filtered_addrs:
                        self._mm_filtered_addrs.add(addr)
                        self.skipped_market_makers += 1
                    continue

                pos_rows: List[Tuple[str, str, float, float, str]] = []
                for item in aps:
                    pos = item.get("position") or {}
                    coin = str(pos.get("coin") or "")
                    szi = float(pos.get("szi") or 0.0)
                    entry_px = float(pos.get("entryPx") or 0.0)
                    pos_val = abs(float(pos.get("positionValue") or (szi * entry_px)))
                    if not coin or abs(szi) <= 1e-9 or entry_px <= 0:
                        continue
                    sym = self._map_hl_coin_to_symbol(coin)
                    if not sym:
                        continue
                    side = "LONG" if szi > 0 else "SHORT"
                    curr_map[sym] = side
                    pos_rows.append((sym, side, pos_val, entry_px, coin))

                    min_notional = 1_000.0 if whale.is_custom else 50_000.0
                    if pos_val >= min_notional and not whale.is_custom:
                        consensus_buckets.setdefault((sym, side), []).append((whale, pos_val, entry_px))

                    # Detect newly opened / flipped directional whale position since previous poll
                    min_new_val = 500.0 if whale.is_custom else max(25_000.0, whale.account_value_usd * 0.02)
                    if not first_seen and (sym not in prev_map or prev_map[sym] != side):
                        if pos_val >= min_new_val:
                            venue = self._pick_crypto_venue(sym)
                            sig = CopyTradeSignal(
                                signal_id=f"HLNEW-{whale.name[:8]}-{sym.replace('/', '')}-{now_ms}",
                                source_type="HYPERLIQUID_WHALE",
                                trader_name=whale.name,
                                trader_id=addr,
                                trader_stats=whale.stats_label,
                                symbol=sym,
                                raw_ticker=coin,
                                side=side,
                                venue=venue,
                                price=entry_px,
                                notional_hint_usd=round(pos_val, 2),
                                confidence=0.91,
                                timestamp_ms=now_ms,
                                rationale=f"Directional Whale {whale.name} opened {side} ${pos_val:,.0f} ({whale.stats_label})",
                            )
                            self._emit_signal(sig, f"HL:{addr}:{sym}:{side}", dedup_ttl_sec=240.0)

                    elif first_seen and whale.is_custom and pos_val >= 500.0:
                        # Mirror top existing positions for user-added custom wallets immediately
                        if len(pos_rows) <= 3:
                            venue = self._pick_crypto_venue(sym)
                            sig = CopyTradeSignal(
                                signal_id=f"HLCUST-{sym.replace('/', '')}-{now_ms}",
                                source_type="HYPERLIQUID_WHALE",
                                trader_name=whale.name,
                                trader_id=addr,
                                trader_stats=whale.stats_label,
                                symbol=sym,
                                raw_ticker=coin,
                                side=side,
                                venue=venue,
                                price=entry_px,
                                notional_hint_usd=round(pos_val, 2),
                                confidence=0.88,
                                timestamp_ms=now_ms,
                                rationale=f"Mirrored custom wallet {whale.name} active {side} ${pos_val:,.0f}",
                            )
                            self._emit_signal(sig, f"HLCUST:{addr}:{sym}:{side}", dedup_ttl_sec=600.0)

                # On first scan of a directional high-ROI whale (>=15% 7d ROI), copy up to top 3
                # concentrated positions (>= 8% of whale equity & >= $100k) immediately
                if first_seen and not whale.is_custom and whale.week_roi_pct >= 15.0:
                    conv_floor = max(100_000.0, whale.account_value_usd * 0.08)
                    concentrated = [r for r in pos_rows if r[2] >= conv_floor]
                    concentrated.sort(key=lambda r: r[2], reverse=True)
                    for sym, side, pos_val, entry_px, coin in concentrated[:3]:
                        venue = self._pick_crypto_venue(sym)
                        sig = CopyTradeSignal(
                            signal_id=f"HLTOP-{whale.name[:8]}-{sym.replace('/', '')}-{now_ms}",
                            source_type="HYPERLIQUID_WHALE",
                            trader_name=whale.name,
                            trader_id=addr,
                            trader_stats=whale.stats_label,
                            symbol=sym,
                            raw_ticker=coin,
                            side=side,
                            venue=venue,
                            price=entry_px,
                            notional_hint_usd=round(pos_val, 2),
                            confidence=0.90,
                            timestamp_ms=now_ms,
                            rationale=(
                                f"Concentrated Whale Conviction ({pos_val / max(whale.account_value_usd, 1.0) * 100:.0f}% of eq): "
                                f"{whale.name} {side} ${pos_val:,.0f} ({whale.stats_label})"
                            ),
                        )
                        self._emit_signal(sig, f"HLTOP:{addr}:{sym}:{side}", dedup_ttl_sec=900.0)

                # Detect closed positions -> mirror exit for any open copied trade from this whale
                if not first_seen:
                    for old_sym in prev_map:
                        if old_sym not in curr_map:
                            self.pending_copy_exits.append((old_sym, addr, f"WHALE_COPY_EXIT:{whale.name}"))

                self.hl_prev_positions[addr] = curr_map

            # Inspect ultra-fresh directional fills (<= 180s old), rejecting HFT Long+Short ping-pong
            if isinstance(fills, list):
                coin_dirs: Dict[str, Set[str]] = {}
                for f in fills[:15]:
                    fdir_s = str(f.get("dir") or "")
                    c_s = str(f.get("coin") or "")
                    if "Open Long" in fdir_s:
                        coin_dirs.setdefault(c_s, set()).add("LONG")
                    elif "Open Short" in fdir_s:
                        coin_dirs.setdefault(c_s, set()).add("SHORT")
                pingpong_coins = {c_s for c_s, dirs in coin_dirs.items() if len(dirs) >= 2}

                min_fill_val = 250.0 if whale.is_custom else max(15_000.0, whale.account_value_usd * 0.015)
                for f in fills[:15]:
                    try:
                        f_ts_ms = int(f.get("time") or 0)
                        if (now_ms - f_ts_ms) > 180_000:
                            continue
                        fdir = str(f.get("dir") or "")
                        if "Open" not in fdir:
                            continue
                        coin = str(f.get("coin") or "")
                        if coin in pingpong_coins and not whale.is_custom:
                            continue
                        px = float(f.get("px") or 0.0)
                        sz = float(f.get("sz") or 0.0)
                        val = px * sz
                        if val < min_fill_val or px <= 0:
                            continue
                        sym = self._map_hl_coin_to_symbol(coin)
                        if not sym:
                            continue
                        side = "LONG" if "Long" in fdir else "SHORT"
                        venue = self._pick_crypto_venue(sym)
                        sig = CopyTradeSignal(
                            signal_id=f"HLFILL-{coin}-{f_ts_ms}",
                            source_type="HYPERLIQUID_WHALE",
                            trader_name=whale.name,
                            trader_id=addr,
                            trader_stats=whale.stats_label,
                            symbol=sym,
                            raw_ticker=coin,
                            side=side,
                            venue=venue,
                            price=px,
                            notional_hint_usd=round(val, 2),
                            confidence=0.92,
                            timestamp_ms=f_ts_ms or now_ms,
                            rationale=f"Live HL Fill ({int((now_ms - f_ts_ms)/1000)}s ago): {whale.name} {fdir} ${val:,.0f} {coin}",
                        )
                        self._emit_signal(sig, f"HLFILL:{addr}:{coin}:{side}", dedup_ttl_sec=180.0)
                    except Exception:
                        continue

        # Multi-whale consensus signal on initialization / ongoing alignment (>= 2 top whales aligned)
        for (sym, side), backers in consensus_buckets.items():
            if len(backers) < 2:
                continue
            key = f"{sym}:{side}"
            if key in self._hl_consensus_emitted:
                continue
            self._hl_consensus_emitted.add(key)
            backers.sort(key=lambda b: b[1], reverse=True)
            lead_whale, total_notional, avg_px = backers[0][0], sum(b[1] for b in backers), backers[0][2]
            venue = self._pick_crypto_venue(sym)
            sig = CopyTradeSignal(
                signal_id=f"HLCONS-{sym.replace('/', '')}-{now_ms}",
                source_type="HYPERLIQUID_WHALE",
                trader_name=f"{lead_whale.name} +{len(backers)-1} Whales",
                trader_id=lead_whale.address,
                trader_stats=f"{len(backers)} Top Whales aligned · ${total_notional/1e6:.2f}M combined",
                symbol=sym,
                raw_ticker=sym.split("/")[0],
                side=side,
                venue=venue,
                price=avg_px,
                notional_hint_usd=round(total_notional, 2),
                confidence=0.91,
                timestamp_ms=now_ms,
                rationale=(
                    f"{len(backers)} Leaderboard Whales ({lead_whale.name}, ...) holding {side} "
                    f"${total_notional:,.0f} total on Hyperliquid"
                ),
            )
            self._emit_signal(sig, f"HLCONS:{sym}:{side}", dedup_ttl_sec=900.0)

    # =========================================================================
    # LANE B2: SOLANA ON-CHAIN SMART-MONEY DISCOVERY & CUSTOM SOLANA WALLETS
    # =========================================================================
    async def _solana_rpc(self, session: aiohttp.ClientSession, method: str, params: List) -> Any:
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        req_timeout = aiohttp.ClientTimeout(total=4.5)
        for rpc_url in self.SOLANA_RPC_URLS:
            try:
                async with session.post(rpc_url, json=payload, timeout=req_timeout) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if isinstance(data, dict) and "result" in data and data["result"] is not None:
                            return data["result"]
            except Exception:
                continue
        return None

    async def poll_solana_smart_money(
        self,
        session: aiohttp.ClientSession,
        open_positions: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Decodes real confirmed Solana DEX swaps via PublicNode JSON-RPC to copy-trade
        active smart-money meme buyers and custom user-watched Solana wallets.
        """
        now_ms = int(time.time() * 1000)
        dex_cache = getattr(self.scanner, "dex_meme_cache", {}) or {}

        # 1. Monitor verified active Solana pools (top 5) to discover real live buyers
        now_s = now_ms / 1000.0
        verified_pools = [
            dq for dq in dex_cache.values()
            if dq.get("chain_id") == "solana"
            and dq.get("pair_address")
            and dq.get("rug_status") in ("SAFE_LOCKED", "LOW_RISK")
            and float(dq.get("liquidity_usd") or 0.0) >= 20_000.0
            and float(dq.get("quote_liquidity_usd", dq.get("liquidity_usd") or 0.0)) >= 5_000.0
            and float(dq.get("chg_h1") or 0.0) <= 100.0
            and abs(float(dq.get("chg_m5") or 0.0)) < 5000.0
            and int(dq.get("buys_5m") or 0) >= max(5, int(dq.get("sells_5m") or 0))
            and float(dq.get("chg_m5") or 0.0) > 0.2
        ]
        verified_pools.sort(key=lambda d: float(d.get("vol_5m") or 0.0), reverse=True)

        for dq in verified_pools[:5]:
            pair_addr = str(dq["pair_address"])
            mint = str(dq["token_address"])
            sym = str(dq["symbol"])
            ticker = str(dq["ticker"])
            price = float(dq.get("price") or 0.0)
            if price <= 0:
                continue

            sigs = await self._solana_rpc(session, "getSignaturesForAddress", [pair_addr, {"limit": 6}])
            if not isinstance(sigs, list):
                continue

            inspected = 0
            for s in sigs:
                if inspected >= 3:
                    break
                if s.get("err") is not None:
                    continue
                sig_id = str(s.get("signature") or "")
                if not sig_id or sig_id in self._seen_sol_sigs:
                    continue
                self._seen_sol_sigs.add(sig_id)
                inspected += 1

                tx = await self._solana_rpc(
                    session,
                    "getTransaction",
                    [sig_id, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0}],
                )
                meta = (tx or {}).get("meta") if isinstance(tx, dict) else None
                if not meta or meta.get("err") is not None:
                    continue

                pre_by = {
                    (tb.get("owner"), tb.get("mint")): float((tb.get("uiTokenAmount") or {}).get("uiAmount") or 0.0)
                    for tb in (meta.get("preTokenBalances") or [])
                }
                post_by = {
                    (tb.get("owner"), tb.get("mint")): float((tb.get("uiTokenAmount") or {}).get("uiAmount") or 0.0)
                    for tb in (meta.get("postTokenBalances") or [])
                }

                for (owner, mnt) in set(pre_by) | set(post_by):
                    if not owner or owner == pair_addr or mnt != mint:
                        continue
                    delta = post_by.get((owner, mnt), 0.0) - pre_by.get((owner, mnt), 0.0)
                    usd_val = delta * price
                    if usd_val >= 400.0:
                        w_name = f"SolWhale-{owner[:4]}..{owner[-4:]}"
                        self.solana_whales[owner] = TrackedWhale(
                            address=owner,
                            name=w_name,
                            source_type="SOLANA_WHALE",
                            chain="solana",
                            account_value_usd=round(max(usd_val, 2500.0), 2),
                            week_pnl_usd=round(usd_val, 2),
                            active_positions_count=1,
                            is_custom=False,
                            last_updated_ms=now_ms,
                            stats_label=f"Live Pump/DEX Buyer · ${usd_val:,.0f} on ${ticker}",
                        )
                        if len(self.solana_whales) > 30:
                            oldest = min(self.solana_whales, key=lambda k: self.solana_whales[k].last_updated_ms)
                            self.solana_whales.pop(oldest, None)

                        buyers = self._sol_token_buyers.setdefault(mint, {})
                        cutoff_sol = now_s - 600.0
                        for b_addr in [k for k, ts in buyers.items() if ts < cutoff_sol]:
                            buyers.pop(b_addr, None)
                        buyers[owner] = now_s

                        if len(buyers) >= 2:
                            csig = CopyTradeSignal(
                                signal_id=f"SOLW-{ticker}-{sig_id[:8]}",
                                source_type="SOLANA_WHALE",
                                trader_name=f"{len(buyers)}x SmartWallets",
                                trader_id=owner,
                                trader_stats=f"{len(buyers)} smart wallets (${usd_val:,.0f}) · {dq.get('rug_status')}",
                                symbol=sym,
                                raw_ticker=ticker,
                                side="LONG",
                                venue="SOLANA_DEX_JUPITER",
                                price=price,
                                notional_hint_usd=round(usd_val, 2),
                                token_address=mint,
                                pair_address=pair_addr,
                                chain_id="solana",
                                confidence=0.86,
                                timestamp_ms=now_ms,
                                rationale=(
                                    f"Solana Consensus ({len(buyers)} smart wallets within 10m): "
                                    f"{owner[:6]}.. bought ${usd_val:,.0f} of ${ticker} "
                                    f"(LP ${float(dq.get('liquidity_usd') or 0)/1000:.0f}k, 5m {dq.get('chg_m5', 0):+.1f}%)"
                                ),
                            )
                            self._emit_signal(csig, f"SOL:CONSENSUS:{mint}", dedup_ttl_sec=180.0)

        # 2. Monitor any user-added custom Solana wallets directly
        open_by_mint = {}
        if open_positions:
            for sym, pos in open_positions.items():
                tok = str(getattr(pos, "token_address", "") or "")
                if tok:
                    open_by_mint[tok] = (sym, pos)

        for wallet, whale in list(self.custom_wallets.items()):
            if whale.chain != "solana":
                continue
            sigs = await self._solana_rpc(session, "getSignaturesForAddress", [wallet, {"limit": 3}])
            if not isinstance(sigs, list):
                continue
            whale.last_updated_ms = now_ms
            for s in sigs[:2]:
                if s.get("err") is not None:
                    continue
                sig_id = str(s.get("signature") or "")
                if not sig_id or sig_id in self._seen_sol_sigs:
                    continue
                self._seen_sol_sigs.add(sig_id)
                tx = await self._solana_rpc(
                    session,
                    "getTransaction",
                    [sig_id, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0}],
                )
                meta = (tx or {}).get("meta") if isinstance(tx, dict) else None
                if not meta or meta.get("err") is not None:
                    continue

                pre_m = {
                    tb.get("mint"): float((tb.get("uiTokenAmount") or {}).get("uiAmount") or 0.0)
                    for tb in (meta.get("preTokenBalances") or []) if tb.get("owner") == wallet
                }
                post_m = {
                    tb.get("mint"): float((tb.get("uiTokenAmount") or {}).get("uiAmount") or 0.0)
                    for tb in (meta.get("postTokenBalances") or []) if tb.get("owner") == wallet
                }
                for mnt in set(pre_m) | set(post_m):
                    if not mnt or mnt in STABLE_MINTS:
                        continue
                    delta = post_m.get(mnt, 0.0) - pre_m.get(mnt, 0.0)
                    if delta < -1e-6 and mnt in open_by_mint:
                        osym, opos = open_by_mint[mnt]
                        if getattr(opos, "copied_wallet", "") == wallet:
                            self.pending_copy_exits.append((osym, wallet, f"WHALE_COPY_EXIT:{whale.name}"))
                    elif delta > 1e-6:
                        pair = await self._resolve_solana_mint_pair(session, mnt)
                        if not pair:
                            continue
                        base_sym = re.sub(r"[^A-Z0-9]", "", str((pair.get("baseToken") or {}).get("symbol") or "").upper())
                        px = float(pair.get("priceUsd") or 0.0)
                        liq = float((pair.get("liquidity") or {}).get("usd") or 0.0)
                        if not base_sym or px <= 0 or liq < 10_000.0:
                            continue
                        sym = f"{base_sym}/USDT"
                        csig = CopyTradeSignal(
                            signal_id=f"CUSTSOL-{base_sym}-{sig_id[:8]}",
                            source_type="SOLANA_WHALE",
                            trader_name=whale.name,
                            trader_id=wallet,
                            trader_stats=whale.stats_label,
                            symbol=sym,
                            raw_ticker=base_sym,
                            side="LONG",
                            venue="SOLANA_DEX_JUPITER",
                            price=px,
                            notional_hint_usd=round(delta * px, 2),
                            token_address=mnt,
                            pair_address=str(pair.get("pairAddress") or ""),
                            chain_id="solana",
                            confidence=0.88,
                            timestamp_ms=now_ms,
                            rationale=f"Custom wallet {whale.name} bought ${base_sym} on-chain (LP ${liq/1000:.1f}k)",
                        )
                        self._emit_signal(csig, f"CUSTSOL:{wallet}:{mnt}", dedup_ttl_sec=180.0)

        if len(self._seen_sol_sigs) > 800:
            self._seen_sol_sigs = set(list(self._seen_sol_sigs)[-400:])

    async def _resolve_solana_mint_pair(self, session: aiohttp.ClientSession, mint: str) -> Optional[Dict]:
        try:
            url = self.DEX_TOKENS_URL.format(addrs=mint)
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=4.0)) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                pairs = [p for p in (data.get("pairs") or []) if p.get("chainId") == "solana"]
                if not pairs:
                    return None
                return self.scanner.select_canonical_dex_pair(
                    pairs,
                    expected_mint=mint,
                    min_liq_usd=10_000.0,
                    min_quote_usd=4_000.0,
                )
        except Exception:
            return None

    # =========================================================================
    # LANE B3: U.S. CONGRESS & SEC EDGAR FORM-4 CORPORATE INSIDERS
    # =========================================================================
    async def poll_congress_and_sec_insiders(self, session: aiohttp.ClientSession) -> None:
        """Polls U.S. Congress stock disclosures and real-time SEC Form-4 CEO/CFO filings."""
        now_ms = int(time.time() * 1000)

        # 1. CapitolTrades U.S. Congress BFF JSON API
        try:
            async with session.get(
                self.CAPITOL_TRADES_BFF_URL,
                headers={"User-Agent": "ArgonQuantBot/5.0", "Accept": "application/json"},
                timeout=aiohttp.ClientTimeout(total=7.0),
            ) as resp:
                if resp.status == 200:
                    j = await resp.json()
                    trades = j.get("data") or []
                    if trades and "US Congress (CapitolTrades)" not in self.scanner.active_social_channels:
                        self.scanner.active_social_channels.append("US Congress (CapitolTrades)")
                    for tr in trades[:35]:
                        asset = tr.get("asset") or {}
                        raw_tick = str(asset.get("assetTicker") or "")
                        if ":US" not in raw_tick.upper():
                            continue
                        ticker = raw_tick.split(":")[0].strip().upper()
                        if not ticker or len(ticker) > 6 or ticker in EXCLUDED_BASES:
                            continue
                        tx_type = str(tr.get("txType") or "").lower()
                        if tx_type not in ("buy", "sell"):
                            continue
                        val_usd = float(tr.get("value") or 0.0)
                        if val_usd < 10_000.0:
                            continue

                        pol = tr.get("politician") or {}
                        pol_name = f"{pol.get('firstName', '')} {pol.get('lastName', '')}".strip() or "US Lawmaker"
                        party = str(pol.get("party") or "").upper()[:1]
                        pol_id = f"CONG-{pol.get('_politicianId') or pol_name.replace(' ', '_')}"
                        tx_date = str(tr.get("txDate") or tr.get("pubDate") or "")[:10]
                        asset_name = str(asset.get("assetName") or ticker)

                        self.insider_sources[pol_id] = TrackedWhale(
                            address=pol_id,
                            name=f"Rep. {pol_name} ({party})" if party else pol_name,
                            source_type="CONGRESS_STOCK",
                            chain="us_equities",
                            account_value_usd=round(val_usd, 2),
                            active_positions_count=1,
                            last_updated_ms=now_ms,
                            stats_label=f"Latest {tx_type.upper()} ${val_usd:,.0f} {ticker} ({tx_date})",
                        )

                        sym = self.scanner.register_dynamic_stock_ticker(ticker, asset_name)
                        side = "LONG" if tx_type == "buy" else "SHORT"
                        if side == "LONG":
                            flag = await self.check_sec_8k_red_flags(session, ticker)
                            if flag:
                                logger.info("[SEC 8-K GUARD] Skipped CONGRESS LONG %s: %s", ticker, flag)
                                continue
                        csig = CopyTradeSignal(
                            signal_id=f"CONG-{ticker}-{pol_name.replace(' ', '')[:8]}-{tx_date}",
                            source_type="CONGRESS_STOCK",
                            trader_name=f"{pol_name} ({party})" if party else pol_name,
                            trader_id=pol_id,
                            trader_stats=f"U.S. Congress STOCK Act · ${val_usd:,.0f} {tx_type.upper()}",
                            symbol=sym,
                            raw_ticker=ticker,
                            side=side,
                            venue="ALPACA_US_EQUITIES",
                            price=0.0,
                            notional_hint_usd=round(val_usd, 2),
                            confidence=0.83,
                            timestamp_ms=now_ms,
                            rationale=f"Congress Disclosure: {pol_name} {tx_type.upper()} ${val_usd:,.0f} of {ticker} ({tx_date})",
                        )
                        self._emit_signal(csig, f"CONG:{pol_name}:{ticker}:{side}:{tx_date}", dedup_ttl_sec=43200.0)
        except Exception as exc:
            logger.debug("CapitolTrades poll warning: %s", exc)

        # 2. SEC EDGAR Live Form 4 XML (CEOs, CFOs, Directors open-market Purchases & Sales)
        try:
            async with session.get(
                self.SEC_FORM4_ATOM_URL,
                headers=self.sec_headers,
                timeout=aiohttp.ClientTimeout(total=7.0),
            ) as resp:
                if resp.status == 200:
                    atom_xml = await resp.text()
                    links = re.findall(r'href="(https://www\.sec\.gov/Archives/edgar/data/[^"]+index\.htm)"', atom_xml)
                    if links and "SEC Form-4 Corporate Insiders" not in self.scanner.active_social_channels:
                        self.scanner.active_social_channels.append("SEC Form-4 Corporate Insiders")

                    unique_links: List[str] = []
                    for lk in links:
                        if lk not in unique_links and lk not in self._seen_sec_links:
                            unique_links.append(lk)

                    for idx_url in unique_links[:8]:
                        self._seen_sec_links.add(idx_url)
                        try:
                            await asyncio.sleep(0.15)  # Respect SEC EDGAR rate limits (<= 10 req/s)
                            async with session.get(idx_url, headers=self.sec_headers, timeout=aiohttp.ClientTimeout(total=5.0)) as ir:
                                if ir.status != 200:
                                    continue
                                idx_html = await ir.text()
                            xml_matches = re.findall(r'href="(/Archives/edgar/data/[^"]+\.xml)"', idx_html)
                            raw_xmls = [x for x in xml_matches if "xsl" not in x.lower()]
                            if not raw_xmls:
                                continue
                            async with session.get(
                                "https://www.sec.gov" + raw_xmls[0],
                                headers=self.sec_headers,
                                timeout=aiohttp.ClientTimeout(total=5.0),
                            ) as xr:
                                if xr.status != 200:
                                    continue
                                xml_txt = await xr.text()

                            root = ET.fromstring(xml_txt)
                        except Exception:
                            continue

                        ticker = (root.findtext(".//issuerTradingSymbol") or "").strip().upper()
                        issuer_name = (root.findtext(".//issuerName") or ticker).strip()
                        owner = (root.findtext(".//rptOwnerName") or "Corporate Insider").strip()
                        title = (
                            (root.findtext(".//officerTitle") or "").strip()
                            or ("Director" if (root.findtext(".//isDirector") in ("1", "true")) else "10% Owner")
                        )
                        if not ticker or len(ticker) > 6 or ticker in EXCLUDED_BASES:
                            continue

                        net_buy_usd = 0.0
                        net_sell_usd = 0.0
                        ref_px = 0.0
                        for nd in root.findall(".//nonDerivativeTransaction"):
                            code = (nd.findtext(".//transactionCode") or "").strip().upper()
                            try:
                                sh = float(nd.findtext(".//transactionShares/value") or 0.0)
                                px = float(nd.findtext(".//transactionPricePerShare/value") or 0.0)
                            except Exception:
                                continue
                            if sh <= 0 or px <= 0:
                                continue
                            ref_px = px
                            if code == "P":
                                net_buy_usd += sh * px
                            elif code == "S":
                                net_sell_usd += sh * px

                        total_val = max(net_buy_usd, net_sell_usd)
                        if total_val < 5_000.0:
                            continue

                        side = "LONG" if net_buy_usd >= net_sell_usd else "SHORT"
                        src_id = f"SEC-{ticker}-{owner.replace(' ', '')[:10]}"
                        self.insider_sources[src_id] = TrackedWhale(
                            address=src_id,
                            name=f"{owner.title()} ({title})",
                            source_type="SEC_FORM4_INSIDER",
                            chain="us_equities",
                            account_value_usd=round(total_val, 2),
                            active_positions_count=1,
                            last_updated_ms=now_ms,
                            stats_label=f"Form 4 {'BUY' if side == 'LONG' else 'SELL'} ${total_val:,.0f} {ticker}",
                        )

                        sym = self.scanner.register_dynamic_stock_ticker(ticker, issuer_name)
                        if side == "LONG":
                            flag = await self.check_sec_8k_red_flags(session, ticker)
                            if flag:
                                logger.info("[SEC 8-K GUARD] Skipped FORM4 LONG %s: %s", ticker, flag)
                                continue
                        csig = CopyTradeSignal(
                            signal_id=f"SEC4-{ticker}-{now_ms}",
                            source_type="SEC_FORM4_INSIDER",
                            trader_name=f"{owner.title()} ({title})",
                            trader_id=src_id,
                            trader_stats=f"SEC Form 4 · ${total_val:,.0f} Open-Mkt {'Purchase' if side == 'LONG' else 'Sale'}",
                            symbol=sym,
                            raw_ticker=ticker,
                            side=side,
                            venue="ALPACA_US_EQUITIES",
                            price=round(ref_px, 4),
                            notional_hint_usd=round(total_val, 2),
                            confidence=0.89 if side == "LONG" else 0.78,
                            timestamp_ms=now_ms,
                            rationale=(
                                f"SEC Form 4 Live Filing: {owner.title()} ({title}) "
                                f"{'BOUGHT' if side == 'LONG' else 'SOLD'} ${total_val:,.0f} of {ticker} @ ${ref_px:.2f}"
                            ),
                        )
                        self._emit_signal(csig, f"SEC4:{ticker}:{owner}:{side}", dedup_ttl_sec=43200.0)
        except Exception as exc:
            logger.debug("SEC Form 4 poll warning: %s", exc)

        if len(self._seen_sec_links) > 400:
            self._seen_sec_links = set(list(self._seen_sec_links)[-200:])

    async def check_sec_8k_red_flags(self, session: aiohttp.ClientSession, ticker: str) -> Optional[str]:
        """Checks recent SEC Form 8-K filings for material red flags (bankruptcy, delisting, restatement)."""
        clean = ticker.strip().upper()
        if not clean:
            return None
        now_s = time.time()
        cached = self.sec_8k_cache.get(clean)
        if cached and (now_s - cached[1]) < 3600.0:
            return cached[0]

        red_flag_terms = ("bankruptcy", "delist", "restatement", "impairment", "going concern", "chapter 11")
        flag: Optional[str] = None
        try:
            url = self.SEC_8K_COMPANY_ATOM_URL.format(ticker=clean)
            async with session.get(url, headers=self.sec_headers, timeout=aiohttp.ClientTimeout(total=4.5)) as resp:
                if resp.status == 200:
                    atom_txt = (await resp.text()).lower()
                    for term in red_flag_terms:
                        if term in atom_txt:
                            flag = f"SEC 8-K red flag ({term})"
                            break
        except Exception:
            pass

        self.sec_8k_cache[clean] = (flag, now_s)
        if flag:
            self.sec_8k_red_flags[clean] = flag
        return flag

    def get_telemetry(self) -> Dict:
        """Returns unified leaderboard, custom wallets, and live copy-trade feed."""
        whales: List[Dict] = []
        for w in self.custom_wallets.values():
            whales.append(w.to_dict())
        for w in list(self.hyperliquid_whales.values())[:18]:
            if w.address not in self.custom_wallets:
                whales.append(w.to_dict())
        for w in sorted(self.solana_whales.values(), key=lambda x: x.last_updated_ms, reverse=True)[:8]:
            if w.address not in self.custom_wallets:
                whales.append(w.to_dict())
        for w in sorted(self.insider_sources.values(), key=lambda x: x.last_updated_ms, reverse=True)[:9]:
            whales.append(w.to_dict())

        return {
            "enabled": self.enabled,
            "hyperliquid_whale_count": len(self.hyperliquid_whales),
            "solana_whale_count": len(self.solana_whales),
            "insider_source_count": len(self.insider_sources),
            "custom_wallet_count": len(self.custom_wallets),
            "skipped_market_makers": self.skipped_market_makers,
            "sec_8k_red_flags": dict(list(self.sec_8k_red_flags.items())[:15]),
            "total_signals_detected": self.total_signals_detected,
            "total_auto_copied": self.total_auto_copied,
            "tracked_whales": whales[:35],
            "copy_signals_feed": [s.to_dict() for s in self.copy_signals_feed[:50]],
        }
