"""
Gemini 4 Neon AI Decision & Breaking-News Catalyst Engine (`core/ai_analyst.py`).

Uses the local Antigravity CLI (`agy --model gemini-4-neon-low`) in non-blocking
structured-JSON mode strictly where LLM reasoning has genuine edge over fast Python:
1. Classify unstructured breaking financial/crypto/SEC headlines into actionable
   event-swing catalysts (e.g., CEO reinstatements, M&A, SEC actions, AI deals).
2. Vet high-conviction quantitative/copy-trade setups (`APPROVE` / `VETO`,
   `size_multiplier` 0.5x–1.5x, plain-English thesis) asynchronously without
   blocking the 20 Hz real-time execution loop.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import time
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("ArgonQuant.NeonAI")


CATALYST_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "catalysts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "side": {"type": "string", "enum": ["LONG", "SHORT"]},
                    "conviction": {"type": "number"},
                    "hold_mode": {"type": "string", "enum": ["EVENT_SWING", "SCALP"]},
                    "thesis": {"type": "string"},
                },
                "required": ["symbol", "side", "conviction", "hold_mode", "thesis"],
            },
        }
    },
    "required": ["catalysts"],
}

VET_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["APPROVE", "VETO"]},
        "size_multiplier": {"type": "number"},
        "conviction": {"type": "number"},
        "thesis": {"type": "string"},
    },
    "required": ["decision", "size_multiplier", "conviction", "thesis"],
}


class NeonAIAnalyst:
    """
    Hybrid Gemini 4 Neon cognitive layer callable via local `agy` CLI.
    Never blocks high-frequency loops and degrades cleanly to pass-through on timeout.
    """

    def __init__(self, config: Dict) -> None:
        ai_cfg = config.get("ai_analyst", {}) or {}
        self.enabled: bool = bool(ai_cfg.get("enabled", True))
        self.model: str = str(ai_cfg.get("model", "gemini-4-neon-low"))
        self.min_call_interval_sec: float = float(ai_cfg.get("min_call_interval_sec", 20.0))
        self.news_batch_interval_sec: float = float(ai_cfg.get("news_batch_interval_sec", 60.0))
        self.timeout_sec: float = float(ai_cfg.get("timeout_sec", 40.0))

        self.agy_bin: Optional[str] = shutil.which("agy")
        self.available: bool = bool(self.agy_bin)
        self._sem = asyncio.Semaphore(1)

        self.calls_total: int = 0
        self.calls_ok: int = 0
        self.approvals: int = 0
        self.vetoes: int = 0
        self.catalysts_emitted: int = 0
        self.last_latency_sec: float = 0.0
        self.last_error: str = ""
        self._last_call_ts: float = 0.0

        self.decisions_log: List[Dict] = []
        self.pending_ai_catalysts: List[Dict] = []
        self._seen_headline_hashes: Set[str] = set()
        self._vet_cache: Dict[Tuple[str, str], Tuple[Dict, float]] = {}
        self._inflight_keys: Set[Tuple[str, str]] = set()
        self._bg_tasks: Set[asyncio.Task] = set()

    def _record_decision(
        self,
        tag: str,
        symbol: str,
        side: str,
        conviction: float,
        size_multiplier: float,
        hold_mode: str,
        thesis: str,
        log_line: str,
    ) -> None:
        entry = {
            "timestamp_ms": int(time.time() * 1000),
            "tag": tag,
            "symbol": symbol,
            "side": side,
            "conviction": round(float(conviction), 3),
            "size_multiplier": round(float(size_multiplier), 2),
            "hold_mode": hold_mode,
            "thesis": thesis[:240],
            "log_line": log_line,
        }
        self.decisions_log.insert(0, entry)
        self.decisions_log = self.decisions_log[:40]

    @staticmethod
    def _normalize_symbol(raw_sym: str) -> str:
        s = str(raw_sym or "").strip().upper().lstrip("$")
        if not s:
            return ""
        if "/" in s:
            base, quote = s.split("/", 1)
            base = "".join(ch for ch in base if ch.isalnum())
            quote = "".join(ch for ch in quote if ch.isalnum()) or "USDT"
            return f"{base}/{quote}" if base else ""
        clean = "".join(ch for ch in s if ch.isalnum())
        return f"{clean}/USDT" if clean else ""

    async def _invoke_neon_json(self, prompt: str, schema: Dict[str, Any]) -> Optional[Dict]:
        if not self.available or not self.agy_bin:
            self.last_error = "agy CLI not found on PATH"
            return None

        async with self._sem:
            self.calls_total += 1
            t0 = time.monotonic()
            proc = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    self.agy_bin,
                    "--model",
                    self.model,
                    "--disable-slash-commands",
                    "--output-format",
                    "json",
                    "--json-schema",
                    json.dumps(schema),
                    "--print-timeout",
                    f"{int(self.timeout_sec)}s",
                    "-p",
                    prompt,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=self.timeout_sec + 8.0,
                )
                self.last_latency_sec = round(time.monotonic() - t0, 2)
                self._last_call_ts = time.time()

                raw_out = stdout_b.decode("utf-8", errors="replace").strip()
                raw_err = stderr_b.decode("utf-8", errors="replace").strip()
                if proc.returncode != 0:
                    self.last_error = (raw_err or raw_out or f"agy exit {proc.returncode}")[:220]
                    return None

                outer = None
                try:
                    outer = json.loads(raw_out)
                except json.JSONDecodeError:
                    for ln in reversed(raw_out.splitlines()):
                        ln = ln.strip()
                        if ln.startswith("{") and ln.endswith("}"):
                            try:
                                outer = json.loads(ln)
                                break
                            except json.JSONDecodeError:
                                continue

                if not isinstance(outer, dict):
                    self.last_error = "Unparseable JSON envelope from agy"
                    return None

                structured = outer.get("structured_output")
                if not isinstance(structured, dict):
                    resp_str = outer.get("response")
                    if isinstance(resp_str, str) and resp_str.strip():
                        structured = json.loads(resp_str)
                    elif isinstance(resp_str, dict):
                        structured = resp_str

                if not isinstance(structured, dict):
                    self.last_error = "Missing structured_output in agy response"
                    return None

                self.calls_ok += 1
                self.last_error = ""
                return structured
            except asyncio.TimeoutError:
                self.last_latency_sec = round(time.monotonic() - t0, 2)
                self.last_error = f"Timeout after {self.timeout_sec:.0f}s"
                if proc is not None and proc.returncode is None:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                return None
            except Exception as exc:
                self.last_latency_sec = round(time.monotonic() - t0, 2)
                self.last_error = str(exc)[:220]
                return None

    async def evaluate_breaking_news(
        self,
        news_items: List[Any],
        allowed_symbols: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Reads unseen real breaking news / RSS / X / SEC headlines and asks Gemini 4 Neon
        which headlines carry genuine high-impact directional catalysts worth trading.
        """
        if not self.enabled or not self.available or not news_items:
            return []

        def _extract(item: Any, field: str, default: str = "") -> str:
            if isinstance(item, dict):
                return str(item.get(field, default) or default)
            return str(getattr(item, field, default) or default)

        def _priority(item: Any) -> int:
            ch = _extract(item, "channel").upper()
            if "YAHOO" in ch or "CNBC" in ch or "SEC" in ch:
                return 0
            if "X" in ch or "TWITTER" in ch:
                return 1
            if "NEWS" in ch:
                return 2
            return 3

        filtered: List[Tuple[int, str, str, str, str]] = []
        for idx, it in enumerate(news_items):
            title = _extract(it, "title").strip()
            if not title or "LIVE TAPE BREAKOUT" in title.upper():
                continue
            ch = _extract(it, "channel").strip()
            url = _extract(it, "url").strip()
            digest = hashlib.sha1(f"{title}|{url}".encode("utf-8", errors="ignore")).hexdigest()[:16]
            if digest in self._seen_headline_hashes:
                continue
            filtered.append((_priority(it), idx, ch, title, digest))

        if not filtered:
            return []

        filtered.sort(key=lambda tup: (tup[0], tup[1]))
        batch = filtered[:10]
        for _, _, _, _, digest in batch:
            self._seen_headline_hashes.add(digest)
        if len(self._seen_headline_hashes) > 600:
            self._seen_headline_hashes = set(list(self._seen_headline_hashes)[-300:])

        headline_lines = "\n".join(f"- [{ch}] {title}" for _, _, ch, title, _ in batch)
        allow_hint = ""
        if allowed_symbols:
            allow_hint = f"\nPrefer symbols from this liquid universe when applicable: {', '.join(allowed_symbols[:30])}."

        prompt = (
            "You are an institutional multi-asset breaking-news catalyst analyst.\n"
            "Analyze the following real headlines and identify ONLY genuine, market-moving catalysts "
            "(such as CEO reinstatements/resignations, major earnings surprises, M&A/buyouts, major AI/chip deals, "
            "SEC/DOJ/regulatory actions, exchange hacks/insolvencies, ETF approvals, or Fed/CPI shocks).\n"
            "Skip routine price recaps, clickbait, or low-impact chatter — return an empty `catalysts` array if none qualify.\n"
            "Set conviction >= 0.72 ONLY for high-impact catalysts. Use `EVENT_SWING` for multi-hour fundamental repricings "
            "and `SCALP` for short-lived news pops. Use standard ticker symbols like NVDA/USDT, TSLA/USDT, BTC/USDT, SOL/USDT."
            f"{allow_hint}\n\n"
            f"HEADLINES:\n{headline_lines}\n\n"
            "Return strict JSON matching the schema."
        )

        parsed = await self._invoke_neon_json(prompt, CATALYST_SCHEMA)
        if not parsed:
            return []

        emitted: List[Dict] = []
        now_ms = int(time.time() * 1000)
        for cat in (parsed.get("catalysts") or []):
            try:
                sym = self._normalize_symbol(str(cat.get("symbol", "")))
                side = str(cat.get("side", "")).strip().upper()
                conv = float(cat.get("conviction", 0.0) or 0.0)
                hold_mode = str(cat.get("hold_mode", "EVENT_SWING")).strip().upper()
                thesis = str(cat.get("thesis", "")).strip()
                if not sym or side not in ("LONG", "SHORT") or conv < 0.72:
                    continue
                if hold_mode not in ("EVENT_SWING", "SCALP"):
                    hold_mode = "EVENT_SWING"
                rec = {
                    "symbol": sym,
                    "side": side,
                    "conviction": round(min(1.0, conv), 3),
                    "hold_mode": hold_mode,
                    "thesis": thesis or "High-impact news catalyst identified by Gemini 4 Neon",
                    "timestamp_ms": now_ms,
                }
                self.pending_ai_catalysts.append(rec)
                emitted.append(rec)
                self.catalysts_emitted += 1
                self._record_decision(
                    tag="NEON CATALYST",
                    symbol=sym,
                    side=side,
                    conviction=rec["conviction"],
                    size_multiplier=min(1.5, max(0.8, rec["conviction"] * 1.4)),
                    hold_mode=hold_mode,
                    thesis=rec["thesis"],
                    log_line=f"NEON CATALYST {sym} {side} ({hold_mode}, conv {rec['conviction']:.2f}) · {rec['thesis']}",
                )
            except Exception:
                continue

        return emitted

    def get_cached_vet(self, symbol: str, side: str) -> Optional[Dict]:
        key = (symbol.upper(), side.upper())
        cached = self._vet_cache.get(key)
        if cached and (time.time() - cached[1]) < 180.0:
            return cached[0]
        return None

    async def vet_trade_candidate(
        self,
        symbol: str,
        side: str,
        strategy: str,
        venue: str,
        quant_summary: Dict[str, Any],
        headlines: List[str],
    ) -> Dict:
        """
        Pre-trade Gemini 4 Neon investment-committee review returning APPROVE/VETO and
        conviction size_multiplier in [0.5, 1.5]. Respects cooldown and caches 180s.
        """
        key = (symbol.upper(), side.upper())
        cached = self.get_cached_vet(symbol, side)
        if cached is not None:
            return cached

        now = time.time()
        if not self.enabled or not self.available:
            return {
                "decision": "APPROVE",
                "size_multiplier": 1.0,
                "conviction": 0.65,
                "thesis": "Pass-through (AI disabled/unavailable)",
                "skipped": True,
            }
        if (now - self._last_call_ts) < self.min_call_interval_sec:
            return {
                "decision": "APPROVE",
                "size_multiplier": 1.0,
                "conviction": 0.65,
                "thesis": "Pass-through (AI throttle)",
                "skipped": True,
            }

        news_block = "\n".join(f"- {h}" for h in (headlines or [])[:6]) or "- None recent"
        prompt = (
            "You are the Gemini 4 Neon Risk & Trade Vetting Officer for an automated quant bot.\n"
            f"Review candidate trade: {side} {symbol} via strategy `{strategy}` on `{venue}`.\n"
            f"Quantitative telemetry: {json.dumps(quant_summary)}\n"
            f"Recent market headlines:\n{news_block}\n\n"
            "Decide whether to APPROVE (with `size_multiplier` between 0.5 and 1.5 based on edge/regime alignment) "
            "or VETO if the quant setup conflicts with breaking news, shows severe tail risk, or lacks edge.\n"
            "Return strict JSON matching the schema."
        )

        parsed = await self._invoke_neon_json(prompt, VET_SCHEMA)
        if not parsed:
            return {
                "decision": "APPROVE",
                "size_multiplier": 1.0,
                "conviction": 0.60,
                "thesis": "Pass-through (AI call failed/timed out)",
                "skipped": True,
            }

        decision = str(parsed.get("decision", "APPROVE")).strip().upper()
        if decision not in ("APPROVE", "VETO"):
            decision = "APPROVE"
        raw_mult = float(parsed.get("size_multiplier", 1.0) or 1.0)
        size_mult = round(max(0.5, min(1.5, raw_mult)), 2)
        conv = round(max(0.0, min(1.0, float(parsed.get("conviction", 0.7) or 0.7))), 3)
        thesis = str(parsed.get("thesis", "")).strip() or "Neon verdict"

        verdict = {
            "decision": decision,
            "size_multiplier": size_mult,
            "conviction": conv,
            "thesis": thesis,
            "skipped": False,
        }
        self._vet_cache[key] = (verdict, time.time())
        if len(self._vet_cache) > 200:
            oldest_k = min(self._vet_cache, key=lambda k: self._vet_cache[k][1])
            self._vet_cache.pop(oldest_k, None)

        if decision == "VETO":
            self.vetoes += 1
            tag = "NEON VETO"
        else:
            self.approvals += 1
            tag = "NEON APPROVE"

        self._record_decision(
            tag=tag,
            symbol=symbol,
            side=side,
            conviction=conv,
            size_multiplier=size_mult,
            hold_mode=strategy,
            thesis=thesis,
            log_line=f"{tag} {symbol} {side} ({size_mult:.2f}x, conv {conv:.2f}) · {thesis}",
        )
        return verdict

    def schedule_background_vet(
        self,
        symbol: str,
        side: str,
        strategy: str,
        venue: str,
        quant_summary: Dict[str, Any],
        headlines: List[str],
    ) -> bool:
        """Schedules a deduplicated background vet without blocking the fast strategy loop."""
        if not self.enabled or not self.available:
            return False
        key = (symbol.upper(), side.upper())
        if self.get_cached_vet(symbol, side) is not None or key in self._inflight_keys:
            return False
        if len(self._inflight_keys) >= 2 or self._sem.locked():
            return False
        if (time.time() - self._last_call_ts) < self.min_call_interval_sec:
            return False

        self._inflight_keys.add(key)

        async def _runner() -> None:
            try:
                await self.vet_trade_candidate(symbol, side, strategy, venue, quant_summary, headlines)
            except Exception:
                pass
            finally:
                self._inflight_keys.discard(key)

        task = asyncio.create_task(_runner())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return True

    def pop_pending_catalysts(self) -> List[Dict]:
        out = list(self.pending_ai_catalysts)
        self.pending_ai_catalysts.clear()
        return out

    def reset_stats(self) -> None:
        self.calls_total = 0
        self.calls_ok = 0
        self.approvals = 0
        self.vetoes = 0
        self.catalysts_emitted = 0
        self.last_latency_sec = 0.0
        self.last_error = ""
        self.decisions_log.clear()
        self.pending_ai_catalysts.clear()
        self._seen_headline_hashes.clear()
        self._vet_cache.clear()

    def get_telemetry(self) -> Dict:
        return {
            "enabled": self.enabled,
            "available": self.available,
            "model": self.model,
            "calls_total": self.calls_total,
            "calls_ok": self.calls_ok,
            "approvals": self.approvals,
            "vetoes": self.vetoes,
            "catalysts_emitted": self.catalysts_emitted,
            "last_latency_sec": self.last_latency_sec,
            "last_error": self.last_error,
            "decisions_log": self.decisions_log[:25],
        }
