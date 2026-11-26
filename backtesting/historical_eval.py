"""
Historical Multi-Market Parallel Backtesting Engine (`backtesting/historical_eval.py`).

Supports both:
- Single-market backtesting (e.g. `SOL/USDT`)
- Multi-Market Parallel Backtesting (`ALL_PARALLEL` across SOL, BTC, ETH, XRP, DOGE, SUI, AVAX, LINK)
  stepping through synchronized 1-minute bars with up to 6 simultaneous parallel trades
  on the shared $50.00 USD wallet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import argparse
import json
import sys
import time
import ccxt
import numpy as np
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.execution_router import ExecutionRouter
from core.indicators import OrderFlowSnapshot, compute_indicators
from core.risk_manager import RiskManager
from core.strategy_engine import StrategyEngine


def fetch_paginated_ohlcv(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    days: int = 2,
) -> pd.DataFrame:
    """Fetches multi-day 1m or 5m OHLCV bars from Bybit V5 using pagination."""
    tf_ms = 60_000 if timeframe == "1m" else 300_000
    now_ms = int(time.time() * 1000)
    since_ms = now_ms - int(days * 86400 * 1000)
    all_rows: List[List] = []
    cursor = since_ms

    while cursor < now_ms - tf_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=1000)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts <= cursor:
            break
        cursor = last_ts + tf_ms
        if len(batch) < 900:
            break
        time.sleep(0.05)

    if not all_rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def synthesize_historical_ofi(df_window: pd.DataFrame, symbol: str) -> OrderFlowSnapshot:
    """
    Constructs a realistic Cont-Kukanov-Stoikov OrderFlowSnapshot from intrabar
    buying/selling volume pressure `(2*close - high - low)/(high - low) * volume`.
    """
    sub = df_window.tail(25)
    high = sub["high"].to_numpy(dtype=np.float64)
    low = sub["low"].to_numpy(dtype=np.float64)
    close = sub["close"].to_numpy(dtype=np.float64)
    vol = sub["volume"].to_numpy(dtype=np.float64)

    rng = np.maximum(high - low, close * 0.0001)
    clv = ((close - low) - (high - close)) / rng
    signed_flow = clv * vol

    std = float(np.std(signed_flow))
    mean_flow = float(np.mean(signed_flow[-8:]))
    last_flow = float(signed_flow[-1])
    if std > 1e-9:
        ofi_z = float(np.clip((0.6 * last_flow + 0.4 * mean_flow * 2.5) / std, -4.5, 4.5))
    else:
        ofi_z = 0.0

    last_close = float(close[-1])
    half_spread = last_close * 0.00006
    best_bid = round(last_close - half_spread, 6)
    best_ask = round(last_close + half_spread, 6)
    obi = float(np.clip(clv[-1] * 0.65, -0.9, 0.9))

    return OrderFlowSnapshot(
        symbol=symbol,
        timestamp_ms=int(sub["timestamp"].iloc[-1]),
        best_bid=best_bid,
        best_bid_size=round(float(vol[-1]) * (0.5 + 0.25 * obi), 4),
        best_ask=best_ask,
        best_ask_size=round(float(vol[-1]) * (0.5 - 0.25 * obi), 4),
        mid_price=last_close,
        micro_price=last_close,
        spread_bps=1.2,
        tick_ofi=round(last_flow, 4),
        rolling_ofi_sum=round(float(np.sum(signed_flow)), 4),
        ofi_zscore=round(ofi_z, 3),
        obi_l1=round(obi, 4),
        obi_l5=round(obi, 4),
        bid_depth_top5=round(float(np.sum(vol[-5:])) * 0.52, 2),
        ask_depth_top5=round(float(np.sum(vol[-5:])) * 0.48, 2),
    )


def run_backtest(
    config: Dict,
    symbol: str = "ALL_PARALLEL",
    days: int = 1,
    stride: int = 3,
) -> Dict:
    """
    Executes an event-driven historical evaluation on either a single symbol OR
    all whitelisted markets in parallel (`symbol="ALL_PARALLEL"`), returning plain-English
    profit/loss breakdowns and per-market telemetry.
    """
    exchange = ccxt.bybit({"enableRateLimit": True, "options": {"defaultType": "linear"}})
    whitelist: List[str] = config.get("markets", {}).get(
        "whitelist", ["SOL/USDT", "BTC/USDT", "ETH/USDT", "XRP/USDT", "DOGE/USDT", "SUI/USDT"]
    )
    target_symbols = whitelist if symbol in ("ALL_PARALLEL", "ALL") else [symbol]

    dfs_1m: Dict[str, pd.DataFrame] = {}
    dfs_5m: Dict[str, pd.DataFrame] = {}

    for sym in target_symbols:
        try:
            df1 = fetch_paginated_ohlcv(exchange, sym, "1m", days=days)
            df5 = fetch_paginated_ohlcv(exchange, sym, "5m", days=max(days, 2))
            if len(df1) >= 80:
                dfs_1m[sym] = df1
                dfs_5m[sym] = df5
        except Exception:
            continue

    if not dfs_1m:
        return {"error": f"Insufficient historical bars fetched for {symbol}"}

    bt_config = json.loads(json.dumps(config))
    bt_config["risk"]["cooldown_seconds_per_symbol"] = 0
    risk_mgr = RiskManager(bt_config)
    router = ExecutionRouter(bt_config, risk_mgr, BASE_DIR)
    router.has_live_sandbox_keys = False
    router.trades_ledger_path = BASE_DIR / "logs" / "backtest_trades.jsonl"
    if router.trades_ledger_path.exists():
        router.trades_ledger_path.unlink()
    router.closed_trades.clear()

    strategy = StrategyEngine(bt_config)
    equity_curve: List[Dict] = []

    min_len = min(len(df) for df in dfs_1m.values())
    warmup = 65
    last_closed_bar_by_sym: Dict[str, int] = {s: -10 for s in dfs_1m}

    for i in range(warmup, min_len):
        # 1. Update open positions across all parallel markets first
        for sym, df_1m in dfs_1m.items():
            if sym not in router.open_positions:
                continue
            row = df_1m.iloc[i]
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])
            pos = router.open_positions[sym]

            if pos.side == "LONG":
                if bar_low <= pos.stop_loss_price:
                    router.on_price_tick(sym, pos.stop_loss_price)
                    last_closed_bar_by_sym[sym] = i
                elif bar_high >= pos.take_profit_price:
                    router.on_price_tick(sym, pos.take_profit_price)
                    last_closed_bar_by_sym[sym] = i
                else:
                    router.on_price_tick(sym, bar_close)
            else:
                if bar_high >= pos.stop_loss_price:
                    router.on_price_tick(sym, pos.stop_loss_price)
                    last_closed_bar_by_sym[sym] = i
                elif bar_low <= pos.take_profit_price:
                    router.on_price_tick(sym, pos.take_profit_price)
                    last_closed_bar_by_sym[sym] = i
                else:
                    router.on_price_tick(sym, bar_close)

        # Record equity curve every 15 minutes
        ref_sym = next(iter(dfs_1m))
        ts_ms = int(dfs_1m[ref_sym].iloc[i]["timestamp"])
        if i % 15 == 0 or i == min_len - 1:
            equity_curve.append({
                "timestamp": ts_ms,
                "equity_usd": risk_mgr.current_equity_usd,
            })

        if i % stride != 0:
            continue

        # 2. Scan all unoccupied markets in parallel for new setups
        for sym, df_1m in dfs_1m.items():
            if sym in router.open_positions:
                continue
            if (i - last_closed_bar_by_sym.get(sym, -10)) < 4:
                continue
            if len(router.open_positions) >= risk_mgr.max_concurrent_positions:
                break

            win_1m = df_1m.iloc[max(0, i - 130) : i + 1]
            ind_1m = compute_indicators(win_1m, symbol=sym, timeframe="1m")
            if not ind_1m:
                continue

            df_5m = dfs_5m[sym]
            win_5m = df_5m[df_5m["timestamp"] <= int(win_1m["timestamp"].iloc[-1])].tail(90)
            ind_5m = compute_indicators(win_5m, symbol=sym, timeframe="5m") if len(win_5m) >= 25 else ind_1m
            ofi_snap = synthesize_historical_ofi(win_1m, symbol=sym)

            signal = strategy.evaluate(ind_1m, ind_5m, ofi_snap)
            if signal:
                risk_mgr.last_trade_time_by_symbol[sym] = 0.0
                val = risk_mgr.validate_signal(signal, router.open_positions, ofi_snap.spread_bps)
                if val.approved:
                    pos = router.execute_approved_signal(signal, val, ofi_snap)
                    if pos:
                        pos.opened_at_ms = int(win_1m["timestamp"].iloc[-1])

    # Close any remaining open positions at end of backtest window
    for sym in list(router.open_positions.keys()):
        last_p = float(dfs_1m[sym]["close"].iloc[-1])
        router.close_position(sym, exit_price=last_p, reason="END_OF_BACKTEST")

    perf = router.get_performance_summary()
    risk_state = risk_mgr.get_telemetry()

    return {
        "symbol": "ALL 8 MARKETS (PARALLEL)" if len(target_symbols) > 1 else symbol,
        "markets_tested": list(dfs_1m.keys()),
        "days_evaluated": days,
        "bars_evaluated": min_len * len(dfs_1m),
        "initial_capital_usd": risk_mgr.initial_capital_usd,
        "final_equity_usd": risk_state["current_equity_usd"],
        "net_profit_loss_usd": perf["net_total_profit_loss_usd"],
        "total_return_pct": risk_state["total_return_pct"],
        "max_drawdown_pct": risk_state["max_drawdown_pct"],
        "total_fees_paid_usd": risk_state["total_fees_paid_usd"],
        "performance": perf,
        "equity_curve": equity_curve,
        "trades": router.closed_trades[-60:],
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Argon Quant V5 Multi-Market Parallel Backtest Evaluator")
    parser.add_argument("--symbol", type=str, default="ALL_PARALLEL", help="Symbol or ALL_PARALLEL (default: ALL_PARALLEL)")
    parser.add_argument("--days", type=int, default=1, help="Number of past days of 1m data to evaluate (default: 1)")
    args = parser.parse_args()

    cfg_path = BASE_DIR / "config" / "settings.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print("=" * 82)
    print(f" ARGON QUANT V5 - PARALLEL MULTI-MARKET BACKTEST ({args.symbol}, Past {args.days} Day(s))")
    print("=" * 82)

    res = run_backtest(config, symbol=args.symbol, days=args.days)
    if "error" in res:
        print(f"[!] Error: {res['error']}")
        return 1

    perf = res["performance"]
    net_pnl = res["net_profit_loss_usd"]
    verdict = "PROFIT (UP)" if net_pnl > 0 else ("LOSS (DOWN)" if net_pnl < 0 else "BREAK-EVEN")

    print(f"  Markets Traded in Parallel : {', '.join(res['markets_tested'])}")
    print(f"  Total 1m Candles Scanned   : {res['bars_evaluated']}")
    print("-" * 82)
    print(f"  STARTING MONEY             : ${res['initial_capital_usd']:.2f} USD")
    print(f"  ENDING MONEY               : ${res['final_equity_usd']:.4f} USD")
    print(f"  OVERALL RESULT             : {verdict} -> ${net_pnl:+.4f} USD ({res['total_return_pct']:+.2f}%)")
    print("-" * 82)
    print(f"  Money WON on Winning Trades: +${perf['closed_winnings_usd']:.4f} USD ({perf['winning_trades']} winning trades)")
    print(f"  Money LOST on Losing Trades: -${perf['closed_losses_usd']:.4f} USD ({perf['losing_trades']} losing trades)")
    print(f"  Exchange Fees Paid         : -${res['total_fees_paid_usd']:.4f} USD")
    print(f"  Win Rate / Profit Factor   : {perf['win_rate_pct']:.2f}% Win Rate | PF: {perf['profit_factor']:.2f} | Max DD: {res['max_drawdown_pct']:.2f}%")
    print("-" * 82)
    print("  PER-MARKET PROFIT / LOSS BREAKDOWN:")
    for sym, m in perf.get("per_market", {}).items():
        if m["closed_trades"] > 0:
            tag = "PROFIT" if m["realized_pnl_usd"] >= 0 else "LOSS  "
            print(
                f"    - {sym:<10} : {tag} ${m['realized_pnl_usd']:+.4f} "
                f"(Trades: {m['closed_trades']:>2} | Wins: {m['wins']:>2} [+$"
                f"{m['won_usd']:.3f}] | Losses: {m['losses']:>2} [-${m['lost_usd']:.3f}])"
            )
    print("=" * 82)
    return 0


if __name__ == "__main__":
    sys.exit(main())
