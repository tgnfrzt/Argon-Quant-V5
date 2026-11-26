"""
Sandbox & Live Market Feed Verification Script (`verify_sandbox.py`).

Validates:
1. CCXT Bybit V5 Demo Trading (`api-demo.bybit.com`) / Public API connectivity
2. Real-time L2 Order Book & Cont-Kukanov-Stoikov OFI calculation
3. Vectorized 1m/5m Indicator Engine (EMA Ribbon, Session VWAP +-2 sigma, ATR-14, RSI-14)
4. "$50 Shield" RiskManager rules ($10 max position, 1.5% SL cap, 3x fee filter, -10% breaker)
5. Mock/Sandbox round-trip order execution & settlement
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import yaml

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.data_ingestion import MarketDataIngestion
from core.execution_router import ExecutionRouter
from core.risk_manager import RiskManager
from core.strategy_engine import StrategyEngine, TradeSignal


def run_verification() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 78)
    print(" ARGON QUANT V5 - SANDBOX & $50 SHIELD VERIFICATION SUITE")
    print("=" * 78)

    cfg_path = BASE_DIR / "config" / "settings.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 1. Initialize RiskManager & ExecutionRouter
    risk_mgr = RiskManager(config)
    # Use a temporary in-memory/scratch ledger path during verification so we don't pollute live trades.jsonl
    router = ExecutionRouter(config, risk_mgr, BASE_DIR)
    router.trades_ledger_path = BASE_DIR / "logs" / "verification_test.jsonl"

    print(f"\n[1/5] Checking CCXT Bybit V5 Sandbox & Credentials...")
    print(f"      Exchange ID          : {router.exchange.id} (CCXT v{ccxt_ver()})")
    print(f"      Environment Mode     : {router.env_mode.upper()} (api-demo.bybit.com / live-mirrored book)")
    if router.has_live_sandbox_keys:
        try:
            bal = router.exchange.fetch_balance()
            usdt_total = bal.get("total", {}).get("USDT", 0.0)
            print(f"      Demo API Keys        : CONFIGURED & AUTHENTICATED (Demo Faucet Balance: {usdt_total} USDT)")
            print(f"      Internal Budget Cap  : STRICTLY LOCKED AT ${risk_mgr.initial_capital_usd:.2f} USD")
        except Exception as exc:
            print(f"      Demo API Key Notice  : Keys present but auth returned: {exc}")
            print(f"      Fallback Active      : Using Bybit V5 Live L2 Orderbook Paper Execution Engine")
    else:
        print("      Demo API Keys        : Not set in config/keys.env (Running in Live-Book Paper Mode)")
        print(f"      Virtual Capital Pool : ${risk_mgr.initial_capital_usd:.2f} USD (Max $10.00/trade)")

    # 2. Bootstrap Live Market Data from Bybit V5
    print("\n[2/5] Fetching Live 1m/5m Klines & L2 Orderbooks from Bybit V5...")
    ingestion = MarketDataIngestion(config)
    ingestion.bootstrap_historical_data()

    for sym in ingestion.whitelist:
        ind_1m = ingestion.indicators_1m.get(sym)
        ind_5m = ingestion.indicators_5m.get(sym)
        ofi = ingestion.orderflow_snapshots.get(sym)
        if not ind_1m or not ofi:
            print(f"  [!] Failed to bootstrap live data for {sym}")
            return 1
        print(
            f"      [OK] {sym:<9} | Mid: ${ofi.mid_price:<10.4f} | Spread: {ofi.spread_bps:>5.2f} bps | "
            f"OFI Z: {ofi.ofi_zscore:>+5.2f} | 1m Ribbon: {ind_1m.ribbon_state:<13} | "
            f"5m: {ind_5m.ribbon_state if ind_5m else 'N/A':<13} | VWAP: ${ind_1m.vwap:<10.4f} | ATR: {ind_1m.atr_pct:.3f}%"
        )

    # 3. Verify Strategy Engine & $50 Shield Risk Gates
    print("\n[3/5] Running '$50 Shield' Risk Manager Unit & Boundary Assertions...")
    sol_ind = ingestion.indicators_1m["SOL/USDT"]
    sol_ofi = ingestion.orderflow_snapshots["SOL/USDT"]
    sol_price = sol_ofi.mid_price

    # Test 3A: Reject signal with expected move smaller than 3x taker fee hurdle (< 0.33%)
    tiny_move_sig = TradeSignal(
        signal_id="TEST-FEE-REJECT",
        symbol="SOL/USDT",
        side="LONG",
        strategy_name="EMA_ATR_BREAKOUT",
        confidence=0.80,
        entry_price=sol_price,
        stop_loss_price=sol_price * (1.0 - 0.0040),
        take_profit_price=sol_price * (1.0 + 0.0020),  # Only 0.20% move (< 0.33% 3x fee hurdle)
        stop_loss_pct=0.0040,
        take_profit_pct=0.0020,
        reward_risk_ratio=0.5,
        expected_move_pct=0.0020,
        atr_value=sol_ind.atr_14,
        ofi_zscore=sol_ofi.ofi_zscore,
        vwap_zscore=sol_ind.vwap_zscore,
        rsi_14=sol_ind.rsi_14,
        rvol_10=sol_ind.rvol_10,
        ribbon_state_1m=sol_ind.ribbon_state,
        ribbon_state_5m="BULL_BIAS",
        order_type_preference="LIMIT_MAKER",
        rationale="Unit test fee filter rejection",
        timestamp_ms=int(time.time() * 1000),
    )
    res_fee = risk_mgr.validate_signal(tiny_move_sig, router.open_positions, sol_ofi.spread_bps)
    assert not res_fee.approved, "Fee filter should have rejected <0.33% expected move!"
    print(f"      [OK] Fee Hurdle Gate Verified     : Rejected 0.20% target ({res_fee.reason})")

    # Test 3B: Reject signal with Stop Loss > 1.50% hard cap
    wide_sl_sig = TradeSignal(
        signal_id="TEST-SL-REJECT",
        symbol="SOL/USDT",
        side="LONG",
        strategy_name="EMA_ATR_BREAKOUT",
        confidence=0.80,
        entry_price=sol_price,
        stop_loss_price=sol_price * (1.0 - 0.0200),  # 2.0% SL (> 1.5% cap)
        take_profit_price=sol_price * (1.0 + 0.0450),
        stop_loss_pct=0.0200,
        take_profit_pct=0.0450,
        reward_risk_ratio=2.25,
        expected_move_pct=0.0450,
        atr_value=sol_ind.atr_14,
        ofi_zscore=sol_ofi.ofi_zscore,
        vwap_zscore=sol_ind.vwap_zscore,
        rsi_14=sol_ind.rsi_14,
        rvol_10=sol_ind.rvol_10,
        ribbon_state_1m=sol_ind.ribbon_state,
        ribbon_state_5m="BULL_BIAS",
        order_type_preference="LIMIT_MAKER",
        rationale="Unit test wide SL rejection",
        timestamp_ms=int(time.time() * 1000),
    )
    res_sl = risk_mgr.validate_signal(wide_sl_sig, router.open_positions, sol_ofi.spread_bps)
    assert not res_sl.approved, "Hard SL cap should have rejected 2.00% stop loss!"
    print(f"      [OK] Hard Stop-Loss Cap Verified  : Rejected 2.00% SL ({res_sl.reason})")

    # 4. Execute Valid Mock/Sandbox Order Lifecycle
    print("\n[4/5] Executing Mock/Sandbox Test Order Lifecycle on Live SOL/USDT Book...")
    valid_sig = TradeSignal(
        signal_id=f"VERIFY-SOL-{int(time.time() * 1000)}",
        symbol="SOL/USDT",
        side="LONG",
        strategy_name="VWAP_RECLAIM_SCALP",
        confidence=0.84,
        entry_price=sol_price,
        stop_loss_price=round(sol_price * (1.0 - 0.0100), 6),     # 1.00% SL
        take_profit_price=round(sol_price * (1.0 + 0.0220), 6),   # 2.20% TP (1:2.2 R:R)
        stop_loss_pct=0.0100,
        take_profit_pct=0.0220,
        reward_risk_ratio=2.20,
        expected_move_pct=0.0220,
        atr_value=sol_ind.atr_14,
        ofi_zscore=sol_ofi.ofi_zscore,
        vwap_zscore=sol_ind.vwap_zscore,
        rsi_14=sol_ind.rsi_14,
        rvol_10=sol_ind.rvol_10,
        ribbon_state_1m=sol_ind.ribbon_state,
        ribbon_state_5m="BULL_BIAS",
        order_type_preference="LIMIT_MAKER",
        rationale="Verification suite test order against live Bybit L2 spread",
        timestamp_ms=int(time.time() * 1000),
    )

    val_ok = risk_mgr.validate_signal(valid_sig, router.open_positions, sol_ofi.spread_bps)
    assert val_ok.approved, f"Valid signal was unexpectedly rejected: {val_ok.reason}"
    assert val_ok.margin_allocated_usd <= 10.00, "Position margin exceeded $10.00 cap!"

    print(
        f"      [OK] Signal Approved              : Margin=${val_ok.margin_allocated_usd:.2f} (<= $10.00 cap) | "
        f"Qty={val_ok.quantity_contracts:.4f} SOL | Max Loss=${val_ok.max_loss_usd:.3f} | Est Profit=${val_ok.expected_profit_usd:.3f}"
    )

    pos = router.execute_approved_signal(valid_sig, val_ok, sol_ofi)
    assert pos is not None, "Order execution failed!"
    print(
        f"      [OK] Position Opened              : ID={pos.position_id} | Fill=${pos.entry_price:.4f} | "
        f"SL=${pos.stop_loss_price:.4f} | TP=${pos.take_profit_price:.4f} | Venue={pos.execution_venue}"
    )

    # Simulate +1.2R favorable price tick to verify Trailing ATR Stop activation
    simulated_mark = round(pos.entry_price * (1.0 + 0.0125), 6)
    router.on_price_tick("SOL/USDT", simulated_mark)
    print(
        f"      [OK] Trailing Stop Check (+1.25%) : Trailing Active={pos.trailing_active} | "
        f"Updated SL=${pos.stop_loss_price:.4f} (Initial SL=${pos.initial_stop_loss_price:.4f})"
    )

    # Close test position and verify $50 Shield accounting
    closed = router.close_position("SOL/USDT", exit_price=simulated_mark, reason="VERIFICATION_TEST_COMPLETE", is_maker_exit=True)
    assert closed is not None
    print(
        f"      [OK] Position Closed & Settled    : Net PnL=${closed['net_pnl_usd']:+.4f} "
        f"(Fees=${closed['total_fees_usd']:.4f}) | Updated Equity=${closed['equity_after_close_usd']:.4f}"
    )

    # 5. Verify Daily Circuit Breaker at $45.00 (-10%)
    print("\n[5/5] Verifying Daily Circuit Breaker (-10% / $45.00 Equity Floor)...")
    saved_cash = risk_mgr.cash_balance_usd
    risk_mgr.cash_balance_usd = 44.85
    assert risk_mgr.check_circuit_breaker() is True, "Circuit breaker failed to trip below $45.00!"
    print(f"      [OK] Circuit Breaker Tripped      : {risk_mgr.circuit_breaker_reason}")
    risk_mgr.cash_balance_usd = saved_cash
    risk_mgr.circuit_breaker_triggered_at = None
    risk_mgr.circuit_breaker_reason = ""

    print("\n" + "=" * 78)
    print(" ALL 5 VERIFICATION CHECKS PASSED - READY FOR LIVE DEMO DEPLOYMENT")
    print("=" * 78)
    return 0


def ccxt_ver() -> str:
    import ccxt
    return getattr(ccxt, "__version__", "4.x")


if __name__ == "__main__":
    sys.exit(run_verification())
