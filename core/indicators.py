"""
Vectorized Technical Analysis & Microstructure Indicator Engine.

Implements researched high-frequency and intraday indicators:
1. Cont-Kukanov-Stoikov (2014) L2 Order Flow Imbalance (OFI) with multi-level depth weighting
2. EMA Ribbon (9, 12, 15, 18, 21, 55) trend alignment & expansion/chop detection
3. Intraday Session VWAP with +-1 sigma and +-2 sigma institutional standard deviation bands
4. Wilder's ATR(14) for dynamic volatility-adjusted stop placement
5. Wilder's RSI(14) and Relative Volume (RVOL) confirmation
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from typing import Deque, Dict, List, Optional, Tuple
import math
import numpy as np
import pandas as pd


@dataclass
class OrderFlowSnapshot:
    """Real-time L2 Order Book & Cont-Kukanov-Stoikov OFI snapshot."""
    symbol: str
    timestamp_ms: int
    best_bid: float
    best_bid_size: float
    best_ask: float
    best_ask_size: float
    mid_price: float
    micro_price: float
    spread_bps: float
    tick_ofi: float
    rolling_ofi_sum: float
    ofi_zscore: float
    obi_l1: float
    obi_l5: float
    bid_depth_top5: float
    ask_depth_top5: float

    def to_dict(self) -> Dict:
        return asdict(self)


class OFICalculator:
    """
    Implements the Cont-Kukanov-Stoikov (2014) Order Flow Imbalance (OFI) model
    extended with multi-level L2 depth decay weighting to mitigate L1 quote stuffing.
    """

    def __init__(self, window_size: int = 40) -> None:
        self.window_size = max(10, int(window_size))
        self.ofi_queue: Deque[float] = deque(maxlen=self.window_size)
        self.prev_bids: Optional[List[Tuple[float, float]]] = None
        self.prev_asks: Optional[List[Tuple[float, float]]] = None
        self._level_weights = [math.exp(-0.35 * i) for i in range(5)]

    @staticmethod
    def _compute_level_ofi(
        curr_p: float,
        curr_v: float,
        prev_p: float,
        prev_v: float,
        is_bid: bool,
    ) -> float:
        """Computes single-level Cont-Kukanov-Stoikov contribution w_b or w_a."""
        if is_bid:
            if curr_p > prev_p:
                return curr_v
            elif curr_p < prev_p:
                return -prev_v
            else:
                return curr_v - prev_v
        else:
            # Ask contribution w_a; total OFI = w_b - w_a
            if curr_p > prev_p:
                return -prev_v
            elif curr_p < prev_p:
                return curr_v
            else:
                return -(curr_v - prev_v)

    def update_orderbook(
        self,
        symbol: str,
        bids: List[List[float]],
        asks: List[List[float]],
        timestamp_ms: int = 0,
    ) -> Optional[OrderFlowSnapshot]:
        """
        Ingests an L2 orderbook snapshot (lists of [price, size]) and returns
        the updated OrderFlowSnapshot with tick OFI and rolling OFI Z-Score.
        """
        if not bids or not asks:
            return None

        top_bids = [(float(b[0]), float(b[1])) for b in bids[:5] if float(b[0]) > 0]
        top_asks = [(float(a[0]), float(a[1])) for a in asks[:5] if float(a[0]) > 0]
        if not top_bids or not top_asks:
            return None

        best_bid, best_bid_size = top_bids[0]
        best_ask, best_ask_size = top_asks[0]
        mid_price = 0.5 * (best_bid + best_ask)
        if mid_price <= 0:
            return None

        denom_l1 = best_bid_size + best_ask_size
        micro_price = (
            (best_bid * best_ask_size + best_ask * best_bid_size) / denom_l1
            if denom_l1 > 0
            else mid_price
        )
        spread_bps = ((best_ask - best_bid) / mid_price) * 10000.0
        obi_l1 = (best_bid_size - best_ask_size) / denom_l1 if denom_l1 > 0 else 0.0

        bid_depth_5 = sum(v for _, v in top_bids)
        ask_depth_5 = sum(v for _, v in top_asks)
        denom_l5 = bid_depth_5 + ask_depth_5
        obi_l5 = (bid_depth_5 - ask_depth_5) / denom_l5 if denom_l5 > 0 else 0.0

        tick_ofi = 0.0
        if self.prev_bids is not None and self.prev_asks is not None:
            num_levels = min(len(top_bids), len(top_asks), len(self.prev_bids), len(self.prev_asks), 5)
            for lvl in range(num_levels):
                weight = self._level_weights[lvl]
                wb = self._compute_level_ofi(
                    top_bids[lvl][0],
                    top_bids[lvl][1],
                    self.prev_bids[lvl][0],
                    self.prev_bids[lvl][1],
                    is_bid=True,
                )
                wa = self._compute_level_ofi(
                    top_asks[lvl][0],
                    top_asks[lvl][1],
                    self.prev_asks[lvl][0],
                    self.prev_asks[lvl][1],
                    is_bid=False,
                )
                tick_ofi += weight * (wb - wa)
            self.ofi_queue.append(tick_ofi)
        else:
            # Seed initial state with L1 imbalance so early ticks have context
            self.ofi_queue.append(best_bid_size - best_ask_size)

        self.prev_bids = top_bids
        self.prev_asks = top_asks

        arr = np.array(self.ofi_queue, dtype=np.float64)
        rolling_sum = float(np.sum(arr))
        std = float(np.std(arr))
        n = len(arr)
        if std > 1e-9 and n >= 3:
            # Standardized sum / mean Z-score combined with L5 book pressure
            raw_z = float(np.mean(arr) / (std / math.sqrt(min(n, 16))))
            ofi_zscore = float(np.clip(0.75 * raw_z + 1.25 * obi_l5, -5.0, 5.0))
        else:
            ofi_zscore = float(np.clip(obi_l5 * 2.5, -5.0, 5.0))

        return OrderFlowSnapshot(
            symbol=symbol,
            timestamp_ms=timestamp_ms,
            best_bid=best_bid,
            best_bid_size=best_bid_size,
            best_ask=best_ask,
            best_ask_size=best_ask_size,
            mid_price=mid_price,
            micro_price=micro_price,
            spread_bps=round(spread_bps, 3),
            tick_ofi=round(tick_ofi, 4),
            rolling_ofi_sum=round(rolling_sum, 4),
            ofi_zscore=round(ofi_zscore, 3),
            obi_l1=round(obi_l1, 4),
            obi_l5=round(obi_l5, 4),
            bid_depth_top5=round(bid_depth_5, 4),
            ask_depth_top5=round(ask_depth_5, 4),
        )


@dataclass
class IndicatorSnapshot:
    """Complete vectorized technical analysis snapshot for a symbol."""
    symbol: str
    timeframe: str
    timestamp_ms: int
    close: float
    high: float
    low: float
    volume: float
    ema_9: float
    ema_12: float
    ema_15: float
    ema_18: float
    ema_21: float
    ema_55: float
    ribbon_state: str          # "BULLISH_STACK", "BEARISH_STACK", "BULL_BIAS", "BEAR_BIAS", "TANGLED_CHOP"
    ribbon_spread_pct: float   # (max_fast_ema - min_fast_ema) / close * 100
    ema_slope_pct: float       # 3-bar EMA9 rate of change (%)
    vwap: float
    vwap_std: float
    vwap_upper_1sd: float
    vwap_lower_1sd: float
    vwap_upper_2sd: float
    vwap_lower_2sd: float
    vwap_zscore: float
    atr_14: float
    atr_pct: float
    rsi_14: float
    rvol_10: float

    def to_dict(self) -> Dict:
        return asdict(self)


def compute_indicators(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str = "1m",
    ema_periods: Optional[List[int]] = None,
    atr_period: int = 14,
    rsi_period: int = 14,
    vol_sma_period: int = 10,
) -> Optional[IndicatorSnapshot]:
    """
    Computes vectorized EMA Ribbon, Session VWAP + StdDev bands, Wilder's ATR(14),
    RSI(14), and Relative Volume (RVOL) from an OHLCV DataFrame.

    Expected DataFrame columns: ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    """
    if df is None or len(df) < 25:
        return None

    if ema_periods is None:
        ema_periods = [9, 12, 15, 18, 21, 55]

    work = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=["high", "low", "close"]).reset_index(drop=True)
    if len(work) < 25:
        return None

    close_s = work["close"]
    high_s = work["high"]
    low_s = work["low"]
    vol_s = work["volume"].fillna(0.0).clip(lower=1e-9)

    # 1. EMA Ribbon (9, 12, 15, 18, 21, 55)
    emas: Dict[int, pd.Series] = {}
    for p in ema_periods:
        emas[p] = close_s.ewm(span=p, adjust=False).mean()

    ema_9 = float(emas[9].iloc[-1])
    ema_12 = float(emas[12].iloc[-1])
    ema_15 = float(emas[15].iloc[-1])
    ema_18 = float(emas[18].iloc[-1])
    ema_21 = float(emas[21].iloc[-1])
    ema_55 = float(emas[55].iloc[-1])
    last_close = float(close_s.iloc[-1])

    ema_9_prev3 = float(emas[9].iloc[-4]) if len(emas[9]) >= 4 else ema_9
    ema_slope_pct = ((ema_9 - ema_9_prev3) / max(ema_9_prev3, 1e-9)) * 100.0

    fast_emas = [ema_9, ema_12, ema_15, ema_18, ema_21]
    ribbon_spread_pct = ((max(fast_emas) - min(fast_emas)) / max(last_close, 1e-9)) * 100.0

    # Determine Ribbon structural alignment
    is_bull_stack = ema_9 > ema_12 > ema_15 > ema_18 > ema_21 and ema_21 >= ema_55 * 0.9995
    is_bear_stack = ema_9 < ema_12 < ema_15 < ema_18 < ema_21 and ema_21 <= ema_55 * 1.0005

    if is_bull_stack and ribbon_spread_pct >= 0.03:
        ribbon_state = "BULLISH_STACK"
    elif is_bear_stack and ribbon_spread_pct >= 0.03:
        ribbon_state = "BEARISH_STACK"
    elif ema_9 > ema_21 and last_close > ema_21:
        ribbon_state = "BULL_BIAS"
    elif ema_9 < ema_21 and last_close < ema_21:
        ribbon_state = "BEAR_BIAS"
    else:
        ribbon_state = "TANGLED_CHOP"

    # 2. Session / Rolling Intraday VWAP + Standard Deviation Bands
    # Use rolling 120-bar intraday institutional window so VWAP std stays responsive across UTC midnight
    vwap_window = min(len(work), 120)
    sub_high = high_s.iloc[-vwap_window:]
    sub_low = low_s.iloc[-vwap_window:]
    sub_close = close_s.iloc[-vwap_window:]
    sub_vol = vol_s.iloc[-vwap_window:]

    typical_price = (sub_high + sub_low + sub_close) / 3.0
    cum_vol = sub_vol.cumsum()
    cum_pv = (typical_price * sub_vol).cumsum()
    vwap_series = cum_pv / cum_vol.clip(lower=1e-9)
    vwap = float(vwap_series.iloc[-1])

    # Volume-weighted variance around VWAP
    sq_diff = (typical_price - vwap_series) ** 2
    vwap_var = float((sq_diff * sub_vol).sum() / max(float(sub_vol.sum()), 1e-9))
    vwap_std = max(math.sqrt(max(vwap_var, 0.0)), last_close * 0.0005)

    vwap_upper_1sd = vwap + 1.0 * vwap_std
    vwap_lower_1sd = vwap - 1.0 * vwap_std
    vwap_upper_2sd = vwap + 2.0 * vwap_std
    vwap_lower_2sd = vwap - 2.0 * vwap_std
    vwap_zscore = (last_close - vwap) / vwap_std if vwap_std > 0 else 0.0

    # 3. Wilder's ATR(14)
    prev_close = close_s.shift(1)
    tr1 = high_s - low_s
    tr2 = (high_s - prev_close).abs()
    tr3 = (low_s - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_series = true_range.ewm(alpha=1.0 / atr_period, adjust=False).mean()
    atr_14 = float(atr_series.iloc[-1])
    atr_pct = (atr_14 / max(last_close, 1e-9)) * 100.0

    # 4. Wilder's RSI(14)
    delta = close_s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, 1e-9)
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    rsi_14 = float(rsi_series.iloc[-1])

    # 5. Relative Volume (RVOL) over past 10 bars
    # Compare recent completed / active volume pace against 10-bar SMA
    vol_sma = float(vol_s.iloc[-vol_sma_period - 1 : -1].mean()) if len(vol_s) > vol_sma_period else float(vol_s.mean())
    curr_vol = float(vol_s.iloc[-1])
    prev_vol = float(vol_s.iloc[-2]) if len(vol_s) >= 2 else curr_vol
    effective_vol = max(curr_vol, prev_vol)
    rvol_10 = effective_vol / max(vol_sma, 1e-9)

    ts_ms = int(work["timestamp"].iloc[-1]) if "timestamp" in work.columns else 0

    return IndicatorSnapshot(
        symbol=symbol,
        timeframe=timeframe,
        timestamp_ms=ts_ms,
        close=round(last_close, 6),
        high=round(float(high_s.iloc[-1]), 6),
        low=round(float(low_s.iloc[-1]), 6),
        volume=round(curr_vol, 4),
        ema_9=round(ema_9, 6),
        ema_12=round(ema_12, 6),
        ema_15=round(ema_15, 6),
        ema_18=round(ema_18, 6),
        ema_21=round(ema_21, 6),
        ema_55=round(ema_55, 6),
        ribbon_state=ribbon_state,
        ribbon_spread_pct=round(ribbon_spread_pct, 4),
        ema_slope_pct=round(ema_slope_pct, 4),
        vwap=round(vwap, 6),
        vwap_std=round(vwap_std, 6),
        vwap_upper_1sd=round(vwap_upper_1sd, 6),
        vwap_lower_1sd=round(vwap_lower_1sd, 6),
        vwap_upper_2sd=round(vwap_upper_2sd, 6),
        vwap_lower_2sd=round(vwap_lower_2sd, 6),
        vwap_zscore=round(vwap_zscore, 3),
        atr_14=round(atr_14, 6),
        atr_pct=round(atr_pct, 4),
        rsi_14=round(rsi_14, 2),
        rvol_10=round(rvol_10, 2),
    )


def compute_gjr_garch_volatility(closes: np.ndarray) -> Dict:
    """Asymmetric GJR-GARCH(1,1) 1m volatility forecast & continuous volatility-target scalar."""
    if closes is None or len(closes) < 5:
        return {"gjr_vol_1m_pct": 0.25, "annualized_vol_pct": 0.0, "vol_target_scalar": 1.0}

    safe_closes = np.clip(np.asarray(closes, dtype=np.float64), 1e-12, None)
    rets = np.diff(np.log(safe_closes)) * 100.0
    if len(rets) < 4:
        return {"gjr_vol_1m_pct": 0.25, "annualized_vol_pct": 0.0, "vol_target_scalar": 1.0}

    var_u = max(float(np.var(rets)), 1e-6)
    alpha, gamma, beta = 0.06, 0.10, 0.84
    omega = max(1e-8, var_u * (1.0 - alpha - beta - 0.5 * gamma))
    h = var_u
    for r in rets:
        r_f = float(r)
        lev = gamma * (r_f * r_f) if r_f < 0.0 else 0.0
        h = max(1e-8, omega + alpha * (r_f * r_f) + lev + beta * h)

    gjr_vol_1m_pct = math.sqrt(h)
    annualized_vol_pct = gjr_vol_1m_pct * math.sqrt(525600.0)
    target_1m_vol = 0.25
    vol_target_scalar = min(1.35, max(0.35, target_1m_vol / max(gjr_vol_1m_pct, 1e-4)))
    return {
        "gjr_vol_1m_pct": round(gjr_vol_1m_pct, 4),
        "annualized_vol_pct": round(annualized_vol_pct, 1),
        "vol_target_scalar": round(vol_target_scalar, 3),
    }


def compute_kalman_fair_price(closes: np.ndarray) -> Dict:
    """1D scalar Kalman filter estimating latent fair price and innovation z-score from noisy ticks."""
    if closes is None or len(closes) < 3:
        px = float(closes[-1]) if (closes is not None and len(closes) > 0) else 0.0
        return {"kalman_fair_price": px, "kalman_zscore": 0.0}

    arr = np.asarray(closes, dtype=np.float64)
    last_px = float(arr[-1])
    diffs = np.diff(arr)
    r_meas = max(float(np.var(diffs)) * 0.6, (last_px * 0.0002) ** 2, 1e-18)
    q_proc = r_meas * 0.12

    x_hat = float(arr[0])
    p_err = r_meas
    for z in arr[1:]:
        p_pred = p_err + q_proc
        k_gain = p_pred / max(p_pred + r_meas, 1e-18)
        x_hat = x_hat + k_gain * (float(z) - x_hat)
        p_err = (1.0 - k_gain) * p_pred

    innov_std = max(math.sqrt(max(p_err + r_meas, 0.0)), last_px * 0.0003, 1e-12)
    zscore = (last_px - x_hat) / innov_std
    prec = 8 if abs(x_hat) < 0.01 else 6
    return {
        "kalman_fair_price": round(x_hat, prec),
        "kalman_zscore": round(zscore, 3),
    }


def compute_tail_risk_metrics(closes: np.ndarray, horizon_bars: int = 15) -> Dict:
    """Computes empirical excess kurtosis and worst-5% Expected Shortfall (ES_5%) in percent."""
    if closes is None or len(closes) < 6:
        return {"kurtosis": 0.0, "es_5pct": 0.0}

    arr = np.clip(np.asarray(closes, dtype=np.float64), 1e-12, None)
    step = horizon_bars if len(arr) >= horizon_bars + 12 else 1
    rets = ((arr[step:] - arr[:-step]) / arr[:-step]) * 100.0
    if len(rets) < 4:
        return {"kurtosis": 0.0, "es_5pct": 0.0}

    mu = float(np.mean(rets))
    centered = rets - mu
    m2 = float(np.mean(centered ** 2))
    m4 = float(np.mean(centered ** 4))
    kurt = ((m4 / (m2 * m2)) - 3.0) if m2 > 1e-12 else 0.0

    q5 = float(np.percentile(rets, 5.0))
    tail = rets[rets <= q5]
    es_5pct = float(np.mean(tail)) if len(tail) > 0 else q5
    return {
        "kurtosis": round(kurt, 2),
        "es_5pct": round(es_5pct, 3),
    }


def evaluate_time_machine_odds(
    df: Optional[pd.DataFrame],
    side: str,
    sl_pct: float,
    tp_pct: float,
    rt_cost_pct: float = 0.0011,
    horizon_bars: int = 25,
) -> Dict:
    """
    Deterministic vectorized pre-trade 'Time Machine' (inspired by Jakeschincariol/day-trader-skill).
    Replays every valid historical entry bar across the asset's own recent real OHLCV candles
    (0% randomness) to compute honest empirical Target-First vs. Stop-First probabilities and
    fee-adjusted Expected Value in R-multiples before risking a dollar.
    """
    neutral_tail = {
        "gjr_vol_1m_pct": 0.25,
        "vol_target_scalar": 1.0,
        "kalman_fair_price": 0.0,
        "kalman_zscore": 0.0,
        "kurtosis": 0.0,
        "es_5pct": 0.0,
    }
    if df is None or len(df) < 20 or sl_pct <= 0 or tp_pct <= 0:
        return {
            "paths": 0,
            "target_pct": 0.0,
            "stop_pct": 0.0,
            "neither_pct": 100.0,
            "expected_r": 0.0,
            "passed": True,
            "verdict": "INSUFFICIENT_HISTORY",
            **neutral_tail,
        }

    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64)
    lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(closes) & np.isfinite(highs) & np.isfinite(lows) & (closes > 0)
    closes, highs, lows = closes[valid_mask], highs[valid_mask], lows[valid_mask]
    n = len(closes)
    if n < 20:
        return {
            "paths": 0,
            "target_pct": 0.0,
            "stop_pct": 0.0,
            "neither_pct": 100.0,
            "expected_r": 0.0,
            "passed": True,
            "verdict": "INSUFFICIENT_HISTORY",
            **neutral_tail,
        }

    gjr = compute_gjr_garch_volatility(closes)
    kal = compute_kalman_fair_price(closes)
    tail = compute_tail_risk_metrics(closes)

    rr = tp_pct / max(sl_pct, 1e-9)
    fee_r = rt_cost_pct / max(sl_pct, 1e-9)
    is_long = side.upper() == "LONG"

    wins = 0
    losses = 0
    timeouts = 0
    timeout_r_sum = 0.0
    max_start = n - 6

    for i in range(max_start):
        entry = closes[i]
        end_j = min(n, i + 1 + horizon_bars)
        fwd_h = highs[i + 1 : end_j]
        fwd_l = lows[i + 1 : end_j]
        if len(fwd_h) == 0:
            continue

        if is_long:
            tp_lvl = entry * (1.0 + tp_pct)
            sl_lvl = entry * (1.0 - sl_pct)
            tp_hits = np.flatnonzero(fwd_h >= tp_lvl)
            sl_hits = np.flatnonzero(fwd_l <= sl_lvl)
        else:
            tp_lvl = entry * (1.0 - tp_pct)
            sl_lvl = entry * (1.0 + sl_pct)
            tp_hits = np.flatnonzero(fwd_l <= tp_lvl)
            sl_hits = np.flatnonzero(fwd_h >= sl_lvl)

        first_tp = int(tp_hits[0]) if len(tp_hits) > 0 else 999999
        first_sl = int(sl_hits[0]) if len(sl_hits) > 0 else 999999

        # Conservative tie-break: if SL & TP trigger in the same bar, assume SL hit first
        if first_sl <= first_tp and first_sl < 999999:
            losses += 1
        elif first_tp < first_sl and first_tp < 999999:
            wins += 1
        else:
            timeouts += 1
            exit_px = closes[end_j - 1]
            raw_ret = ((exit_px - entry) / entry) if is_long else ((entry - exit_px) / entry)
            timeout_r_sum += raw_ret / max(sl_pct, 1e-9)

    total = wins + losses + timeouts
    if total == 0:
        return {
            "paths": 0,
            "target_pct": 0.0,
            "stop_pct": 0.0,
            "neither_pct": 100.0,
            "expected_r": 0.0,
            "passed": True,
            "verdict": "INSUFFICIENT_HISTORY",
            "gjr_vol_1m_pct": gjr["gjr_vol_1m_pct"],
            "vol_target_scalar": gjr["vol_target_scalar"],
            "kalman_fair_price": kal["kalman_fair_price"],
            "kalman_zscore": kal["kalman_zscore"],
            "kurtosis": tail["kurtosis"],
            "es_5pct": tail["es_5pct"],
        }

    p_win = wins / total
    p_loss = losses / total
    p_neither = timeouts / total
    expected_r = (p_win * rr) - p_loss + (timeout_r_sum / total) - fee_r

    if expected_r > 0.02:
        verdict = "FAVORABLE"
        passed = True
    elif expected_r >= -0.08:
        verdict = "COIN_FLIP"
        passed = False
    else:
        verdict = "STOP_LEANING"
        passed = False

    return {
        "paths": total,
        "target_pct": round(p_win * 100.0, 1),
        "stop_pct": round(p_loss * 100.0, 1),
        "neither_pct": round(p_neither * 100.0, 1),
        "expected_r": round(expected_r, 3),
        "passed": passed,
        "verdict": verdict,
        "gjr_vol_1m_pct": gjr["gjr_vol_1m_pct"],
        "vol_target_scalar": gjr["vol_target_scalar"],
        "kalman_fair_price": kal["kalman_fair_price"],
        "kalman_zscore": kal["kalman_zscore"],
        "kurtosis": tail["kurtosis"],
        "es_5pct": tail["es_5pct"],
    }
