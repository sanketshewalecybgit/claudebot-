# =============================================================================
# amd_strategy.py — Strategy 2 Signal Generator (AMD Stop Hunt)
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Implements David Perk's AMD (Accumulation, Manipulation, Distribution) model.
#
# Phase 1 — ACCUMULATION  (00:00–07:00 UTC):
#   Build the Asian session range: asian_high, asian_low, asian_mid.
#   No trading during this phase.
#
# Phase 2 — MANIPULATION  (08:00+ UTC / London Open):
#   Watch for a Liquidity Sweep candle that wicks outside the Asian range
#   but closes back inside. That's smart money stopping out retail.
#
# Phase 3 — DISTRIBUTION  (entry):
#   Enter in the direction opposite to the wick (counter-sweep).
#   SL = wick extreme ± ATR buffer. TP = asian_mid.
#
# No ML scoring is applied to AMD signals.
# =============================================================================

import logging
from datetime import datetime, timezone

import pandas as pd

import config

logger = logging.getLogger(__name__)


class AMDStrategy:

    def __init__(self):
        # State persisted across loop iterations
        self._asian_high:  float | None = None
        self._asian_low:   float | None = None
        self._asian_mid:   float | None = None
        self._asian_built: bool = False    # True once the range is fully computed
        self._session_date: str | None = None  # "YYYY-MM-DD" of the current range
        self._signal_fired: bool = False   # Prevent multiple signals per session

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_signal(self, df: pd.DataFrame) -> dict | None:
        """
        Main entry point called every tick from main.py (Strategy 2 mode).

        Args:
            df: Indicator-enriched M15 DataFrame (ATR, RSI, Volume_SMA attached).

        Returns:
            Signal dict or None.

        Signal dict schema:
            {
                "direction":    "BUY" | "SELL",
                "strategy":     "AMD",
                "sl_price":     float,   # Exact SL price (not ATR mult — calculated here)
                "tp_price":     float,   # Exact TP price (asian_mid)
                "reason":       str,
                "wick_low":     float,   # For LONG: the manipulation wick low
                "wick_high":    float,   # For SHORT: the manipulation wick high
                "asian_high":   float,
                "asian_low":    float,
                "asian_mid":    float,
            }
        """
        if df is None or len(df) < 5:
            return None

        now_utc = datetime.now(timezone.utc)
        today   = now_utc.strftime("%Y-%m-%d")
        hour    = now_utc.hour

        # Reset state on a new calendar day
        if self._session_date != today:
            self._reset_session(today)

        # ── PHASE 1: Build the Asian range ─────────────────────────────
        if config.ASIAN_SESSION_START <= hour < config.ASIAN_SESSION_END:
            self._build_asian_range(df, today)
            return None  # No trading during accumulation

        # ── PHASE 2 / 3: London Manipulation + Entry ───────────────────
        if hour >= config.LONDON_OPEN_HOUR:
            if not self._asian_built:
                logger.debug("[AMD] Asian range not built yet — skipping.")
                return None

            if self._signal_fired:
                return None   # One signal per session only

            return self._detect_liquidity_sweep(df)

        # Pre-Asian or gap window — do nothing
        return None

    def get_asian_range(self) -> dict:
        """Returns the current session's Asian range for UI display."""
        return {
            "asian_high": self._asian_high,
            "asian_low":  self._asian_low,
            "asian_mid":  self._asian_mid,
            "built":      self._asian_built,
        }

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def _reset_session(self, today: str) -> None:
        """Clears all state for a fresh trading day."""
        logger.info(f"[AMD] New session detected ({today}). Resetting Asian range.")
        self._asian_high   = None
        self._asian_low    = None
        self._asian_mid    = None
        self._asian_built  = False
        self._signal_fired = False
        self._session_date = today

    def _build_asian_range(self, df: pd.DataFrame, today: str) -> None:
        """
        Filters the DataFrame to candles whose index falls within today's
        Asian session window (00:00–07:00 UTC) and computes the range.
        """
        # df.index is UTC-aware after DataHandler processing
        session_start = pd.Timestamp(f"{today} 00:00:00", tz="UTC")
        session_end   = pd.Timestamp(f"{today} 07:00:00", tz="UTC")

        asian_df = df[
            (df.index >= session_start) &
            (df.index <  session_end)
        ]

        if asian_df.empty:
            return

        self._asian_high  = float(asian_df["high"].max())
        self._asian_low   = float(asian_df["low"].min())
        self._asian_mid   = (self._asian_high + self._asian_low) / 2.0
        self._asian_built = True

        logger.info(
            f"[AMD] Asian range built — High:{self._asian_high:.2f} | "
            f"Low:{self._asian_low:.2f} | Mid:{self._asian_mid:.2f}"
        )

    # ------------------------------------------------------------------
    # Liquidity Sweep Detection
    # ------------------------------------------------------------------

    def _detect_liquidity_sweep(self, df: pd.DataFrame) -> dict | None:
        """
        Scans the most recent completed candle for a manipulation sweep.

        LONG (Bullish) — Stop Hunt below asian_low:
          ✓ Candle low  < asian_low  (wick swept below)
          ✓ Candle close >= asian_low (closed back inside the range)
          ✓ tick_volume > 1.5 × Volume_SMA (institutional volume spike)
          ✓ RSI < AMD_RSI_OVERSOLD (30) — oversold confluence

        LONG SL:   wick_low - (ATR * AMD_ATR_BUFFER)
        LONG TP:   asian_mid

        SHORT (Bearish) — Stop Hunt above asian_high:
          ✓ Candle high  > asian_high  (wick swept above)
          ✓ Candle close <= asian_high (closed back inside the range)
          ✓ tick_volume > 1.5 × Volume_SMA
          ✓ RSI > AMD_RSI_OVERBOUGHT (70) — overbought confluence

        SHORT SL:  wick_high + (ATR * AMD_ATR_BUFFER)
        SHORT TP:  asian_mid
        """
        # Use the second-to-last candle to avoid acting on a still-forming bar
        if len(df) < 2:
            return None

        candle    = df.iloc[-2]
        c_open    = float(candle["open"])
        c_high    = float(candle["high"])
        c_low     = float(candle["low"])
        c_close   = float(candle["close"])
        c_vol     = float(candle.get("tick_volume", 0))
        vol_sma   = float(candle.get("Volume_SMA",   0))
        rsi       = float(candle.get("RSI",           50))
        atr       = float(candle.get("ATR",           0))

        if vol_sma == 0 or atr == 0:
            return None

        vol_spike_ok = c_vol > (vol_sma * config.AMD_VOL_SPIKE)

        # ── LONG: Sweep below asian_low ────────────────────────────────
        if (
            self._asian_low is not None
            and c_low < self._asian_low          # Wick swept below
            and c_close >= self._asian_low       # Closed back inside
            and vol_spike_ok
            and rsi < config.AMD_RSI_OVERSOLD
        ):
            sl_price = c_low - (atr * config.AMD_ATR_BUFFER)
            tp_price = self._asian_mid

            # Sanity: TP must be above entry (close), SL must be below
            if tp_price <= c_close or sl_price >= c_close:
                logger.warning("[AMD] LONG geometry invalid — skipping signal.")
                return None

            self._signal_fired = True
            signal = {
                "direction":  "BUY",
                "strategy":   "AMD",
                "sl_price":   round(sl_price, 2),
                "tp_price":   round(tp_price, 2),
                "wick_low":   c_low,
                "wick_high":  None,
                "asian_high": self._asian_high,
                "asian_low":  self._asian_low,
                "asian_mid":  self._asian_mid,
                "reason": (
                    f"AMD LONG | Sweep below Asian Low {self._asian_low:.2f} | "
                    f"Close={c_close:.2f} | Wick={c_low:.2f} | "
                    f"Vol={c_vol:.0f}>{vol_sma*config.AMD_VOL_SPIKE:.0f} | "
                    f"RSI={rsi:.1f}<{config.AMD_RSI_OVERSOLD} | "
                    f"SL={sl_price:.2f} | TP={tp_price:.2f}(AsianMid)"
                ),
            }
            logger.info(f"[AMD] Signal: {signal['reason']}")
            return signal

        # ── SHORT: Sweep above asian_high ──────────────────────────────
        if (
            self._asian_high is not None
            and c_high > self._asian_high         # Wick swept above
            and c_close <= self._asian_high       # Closed back inside
            and vol_spike_ok
            and rsi > config.AMD_RSI_OVERBOUGHT
        ):
            sl_price = c_high + (atr * config.AMD_ATR_BUFFER)
            tp_price = self._asian_mid

            # Sanity: TP must be below entry (close), SL must be above
            if tp_price >= c_close or sl_price <= c_close:
                logger.warning("[AMD] SHORT geometry invalid — skipping signal.")
                return None

            self._signal_fired = True
            signal = {
                "direction":  "SELL",
                "strategy":   "AMD",
                "sl_price":   round(sl_price, 2),
                "tp_price":   round(tp_price, 2),
                "wick_low":   None,
                "wick_high":  c_high,
                "asian_high": self._asian_high,
                "asian_low":  self._asian_low,
                "asian_mid":  self._asian_mid,
                "reason": (
                    f"AMD SHORT | Sweep above Asian High {self._asian_high:.2f} | "
                    f"Close={c_close:.2f} | Wick={c_high:.2f} | "
                    f"Vol={c_vol:.0f}>{vol_sma*config.AMD_VOL_SPIKE:.0f} | "
                    f"RSI={rsi:.1f}>{config.AMD_RSI_OVERBOUGHT} | "
                    f"SL={sl_price:.2f} | TP={tp_price:.2f}(AsianMid)"
                ),
            }
            logger.info(f"[AMD] Signal: {signal['reason']}")
            return signal

        return None
