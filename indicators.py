# =============================================================================
# indicators.py — The Math Engine
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# All methods are pure static functions that receive a DataFrame, compute a
# new column (or columns) in-place, and return the same DataFrame.
# This keeps the pipeline fully composable:
#   df = Indicators.add_ema(df, 200)
#   df = Indicators.add_atr(df)
#   df = Indicators.add_rsi(df)
#   ...
# =============================================================================

import logging
import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


class Indicators:
    """
    Vectorised, side-effect-free indicator calculations.
    Each method mutates the DataFrame in-place AND returns it for chaining.
    """

    # ------------------------------------------------------------------
    # EXPONENTIAL MOVING AVERAGE
    # ------------------------------------------------------------------

    @staticmethod
    def add_ema(df: pd.DataFrame, period: int, source_col: str = "close") -> pd.DataFrame:
        """
        Appends an EMA column named  EMA_<period>  to df.

        Args:
            df:         OHLCV DataFrame
            period:     EMA length (e.g. 8, 13, 21, 50, 100, 200)
            source_col: Column to calculate EMA on (default 'close')
        """
        col_name = f"EMA_{period}"
        df[col_name] = (
            df[source_col]
            .ewm(span=period, adjust=False)
            .mean()
        )
        return df

    @staticmethod
    def add_all_emas(df: pd.DataFrame) -> pd.DataFrame:
        """
        Convenience method — adds all Fibonacci + Institutional EMAs
        defined in config (8, 13, 21, 50, 100, 200).
        """
        for p in config.FIB_EMA_PERIODS + config.INST_EMA_PERIODS:
            Indicators.add_ema(df, p)
        return df

    # ------------------------------------------------------------------
    # ATR  (Average True Range)
    # ------------------------------------------------------------------

    @staticmethod
    def add_atr(
        df: pd.DataFrame,
        period: int = config.ATR_PERIOD,
        expansion_lookback: int = config.ATR_EXPANSION_LOOKBACK,
    ) -> pd.DataFrame:
        """
        Appends:
            ATR           - Wilder-smoothed Average True Range
            ATR_Expansion - Boolean: True when current ATR > SMA(ATR, expansion_lookback)
                            Signals expanding volatility (used as Godfather entry filter).

        Uses Wilder's smoothing (equivalent to EMA with alpha = 1/period).
        """
        high  = df["high"]
        low   = df["low"]
        close = df["close"]

        prev_close = close.shift(1)

        tr = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low  - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        # Wilder's smoothing = EMA with adjust=False, alpha = 1/period
        df["ATR"] = tr.ewm(alpha=1.0 / period, adjust=False).mean()

        # ATR Expansion flag
        atr_sma = df["ATR"].rolling(window=expansion_lookback).mean()
        df["ATR_Expansion"] = df["ATR"] > atr_sma

        return df

    # ------------------------------------------------------------------
    # RSI  (Relative Strength Index)
    # ------------------------------------------------------------------

    @staticmethod
    def add_rsi(
        df: pd.DataFrame,
        period: int = config.RSI_PERIOD,
        source_col: str = "close",
    ) -> pd.DataFrame:
        """
        Appends  RSI  column using Wilder's smoothing method.
        Values are in the 0-100 range.
        """
        delta = df[source_col].diff()

        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)

        avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        df["RSI"] = 100 - (100 / (1 + rs))
        df["RSI"] = df["RSI"].fillna(50)  # Neutral fallback on initial NaN

        return df

    # ------------------------------------------------------------------
    # MACD
    # ------------------------------------------------------------------

    @staticmethod
    def add_macd(
        df: pd.DataFrame,
        fast:   int = config.MACD_FAST,
        slow:   int = config.MACD_SLOW,
        signal: int = config.MACD_SIGNAL,
        source_col: str = "close",
    ) -> pd.DataFrame:
        """
        Appends:
            MACD_Line   - Fast EMA - Slow EMA
            MACD_Signal - EMA of MACD_Line
            MACD_Hist   - MACD_Line - MACD_Signal  (used as ML feature)
        """
        ema_fast   = df[source_col].ewm(span=fast,   adjust=False).mean()
        ema_slow   = df[source_col].ewm(span=slow,   adjust=False).mean()
        macd_line  = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()

        df["MACD_Line"]   = macd_line
        df["MACD_Signal"] = signal_line
        df["MACD_Hist"]   = macd_line - signal_line

        return df

    # ------------------------------------------------------------------
    # ADX  (Average Directional Index)
    # ------------------------------------------------------------------

    @staticmethod
    def add_adx(
        df: pd.DataFrame,
        period: int = config.ADX_PERIOD,
    ) -> pd.DataFrame:
        """
        Appends:
            ADX   - Trend strength (0-100, values > 20 indicate a trend)
            DI_Plus  - Positive directional indicator
            DI_Minus - Negative directional indicator
        """
        high  = df["high"]
        low   = df["low"]
        close = df["close"]

        prev_high  = high.shift(1)
        prev_low   = low.shift(1)
        prev_close = close.shift(1)

        # True Range
        tr = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low  - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        # Directional movements
        dm_plus  = (high - prev_high).clip(lower=0)
        dm_minus = (prev_low - low).clip(lower=0)

        # Where DM+ < DM- or both equal, DM+ = 0 (and vice-versa)
        dm_plus  = dm_plus.where(dm_plus > dm_minus, 0)
        dm_minus = dm_minus.where(dm_minus > dm_plus, 0)

        # Wilder smoothing
        alpha = 1.0 / period
        atr_w    = tr.ewm(alpha=alpha,    adjust=False).mean()
        di_plus  = (dm_plus.ewm(alpha=alpha,  adjust=False).mean() / atr_w) * 100
        di_minus = (dm_minus.ewm(alpha=alpha, adjust=False).mean() / atr_w) * 100

        dx = ((di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)) * 100
        adx = dx.ewm(alpha=alpha, adjust=False).mean()

        df["DI_Plus"]  = di_plus
        df["DI_Minus"] = di_minus
        df["ADX"]      = adx.fillna(0)

        return df

    # ------------------------------------------------------------------
    # VWAP  (Volume-Weighted Average Price)
    # ------------------------------------------------------------------

    @staticmethod
    def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
        """
        Appends  VWAP  using cumulative volume weighting from the
        first row in the DataFrame (treated as session start).

        Note: For intraday use, df should ideally cover a single session.
        The 300-candle M15 window (~3 days) provides an approximate VWAP
        that still serves as a reliable institutional reference level.
        """
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        cum_vol    = df["tick_volume"].cumsum()
        cum_tp_vol = (typical_price * df["tick_volume"]).cumsum()

        df["VWAP"] = cum_tp_vol / cum_vol.replace(0, np.nan)
        return df

    # ------------------------------------------------------------------
    # VOLUME SMA
    # ------------------------------------------------------------------

    @staticmethod
    def add_volume_sma(
        df: pd.DataFrame,
        period: int = config.VOLUME_SMA_PERIOD,
    ) -> pd.DataFrame:
        """
        Appends  Volume_SMA  — rolling mean of tick_volume.
        Used in Godfather and Institutional strategies as a volume filter.
        """
        df["Volume_SMA"] = df["tick_volume"].rolling(window=period).mean()
        return df

    # ------------------------------------------------------------------
    # FIBONACCI RETRACEMENT LEVELS
    # ------------------------------------------------------------------

    @staticmethod
    def add_fibonacci_levels(
        df: pd.DataFrame,
        lookback: int = config.FIB_LOOKBACK,
    ) -> pd.DataFrame:
        """
        Dynamically calculates Fibonacci retracement levels using a rolling
        `lookback`-candle window to identify the swing high and swing low.

        Appends:
            Fib_High  - Rolling lookback-period high
            Fib_Low   - Rolling lookback-period low
            Fib_0382  - 38.2% retracement level
            Fib_0500  - 50.0% retracement level
            Fib_0618  - 61.8% retracement level (Golden Ratio — used as ML feature)

        Levels are calculated as:
            Level = Fib_High - (Fib_High - Fib_Low) * ratio
        This gives downward retracement levels from a swing high.
        """
        fib_high = df["high"].rolling(window=lookback).max()
        fib_low  = df["low"].rolling(window=lookback).min()
        fib_range = fib_high - fib_low

        df["Fib_High"] = fib_high
        df["Fib_Low"]  = fib_low
        df["Fib_0382"] = fib_high - fib_range * 0.382
        df["Fib_0500"] = fib_high - fib_range * 0.500
        df["Fib_0618"] = fib_high - fib_range * 0.618

        return df

    # ------------------------------------------------------------------
    # ML FEATURE DERIVATIONS
    # ------------------------------------------------------------------

    @staticmethod
    def add_ml_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds derived columns required exclusively by ml_engine.py:

            Dist_EMA200  - (close - EMA_200) / ATR  → normalised distance
            Dist_Fib618  - (close - Fib_0618) / ATR → normalised distance

        Both are normalised by ATR to make them scale-invariant across
        different price regimes (important for XGBoost feature quality).

        Prerequisites: add_atr(), add_ema(200), add_fibonacci_levels()
        must have been called first.
        """
        atr = df["ATR"].replace(0, np.nan)

        if "EMA_200" in df.columns:
            df["Dist_EMA200"] = (df["close"] - df["EMA_200"]) / atr
        else:
            logger.warning("[Indicators] EMA_200 not found — Dist_EMA200 set to 0.")
            df["Dist_EMA200"] = 0.0

        if "Fib_0618" in df.columns:
            df["Dist_Fib618"] = (df["close"] - df["Fib_0618"]) / atr
        else:
            logger.warning("[Indicators] Fib_0618 not found — Dist_Fib618 set to 0.")
            df["Dist_Fib618"] = 0.0

        return df

    # ------------------------------------------------------------------
    # CONVENIENCE: BUILD FULL INDICATOR STACK
    # ------------------------------------------------------------------

    @staticmethod
    def build_full_stack(df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the complete indicator pipeline in the correct dependency order.
        Called by main.py on each loop iteration for Strategy 1.

        Returns the enriched DataFrame.
        """
        df = Indicators.add_all_emas(df)
        df = Indicators.add_atr(df)
        df = Indicators.add_rsi(df)
        df = Indicators.add_macd(df)
        df = Indicators.add_adx(df)
        df = Indicators.add_vwap(df)
        df = Indicators.add_volume_sma(df)
        df = Indicators.add_fibonacci_levels(df)
        df = Indicators.add_ml_features(df)   # Must come after EMA_200 + Fib_0618
        return df

    @staticmethod
    def build_amd_stack(df: pd.DataFrame) -> pd.DataFrame:
        """
        Minimal indicator stack required by amd_strategy.py.
        Avoids unnecessary computation on the AMD path.
        """
        df = Indicators.add_atr(df)
        df = Indicators.add_rsi(df, period=config.AMD_RSI_PERIOD)
        df = Indicators.add_volume_sma(df)
        return df
