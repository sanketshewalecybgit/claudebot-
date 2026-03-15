# =============================================================================
# data_handler.py — The Data Pipeline
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================

import logging
import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # Allow import on non-MT5 machines for unit testing

import config

logger = logging.getLogger(__name__)


class DataHandler:
    """
    Handles all direct MT5 API calls for market data retrieval.
    Returns clean, standardised Pandas DataFrames ready for indicators.py.
    """

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rates_to_df(rates) -> pd.DataFrame | None:
        """
        Converts a numpy recarray returned by mt5.copy_rates_from_pos()
        into a clean DataFrame with standardised column names.

        Columns returned:
            time        - UTC datetime (timezone-aware)
            open        - Open price
            high        - High price
            low         - Low price
            close       - Close price
            tick_volume - Tick volume (proxy for real volume on XAUUSD)
        """
        if rates is None or len(rates) == 0:
            return None

        df = pd.DataFrame(rates)

        # Rename tick_volume only; keep other MT5 names that already match
        rename_map = {}
        if "tick_volume" not in df.columns and "volume" in df.columns:
            rename_map["volume"] = "tick_volume"
        if rename_map:
            df.rename(columns=rename_map, inplace=True)

        # Convert MT5 epoch timestamps → UTC datetime
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)
        df.index.name = "time"

        # Keep only the columns the rest of the system uses
        keep = ["open", "high", "low", "close", "tick_volume"]
        df = df[[c for c in keep if c in df.columns]].copy()

        # Cast to float64 for downstream vectorised maths
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(np.float64)
        df["tick_volume"] = df["tick_volume"].astype(np.float64)

        return df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def get_m15_candles(n: int = config.M15_CANDLES) -> pd.DataFrame | None:
        """
        Fetches the most recent `n` M15 (15-minute) candles for XAUUSD.

        Args:
            n: Number of candles to fetch (default from config.M15_CANDLES = 300).

        Returns:
            DataFrame with standardised OHLCV columns, or None on failure.
        """
        if mt5 is None:
            logger.error("MetaTrader5 package not available.")
            return None

        rates = mt5.copy_rates_from_pos(
            config.SYMBOL,
            mt5.TIMEFRAME_M15,
            0,   # Start from the most recent closed candle
            n,
        )

        if rates is None:
            err = mt5.last_error()
            logger.error(f"[DataHandler] M15 fetch failed. MT5 error: {err}")
            return None

        df = DataHandler._rates_to_df(rates)
        if df is None or df.empty:
            logger.warning("[DataHandler] M15 DataFrame is empty after conversion.")
            return None

        logger.debug(f"[DataHandler] Fetched {len(df)} M15 candles.")
        return df

    @staticmethod
    def get_h1_candles(n: int = config.H1_CANDLES) -> pd.DataFrame | None:
        """
        Fetches the most recent `n` H1 (1-hour) candles for XAUUSD.
        Used as the macro trend filter in main.py.

        Args:
            n: Number of candles to fetch (default from config.H1_CANDLES = 100).

        Returns:
            DataFrame with standardised OHLCV columns, or None on failure.
        """
        if mt5 is None:
            logger.error("MetaTrader5 package not available.")
            return None

        rates = mt5.copy_rates_from_pos(
            config.SYMBOL,
            mt5.TIMEFRAME_H1,
            0,
            n,
        )

        if rates is None:
            err = mt5.last_error()
            logger.error(f"[DataHandler] H1 fetch failed. MT5 error: {err}")
            return None

        df = DataHandler._rates_to_df(rates)
        if df is None or df.empty:
            logger.warning("[DataHandler] H1 DataFrame is empty after conversion.")
            return None

        logger.debug(f"[DataHandler] Fetched {len(df)} H1 candles.")
        return df

    @staticmethod
    def get_training_candles(n: int = config.ML_TRAIN_BARS) -> pd.DataFrame | None:
        """
        Fetches a large historical M15 dataset used exclusively for the
        initial XGBoost model training in ml_engine.py.

        Args:
            n: Number of candles (default from config.ML_TRAIN_BARS = 8000).

        Returns:
            DataFrame with standardised OHLCV columns, or None on failure.
        """
        if mt5 is None:
            logger.error("MetaTrader5 package not available.")
            return None

        rates = mt5.copy_rates_from_pos(
            config.SYMBOL,
            mt5.TIMEFRAME_M15,
            0,
            n,
        )

        if rates is None:
            err = mt5.last_error()
            logger.error(f"[DataHandler] Training data fetch failed. MT5 error: {err}")
            return None

        df = DataHandler._rates_to_df(rates)
        if df is None or df.empty:
            logger.warning("[DataHandler] Training DataFrame is empty after conversion.")
            return None

        logger.info(f"[DataHandler] Fetched {len(df)} M15 bars for ML training.")
        return df

    @staticmethod
    def get_symbol_info() -> dict | None:
        """
        Returns key symbol properties needed by trade_manager.py:
            point  - minimum price movement (e.g. 0.01 for XAUUSD)
            digits - decimal places
            spread - current spread in points
            trade_contract_size - lot size in units
        """
        if mt5 is None:
            return None

        info = mt5.symbol_info(config.SYMBOL)
        if info is None:
            logger.error(f"[DataHandler] symbol_info() returned None for {config.SYMBOL}.")
            return None

        return {
            "point":               info.point,
            "digits":              info.digits,
            "spread":              info.spread,
            "trade_contract_size": info.trade_contract_size,
            "volume_min":          info.volume_min,
            "volume_max":          info.volume_max,
            "volume_step":         info.volume_step,
        }

    @staticmethod
    def get_account_info() -> dict | None:
        """
        Returns current account metrics needed by risk_manager.py:
            balance  - total account balance
            equity   - current equity
            margin   - used margin
            currency - account currency string
        """
        if mt5 is None:
            return None

        info = mt5.account_info()
        if info is None:
            logger.error("[DataHandler] account_info() returned None.")
            return None

        return {
            "balance":  info.balance,
            "equity":   info.equity,
            "margin":   info.margin,
            "currency": info.currency,
        }
