# =============================================================================
# strategy.py — Strategy 1 Signal Generator
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Evaluates three sub-strategies simultaneously on the M15 timeframe.
# Returns a list of candidate signal dicts (may be empty).
# Each candidate is scored by ml_engine.py before execution.
#
# Signal dict schema:
#   {
#       "direction":   "BUY" | "SELL",
#       "strategy":    "Godfather" | "Institutional" | "NewsPullback",
#       "tp_atr_mult": float,    # Take-Profit distance in ATR multiples
#       "sl_atr_mult": float,    # Stop-Loss distance in ATR multiples (always 1.0)
#       "features":    dict,     # Snapshot of ML feature values at signal time
#       "reason":      str,      # Human-readable rationale for the log
#   }
# =============================================================================

import logging
import pandas as pd

import config

logger = logging.getLogger(__name__)


class Strategy:

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    @staticmethod
    def get_candidates(
        df_m15: pd.DataFrame,
        df_h1:  pd.DataFrame,
        news_score: float,
    ) -> list[dict]:
        """
        Evaluates all three sub-strategies and collects valid candidates.

        Args:
            df_m15:     Indicator-enriched M15 DataFrame (300 candles).
            df_h1:      Indicator-enriched H1 DataFrame (100 candles) for macro filter.
            news_score: Current composite sentiment score from news_reader.py.

        Returns:
            List of candidate dicts (0 to 3 items).
        """
        if df_m15 is None or len(df_m15) < 2:
            return []

        candidates: list[dict] = []

        # Pull the most recent completed candle (index -2 avoids the live forming candle)
        last  = df_m15.iloc[-2]
        macro = Strategy._get_macro_trend(df_h1)

        # Run all three sub-strategies
        godfather   = Strategy._godfather(df_m15, last, macro)
        institutional = Strategy._institutional(df_m15, last, macro)
        news_pullback = Strategy._news_pullback(df_m15, last, news_score)

        for candidate in [godfather, institutional, news_pullback]:
            if candidate is not None:
                # Attach ML feature snapshot to every candidate
                candidate["features"] = Strategy._extract_features(last)
                candidates.append(candidate)

        if candidates:
            logger.info(
                f"[Strategy1] {len(candidates)} candidate(s): "
                + ", ".join(f"{c['strategy']}({c['direction']})" for c in candidates)
            )

        return candidates

    # ------------------------------------------------------------------
    # Macro trend filter (H1 baseline)
    # ------------------------------------------------------------------

    @staticmethod
    def _get_macro_trend(df_h1: pd.DataFrame) -> str:
        """
        Returns "BULL", "BEAR", or "NEUTRAL" based on H1 EMA_200 slope
        and price relationship.
        """
        if df_h1 is None or "EMA_200" not in df_h1.columns or len(df_h1) < 2:
            return "NEUTRAL"

        last_h1 = df_h1.iloc[-1]
        prev_h1 = df_h1.iloc[-2]

        price_above_ema200 = last_h1["close"] > last_h1["EMA_200"]
        ema200_rising      = last_h1["EMA_200"] > prev_h1["EMA_200"]

        if price_above_ema200 and ema200_rising:
            return "BULL"
        if not price_above_ema200 and not ema200_rising:
            return "BEAR"
        return "NEUTRAL"

    # ------------------------------------------------------------------
    # SUB-STRATEGY 1: The Godfather
    # ------------------------------------------------------------------

    @staticmethod
    def _godfather(
        df: pd.DataFrame,
        last: pd.Series,
        macro: str,
    ) -> dict | None:
        """
        Identifies momentum breakouts using Fibonacci EMA stacking.

        LONG rules:
          ✓ Fib EMAs perfectly stacked bullish: EMA_8 > EMA_13 > EMA_21
          ✓ Price > VWAP
          ✓ tick_volume > Volume_SMA (volume confirmation)
          ✓ RSI_LOWER_LIMIT < RSI < RSI_UPPER_LIMIT  (35 < RSI < 90)
          ✓ ATR_Expansion == True  (volatility expanding)
          ✓ Macro trend is BULL or NEUTRAL  (don't fight H1 bear)

        SHORT rules (mirror):
          ✓ EMA_8 < EMA_13 < EMA_21
          ✓ Price < VWAP
          ✓ volume > Volume_SMA
          ✓ RSI between 10 and 65  (inverted band)
          ✓ ATR_Expansion == True
          ✓ Macro trend is BEAR or NEUTRAL
        """
        try:
            ema8  = last.get("EMA_8",  None)
            ema13 = last.get("EMA_13", None)
            ema21 = last.get("EMA_21", None)
            vwap  = last.get("VWAP",   None)
            rsi   = last.get("RSI",    50)
            atr_exp = last.get("ATR_Expansion", False)
            vol   = last.get("tick_volume", 0)
            vol_sma = last.get("Volume_SMA", 0)
            close = last["close"]

            if any(v is None for v in [ema8, ema13, ema21, vwap, vol_sma]):
                return None

            vol_ok = vol > vol_sma

            # --- LONG ---
            if (
                ema8 > ema13 > ema21
                and close > vwap
                and vol_ok
                and config.RSI_LOWER_LIMIT < rsi < config.RSI_UPPER_LIMIT
                and atr_exp
                and macro in ("BULL", "NEUTRAL")
            ):
                return {
                    "direction":   "BUY",
                    "strategy":    "Godfather",
                    "tp_atr_mult": config.TP_STANDARD,
                    "sl_atr_mult": config.SL_ATR_MULTIPLIER,
                    "reason":      (
                        f"Godfather LONG | EMA:{ema8:.2f}>{ema13:.2f}>{ema21:.2f} | "
                        f"Price>{vwap:.2f}(VWAP) | RSI:{rsi:.1f} | ATR_Exp:True | Macro:{macro}"
                    ),
                }

            # --- SHORT ---
            if (
                ema8 < ema13 < ema21
                and close < vwap
                and vol_ok
                and config.RSI_OVERSOLD < rsi < 65
                and atr_exp
                and macro in ("BEAR", "NEUTRAL")
            ):
                return {
                    "direction":   "SELL",
                    "strategy":    "Godfather",
                    "tp_atr_mult": config.TP_STANDARD,
                    "sl_atr_mult": config.SL_ATR_MULTIPLIER,
                    "reason":      (
                        f"Godfather SHORT | EMA:{ema8:.2f}<{ema13:.2f}<{ema21:.2f} | "
                        f"Price<{vwap:.2f}(VWAP) | RSI:{rsi:.1f} | ATR_Exp:True | Macro:{macro}"
                    ),
                }

        except Exception as exc:
            logger.error(f"[Strategy1/Godfather] Error: {exc}", exc_info=True)

        return None

    # ------------------------------------------------------------------
    # SUB-STRATEGY 2: The Institutional
    # ------------------------------------------------------------------

    @staticmethod
    def _institutional(
        df: pd.DataFrame,
        last: pd.Series,
        macro: str,
    ) -> dict | None:
        """
        Identifies macro-aligned momentum using full EMA stack alignment.

        LONG rules:
          ✓ Institutional EMAs stacked bullish: EMA_50 > EMA_100 > EMA_200
          ✓ Fib EMAs also stacked bullish:      EMA_8 > EMA_13 > EMA_21
          ✓ Price > VWAP
          ✓ tick_volume > Volume_SMA
          ✓ ADX > ADX_MIN_STRENGTH (trend has conviction)

        SHORT rules (mirror):
          ✓ EMA_50 < EMA_100 < EMA_200
          ✓ EMA_8  < EMA_13  < EMA_21
          ✓ Price < VWAP
          ✓ volume > Volume_SMA
          ✓ ADX > ADX_MIN_STRENGTH
        """
        try:
            ema8   = last.get("EMA_8",   None)
            ema13  = last.get("EMA_13",  None)
            ema21  = last.get("EMA_21",  None)
            ema50  = last.get("EMA_50",  None)
            ema100 = last.get("EMA_100", None)
            ema200 = last.get("EMA_200", None)
            vwap   = last.get("VWAP",    None)
            adx    = last.get("ADX",     0)
            vol    = last.get("tick_volume", 0)
            vol_sma = last.get("Volume_SMA", 0)
            close  = last["close"]

            if any(v is None for v in [ema8, ema13, ema21, ema50, ema100, ema200, vwap, vol_sma]):
                return None

            vol_ok = vol > vol_sma
            adx_ok = adx > config.ADX_MIN_STRENGTH

            # --- LONG ---
            if (
                ema50 > ema100 > ema200
                and ema8 > ema13 > ema21
                and close > vwap
                and vol_ok
                and adx_ok
            ):
                return {
                    "direction":   "BUY",
                    "strategy":    "Institutional",
                    "tp_atr_mult": config.TP_STANDARD,
                    "sl_atr_mult": config.SL_ATR_MULTIPLIER,
                    "reason":      (
                        f"Institutional LONG | InstEMA stacked↑ | FibEMA stacked↑ | "
                        f"ADX:{adx:.1f} | Price>{vwap:.2f}(VWAP)"
                    ),
                }

            # --- SHORT ---
            if (
                ema50 < ema100 < ema200
                and ema8 < ema13 < ema21
                and close < vwap
                and vol_ok
                and adx_ok
            ):
                return {
                    "direction":   "SELL",
                    "strategy":    "Institutional",
                    "tp_atr_mult": config.TP_STANDARD,
                    "sl_atr_mult": config.SL_ATR_MULTIPLIER,
                    "reason":      (
                        f"Institutional SHORT | InstEMA stacked↓ | FibEMA stacked↓ | "
                        f"ADX:{adx:.1f} | Price<{vwap:.2f}(VWAP)"
                    ),
                }

        except Exception as exc:
            logger.error(f"[Strategy1/Institutional] Error: {exc}", exc_info=True)

        return None

    # ------------------------------------------------------------------
    # SUB-STRATEGY 3: News Pullback
    # ------------------------------------------------------------------

    @staticmethod
    def _news_pullback(
        df: pd.DataFrame,
        last: pd.Series,
        news_score: float,
    ) -> dict | None:
        """
        Aggressive contrarian entries on heavy fundamental news days.
        Buys dips in a strong bull news environment.

        LONG rules:
          ✓ news_score > NEWS_PULLBACK_BULL_THRESHOLD (+10.0)
          ✓ Price is within 1.0 ATR of the 50 EMA (pullback proximity)
          ✓ Price > EMA_200  (macro filter — do not catch falling knives)

        SELL side intentionally omitted: The bearish equivalent
        (news_score < -NEWS_PULLBACK_BULL_THRESHOLD) is a future extension.
        Currently only bullish pullbacks are triggered.

        Dynamic TP:
          Depends on combined news_score + RSI momentum:
            Moon Shot (6× ATR) : news_score > 10 AND RSI > 60
            Standard  (4× ATR) : news_score > 10 AND RSI 40-60
            Scalp     (2× ATR) : fallback
        """
        try:
            ema50  = last.get("EMA_50",  None)
            ema200 = last.get("EMA_200", None)
            atr    = last.get("ATR",     None)
            rsi    = last.get("RSI",     50)
            close  = last["close"]

            if any(v is None for v in [ema50, ema200, atr]) or atr == 0:
                return None

            # Gate: strong bullish news required
            if news_score <= config.NEWS_PULLBACK_BULL_THRESHOLD:
                return None

            # Gate: price must be near the 50 EMA (pullback zone)
            proximity = abs(close - ema50)
            if proximity > config.NEWS_PULLBACK_ATR_PROXIMITY * atr:
                return None

            # Gate: macro filter — price must be above 200 EMA
            if close < ema200:
                logger.debug(
                    f"[Strategy1/NewsPullback] BLOCKED — Price {close:.2f} < EMA_200 {ema200:.2f}."
                )
                return None

            # Dynamic TP selection
            if news_score > config.NEWS_SCORE_MOON and rsi > 60:
                tp_mult = config.TP_MOON_SHOT
                tp_label = "MoonShot"
            elif rsi >= 40:
                tp_mult = config.TP_STANDARD
                tp_label = "Standard"
            else:
                tp_mult = config.TP_SCALP
                tp_label = "Scalp"

            return {
                "direction":   "BUY",
                "strategy":    "NewsPullback",
                "tp_atr_mult": tp_mult,
                "sl_atr_mult": config.SL_ATR_MULTIPLIER,
                "reason":      (
                    f"NewsPullback LONG | news_score={news_score:+.2f} | "
                    f"Price≈EMA50({ema50:.2f}) | Prox={proximity:.2f} | "
                    f"RSI={rsi:.1f} | TP={tp_label}({tp_mult}×ATR)"
                ),
            }

        except Exception as exc:
            logger.error(f"[Strategy1/NewsPullback] Error: {exc}", exc_info=True)

        return None

    # ------------------------------------------------------------------
    # ML Feature Extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_features(last: pd.Series) -> dict:
        """
        Extracts the 6 ML features from the signal candle.
        These are passed to ml_engine.py for win-probability scoring
        and logged to trade_history.csv for continuous learning.

        Features:
            RSI         - Momentum oscillator
            MACD_Hist   - MACD histogram (trend conviction)
            Dist_EMA200 - Normalised distance from 200 EMA
            ATR         - Current volatility level
            ADX         - Trend strength
            Dist_Fib618 - Normalised distance from 61.8% Fib level
        """
        return {col: float(last.get(col, 0.0)) for col in config.ML_FEATURE_COLS}
