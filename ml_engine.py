# =============================================================================
# ml_engine.py — Continuous Learning XGBoost Engine
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Responsibilities:
#   1. Initial training on 8000 M15 historical bars
#   2. Win-probability scoring of Strategy 1 candidates
#   3. Continuous learning: log signal features at trade open,
#      label Win/Loss at trade close, retrain immediately.
#
# Feature set (6 columns):
#   RSI | MACD_Hist | Dist_EMA200 | ATR | ADX | Dist_Fib618
#
# Label:
#   1 = Price moved > 1.0 ATR favorably within 6 candles (Win)
#   0 = It didn't (Loss)
# =============================================================================

import logging
import os

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import config
from indicators import Indicators

logger = logging.getLogger(__name__)


class MLEngine:

    def __init__(self):
        self.model: XGBClassifier | None = None
        self._is_trained: bool = False

        # In-memory log of live trades pending outcome labelling
        # Key: ticket (int), Value: feature dict
        self._pending_trades: dict[int, dict] = {}

        # Ensure the CSV history file exists with correct headers
        self._init_history_file()

    # ------------------------------------------------------------------
    # 1. INITIAL TRAINING
    # ------------------------------------------------------------------

    def train_initial_model(self, df: pd.DataFrame) -> bool:
        """
        Trains the XGBoost model from scratch on historical M15 data.
        Called once at startup from main.py after fetching 8000 bars.

        Args:
            df: Raw OHLCV DataFrame (indicators will be built internally).

        Returns:
            True if training succeeded, False otherwise.
        """
        logger.info(f"[MLEngine] Starting initial training on {len(df)} bars...")

        try:
            # Build full indicator stack on the training dataset
            df = Indicators.build_full_stack(df.copy())
            df.dropna(inplace=True)

            if len(df) < 100:
                logger.error("[MLEngine] Insufficient data after indicator calculation.")
                return False

            X, y = self._build_dataset(df)

            if len(X) < 50:
                logger.error("[MLEngine] Not enough labelled samples to train.")
                return False

            self.model = self._create_model()
            self.model.fit(X, y, verbose=False)
            self._is_trained = True

            # Evaluate on a held-out split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, shuffle=False
            )
            self.model.fit(X_train, y_train, verbose=False)
            y_pred = self.model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            # Retrain on full dataset after evaluation
            self.model.fit(X, y, verbose=False)

            logger.info(
                f"[MLEngine] Initial training complete. "
                f"Samples={len(X)} | Accuracy={acc:.2%}"
            )
            return True

        except Exception as exc:
            logger.error(f"[MLEngine] Training failed: {exc}", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # 2. WIN-PROBABILITY SCORING
    # ------------------------------------------------------------------

    def get_win_probability(self, features: dict) -> float:
        """
        Returns the estimated probability (0.0–1.0) that a signal is a Win.
        Called by main.py on each Strategy 1 candidate.

        Args:
            features: Dict with exactly the keys in config.ML_FEATURE_COLS.

        Returns:
            Float in [0.0, 1.0]. Returns 0.5 (neutral) if model not ready.
        """
        if not self._is_trained or self.model is None:
            logger.warning("[MLEngine] Model not trained — returning neutral probability 0.5.")
            return 0.5

        try:
            feature_row = pd.DataFrame([{col: features.get(col, 0.0) for col in config.ML_FEATURE_COLS}])
            prob = float(self.model.predict_proba(feature_row)[0][1])
            logger.debug(f"[MLEngine] Win probability: {prob:.3f} | Features: {features}")
            return prob

        except Exception as exc:
            logger.error(f"[MLEngine] Prediction failed: {exc}", exc_info=True)
            return 0.5

    # ------------------------------------------------------------------
    # 3. CONTINUOUS LEARNING
    # ------------------------------------------------------------------

    def log_trade_open(self, ticket: int, features: dict) -> None:
        """
        Called by main.py immediately after a trade is opened.
        Stores the feature snapshot keyed by ticket number.

        Args:
            ticket:   MT5 position ticket (unique identifier).
            features: Feature dict from strategy._extract_features().
        """
        self._pending_trades[ticket] = features
        logger.debug(f"[MLEngine] Logged open trade ticket={ticket} | features={features}")

    def log_trade_close(self, ticket: int, pnl: float) -> None:
        """
        Called by main.py when a trade closes.
        Labels the trade, appends to CSV, and immediately retrains.

        Args:
            ticket: MT5 position ticket.
            pnl:    Final realised profit/loss of the trade.
        """
        if ticket not in self._pending_trades:
            logger.warning(f"[MLEngine] Close received for unknown ticket={ticket} — skipping.")
            return

        features = self._pending_trades.pop(ticket)
        label    = 1 if pnl > 0 else 0

        row = {col: features.get(col, 0.0) for col in config.ML_FEATURE_COLS}
        row["label"] = label
        row["pnl"]   = pnl

        self._append_to_csv(row)
        logger.info(
            f"[MLEngine] Trade closed ticket={ticket} | PnL={pnl:+.2f} | "
            f"Label={label} ({'Win' if label else 'Loss'})"
        )

        # Immediately retrain on the updated dataset
        self._retrain_from_csv()

    # ------------------------------------------------------------------
    # Private: Dataset construction
    # ------------------------------------------------------------------

    def _build_dataset(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """
        Converts OHLCV+indicators DataFrame into supervised learning pairs.

        Label definition:
            y[i] = 1  if  max(close[i+1 : i+ML_LABEL_BARS+1]) >= close[i] + ATR[i] * ML_LABEL_ATR_MOVE
            y[i] = 0  otherwise

        This captures whether price moved at least 1.0 ATR favourably
        within the next 6 candles — a realistic scalp outcome window.
        """
        atr_move_threshold = config.ML_LABEL_ATR_MOVE
        label_bars         = config.ML_LABEL_BARS

        # Forward-looking maximum close over the next N candles
        future_max_close = pd.Series(
            [df["close"].iloc[i + 1: i + 1 + label_bars].max()
             if i + 1 + label_bars <= len(df) else np.nan
             for i in range(len(df))],
            index=df.index,
        )

        # Label: 1 if future price exceeded current close + 1 ATR
        target_price = df["close"] + df["ATR"] * atr_move_threshold
        labels = (future_max_close >= target_price).astype(int)

        # Combine features + labels, drop NaN rows
        feature_df = df[config.ML_FEATURE_COLS].copy()
        feature_df["label"] = labels
        feature_df.dropna(inplace=True)

        X = feature_df[config.ML_FEATURE_COLS]
        y = feature_df["label"]

        return X, y

    def _create_model(self) -> XGBClassifier:
        """Instantiates a fresh XGBClassifier with config hyperparameters."""
        return XGBClassifier(
            n_estimators      = config.XGB_N_ESTIMATORS,
            max_depth         = config.XGB_MAX_DEPTH,
            learning_rate     = config.XGB_LEARNING_RATE,
            subsample         = config.XGB_SUBSAMPLE,
            use_label_encoder = config.XGB_USE_LABEL_ENCODER,
            eval_metric       = config.XGB_EVAL_METRIC,
            random_state      = 42,
            n_jobs            = -1,
        )

    # ------------------------------------------------------------------
    # Private: CSV persistence
    # ------------------------------------------------------------------

    def _init_history_file(self) -> None:
        """Creates trade_history.csv with headers if it doesn't exist."""
        if not os.path.exists(config.ML_HISTORY_FILE):
            columns = config.ML_FEATURE_COLS + ["label", "pnl"]
            pd.DataFrame(columns=columns).to_csv(config.ML_HISTORY_FILE, index=False)
            logger.info(f"[MLEngine] Created {config.ML_HISTORY_FILE}")

    def _append_to_csv(self, row: dict) -> None:
        """Appends a single labelled row to trade_history.csv."""
        try:
            row_df = pd.DataFrame([row])
            row_df.to_csv(config.ML_HISTORY_FILE, mode="a", header=False, index=False)
        except Exception as exc:
            logger.error(f"[MLEngine] Failed to write to CSV: {exc}")

    def _retrain_from_csv(self) -> None:
        """
        Loads the full trade_history.csv and retrains the XGBoost model.
        Called immediately after every new trade closes.

        A minimum of 20 rows is required before retraining to avoid
        overfitting on tiny datasets.
        """
        try:
            df = pd.read_csv(config.ML_HISTORY_FILE)
            df.dropna(inplace=True)

            if len(df) < 20:
                logger.info(
                    f"[MLEngine] Only {len(df)} rows in history — "
                    "skipping retrain (need ≥20)."
                )
                return

            X = df[config.ML_FEATURE_COLS]
            y = df["label"]

            self.model = self._create_model()
            self.model.fit(X, y, verbose=False)
            self._is_trained = True

            # Class balance report
            n_wins   = int(y.sum())
            n_losses = len(y) - n_wins
            logger.info(
                f"[MLEngine] ♻️  Retrained on {len(df)} live trades | "
                f"Wins={n_wins} | Losses={n_losses}"
            )

        except Exception as exc:
            logger.error(f"[MLEngine] Retrain from CSV failed: {exc}", exc_info=True)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    def get_status(self) -> dict:
        """Returns a summary dict for ui.py display."""
        csv_rows = 0
        try:
            df = pd.read_csv(config.ML_HISTORY_FILE)
            csv_rows = len(df)
        except Exception:
            pass

        return {
            "trained":          self._is_trained,
            "pending_trades":   len(self._pending_trades),
            "history_rows":     csv_rows,
        }
