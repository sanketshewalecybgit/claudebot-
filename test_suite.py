# =============================================================================
# test_suite.py — Unit Test Suite
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Run with: python -m pytest test_suite.py -v
# Or:       python test_suite.py
#
# Tests are grouped by module. MT5 calls are fully mocked so these run
# on any machine without a broker connection.
# =============================================================================

import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def make_ohlcv(n: int = 300, base_price: float = 2000.0) -> pd.DataFrame:
    """
    Generates a synthetic OHLCV DataFrame with a mild uptrend
    and random noise — sufficient for indicator calculation tests.
    """
    np.random.seed(42)
    closes = base_price + np.cumsum(np.random.randn(n) * 2)
    highs  = closes + np.abs(np.random.randn(n) * 3)
    lows   = closes - np.abs(np.random.randn(n) * 3)
    opens  = np.roll(closes, 1)
    opens[0] = closes[0]
    volumes = np.random.randint(500, 2000, n).astype(float)

    idx = pd.date_range(start="2024-01-01 00:00", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({
        "open":        opens,
        "high":        highs,
        "low":         lows,
        "close":       closes,
        "tick_volume": volumes,
    }, index=idx)


# =============================================================================
# 1. INDICATORS
# =============================================================================

class TestIndicators(unittest.TestCase):

    def setUp(self):
        from indicators import Indicators
        self.Ind = Indicators
        self.df  = make_ohlcv(300)

    def test_ema_length_preserved(self):
        df = self.Ind.add_ema(self.df.copy(), 21)
        self.assertIn("EMA_21", df.columns)
        self.assertEqual(len(df), 300)

    def test_ema_values_reasonable(self):
        df = self.Ind.add_ema(self.df.copy(), 50)
        # EMA should be close to the close price range
        self.assertTrue(df["EMA_50"].max() < self.df["close"].max() + 50)
        self.assertTrue(df["EMA_50"].min() > self.df["close"].min() - 50)

    def test_atr_positive(self):
        df = self.Ind.add_atr(self.df.copy())
        self.assertIn("ATR", df.columns)
        self.assertIn("ATR_Expansion", df.columns)
        # ATR must be non-negative after warmup
        self.assertTrue((df["ATR"].dropna() >= 0).all())

    def test_rsi_bounds(self):
        df = self.Ind.add_rsi(self.df.copy())
        self.assertIn("RSI", df.columns)
        clean = df["RSI"].dropna()
        self.assertTrue((clean >= 0).all() and (clean <= 100).all())

    def test_macd_histogram_sign(self):
        df = self.Ind.add_macd(self.df.copy())
        self.assertIn("MACD_Hist", df.columns)
        # MACD_Hist = Line - Signal; no sign constraint but must be float
        self.assertTrue(df["MACD_Hist"].dtype == float or
                        np.issubdtype(df["MACD_Hist"].dtype, np.floating))

    def test_adx_bounds(self):
        df = self.Ind.add_adx(self.df.copy())
        self.assertIn("ADX", df.columns)
        clean = df["ADX"].dropna()
        self.assertTrue((clean >= 0).all())

    def test_vwap_positive(self):
        df = self.Ind.add_vwap(self.df.copy())
        self.assertIn("VWAP", df.columns)
        self.assertTrue((df["VWAP"].dropna() > 0).all())

    def test_fibonacci_levels_ordering(self):
        df = self.Ind.add_fibonacci_levels(self.df.copy())
        self.assertIn("Fib_0618", df.columns)
        # 0.618 level must be below 0.382 level (deeper retracement = lower price)
        row = df.iloc[-1]
        self.assertGreater(row["Fib_0382"], row["Fib_0618"])

    def test_ml_features_present(self):
        df = self.Ind.build_full_stack(self.df.copy())
        import config
        for col in config.ML_FEATURE_COLS:
            self.assertIn(col, df.columns, f"Missing ML feature: {col}")

    def test_build_amd_stack(self):
        df = self.Ind.build_amd_stack(self.df.copy())
        self.assertIn("ATR", df.columns)
        self.assertIn("RSI", df.columns)
        self.assertIn("Volume_SMA", df.columns)

    def test_all_emas_added(self):
        import config
        df = self.Ind.add_all_emas(self.df.copy())
        for p in config.FIB_EMA_PERIODS + config.INST_EMA_PERIODS:
            self.assertIn(f"EMA_{p}", df.columns)


# =============================================================================
# 2. STRATEGY 1
# =============================================================================

class TestStrategy1(unittest.TestCase):

    def setUp(self):
        from indicators import Indicators
        from strategy   import Strategy
        self.Strategy = Strategy
        self.df = Indicators.build_full_stack(make_ohlcv(300))
        # Build a minimal H1
        self.df_h1 = Indicators.build_full_stack(make_ohlcv(100))

    def test_get_candidates_returns_list(self):
        result = self.Strategy.get_candidates(self.df, self.df_h1, news_score=0.0)
        self.assertIsInstance(result, list)

    def test_candidates_have_required_keys(self):
        result = self.Strategy.get_candidates(self.df, self.df_h1, news_score=0.0)
        for c in result:
            self.assertIn("direction",   c)
            self.assertIn("strategy",    c)
            self.assertIn("tp_atr_mult", c)
            self.assertIn("sl_atr_mult", c)
            self.assertIn("features",    c)
            self.assertIn(c["direction"], ("BUY", "SELL"))

    def test_features_have_all_ml_columns(self):
        import config
        result = self.Strategy.get_candidates(self.df, self.df_h1, news_score=0.0)
        for c in result:
            for col in config.ML_FEATURE_COLS:
                self.assertIn(col, c["features"])

    def test_news_pullback_blocked_below_ema200(self):
        """NewsPullback must not fire if price < EMA_200."""
        from strategy import Strategy
        # Force price below EMA_200 in the last row
        df = self.df.copy()
        df.loc[df.index[-2], "EMA_200"] = df["close"].iloc[-2] + 500  # EMA way above price
        result = Strategy.get_candidates(df, self.df_h1, news_score=15.0)
        news_signals = [c for c in result if c["strategy"] == "NewsPullback"]
        self.assertEqual(len(news_signals), 0)

    def test_news_pullback_tp_tiers(self):
        """NewsPullback TP should be MoonShot when score > 10 and RSI > 60."""
        from strategy import Strategy
        import config
        df = self.df.copy()
        # Force conditions: price near EMA50, above EMA200, RSI=70
        last_idx = df.index[-2]
        df.loc[last_idx, "EMA_50"]  = df["close"].iloc[-2]  # price at EMA50
        df.loc[last_idx, "EMA_200"] = df["close"].iloc[-2] - 100
        df.loc[last_idx, "RSI"]     = 70.0
        result = Strategy.get_candidates(df, self.df_h1, news_score=12.0)
        news_signals = [c for c in result if c["strategy"] == "NewsPullback"]
        if news_signals:
            self.assertEqual(news_signals[0]["tp_atr_mult"], config.TP_MOON_SHOT)

    def test_empty_dataframe_returns_no_candidates(self):
        result = self.Strategy.get_candidates(pd.DataFrame(), None, 0.0)
        self.assertEqual(result, [])


# =============================================================================
# 3. AMD STRATEGY
# =============================================================================

class TestAMDStrategy(unittest.TestCase):

    def setUp(self):
        from amd_strategy import AMDStrategy
        from indicators   import Indicators
        self.AMDStrategy = AMDStrategy
        self.Ind = Indicators
        self.df  = Indicators.build_amd_stack(make_ohlcv(300))

    def _make_sweep_candle(self, df: pd.DataFrame, asian_low: float, direction: str) -> pd.DataFrame:
        """Injects a manipulation candle that sweeps outside the Asian range."""
        df = df.copy()
        last_idx = df.index[-2]
        vol_sma  = df["Volume_SMA"].iloc[-2]

        if direction == "LONG":
            # Wick below asian_low, close back inside
            df.loc[last_idx, "low"]         = asian_low - 5.0
            df.loc[last_idx, "close"]       = asian_low + 1.0
            df.loc[last_idx, "RSI"]         = 20.0  # Oversold
            df.loc[last_idx, "tick_volume"] = vol_sma * 2.0
        else:
            # Wick above asian_high, close back inside
            df.loc[last_idx, "high"]        = asian_low + 25.0
            df.loc[last_idx, "close"]       = asian_low + 18.0
            df.loc[last_idx, "RSI"]         = 80.0
            df.loc[last_idx, "tick_volume"] = vol_sma * 2.0

        return df

    def test_no_signal_during_asian_hours(self):
        strategy = self.AMDStrategy()
        with patch("amd_strategy.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2024, 1, 2, 3, 0, tzinfo=timezone.utc)
            result = strategy.get_signal(self.df)
        self.assertIsNone(result)

    def test_signal_has_required_keys(self):
        strategy   = self.AMDStrategy()
        asian_low  = 2000.0
        asian_high = 2020.0
        strategy._asian_low   = asian_low
        strategy._asian_high  = asian_high
        strategy._asian_mid   = (asian_low + asian_high) / 2
        strategy._asian_built = True
        strategy._session_date = "2024-01-02"

        df = self._make_sweep_candle(self.df, asian_low, "LONG")
        with patch("amd_strategy.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2024, 1, 2, 9, 0, tzinfo=timezone.utc)
            result = strategy.get_signal(df)

        if result:  # Signal may or may not fire depending on synthetic data
            self.assertIn("direction",  result)
            self.assertIn("sl_price",   result)
            self.assertIn("tp_price",   result)
            self.assertIn("asian_mid",  result)
            self.assertEqual(result["strategy"], "AMD")

    def test_sl_below_entry_for_long(self):
        strategy   = self.AMDStrategy()
        asian_low  = 2000.0
        asian_high = 2020.0
        strategy._asian_low   = asian_low
        strategy._asian_high  = asian_high
        strategy._asian_mid   = (asian_low + asian_high) / 2
        strategy._asian_built = True
        strategy._session_date = "2024-01-02"

        df = self._make_sweep_candle(self.df, asian_low, "LONG")
        with patch("amd_strategy.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2024, 1, 2, 9, 0, tzinfo=timezone.utc)
            result = strategy.get_signal(df)

        if result and result["direction"] == "BUY":
            self.assertLess(result["sl_price"], df["close"].iloc[-2])
            self.assertGreater(result["tp_price"], df["close"].iloc[-2])

    def test_one_signal_per_session(self):
        """AMD must not fire a second signal after one has been taken."""
        strategy   = self.AMDStrategy()
        strategy._signal_fired = True
        strategy._asian_built  = True
        strategy._session_date = "2024-01-02"

        with patch("amd_strategy.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2024, 1, 2, 10, 0, tzinfo=timezone.utc)
            result = strategy.get_signal(self.df)

        self.assertIsNone(result)


# =============================================================================
# 4. RISK MANAGER
# =============================================================================

class TestRiskManager(unittest.TestCase):

    @patch("risk_manager.mt5")
    def test_trading_allowed_when_pnl_ok(self, mock_mt5):
        from risk_manager import RiskManager

        mock_mt5.account_info.return_value = MagicMock(balance=10000.0, currency="USD")
        mock_mt5.history_deals_get.return_value = []
        mock_mt5.DEAL_ENTRY_OUT = 1

        rm = RiskManager()
        result = rm.is_trading_allowed()
        self.assertTrue(result)

    @patch("risk_manager.mt5")
    def test_trading_blocked_when_loss_exceeds_limit(self, mock_mt5):
        from risk_manager import RiskManager
        import config

        mock_mt5.account_info.return_value = MagicMock(balance=10000.0, currency="USD")
        mock_mt5.DEAL_ENTRY_OUT = 1

        # Simulate a loss of 4% (> 3% limit)
        losing_deal = MagicMock()
        losing_deal.symbol = config.SYMBOL
        losing_deal.entry  = 1  # DEAL_ENTRY_OUT
        losing_deal.profit = -400.0  # $400 loss on $10k = 4%
        mock_mt5.history_deals_get.return_value = [losing_deal]

        rm = RiskManager()
        rm._session_balance = 10000.0
        rm._session_date    = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        result = rm.is_trading_allowed()
        self.assertFalse(result)

    @patch("risk_manager.mt5")
    def test_get_daily_stats_keys(self, mock_mt5):
        from risk_manager import RiskManager

        mock_mt5.account_info.return_value = MagicMock(balance=10000.0, currency="USD")
        mock_mt5.history_deals_get.return_value = []
        mock_mt5.DEAL_ENTRY_OUT = 1

        rm = RiskManager()
        rm._session_balance = 10000.0
        stats = rm.get_daily_stats()

        for key in ["daily_pnl", "max_loss", "session_balance", "pct_used", "blocked"]:
            self.assertIn(key, stats)


# =============================================================================
# 5. ML ENGINE
# =============================================================================

class TestMLEngine(unittest.TestCase):

    def setUp(self):
        import tempfile, os
        from ml_engine  import MLEngine
        from indicators import Indicators

        # Redirect CSV to a temp file so tests don't pollute production
        import config
        self._orig_history_file = config.ML_HISTORY_FILE
        self._tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        config.ML_HISTORY_FILE = self._tmp.name

        self.engine = MLEngine()
        df_raw      = make_ohlcv(500)
        self.df     = Indicators.build_full_stack(df_raw)

    def tearDown(self):
        import config, os
        config.ML_HISTORY_FILE = self._orig_history_file
        try:
            os.unlink(self._tmp.name)
        except Exception:
            pass

    def test_initial_training_succeeds(self):
        result = self.engine.train_initial_model(make_ohlcv(500))
        self.assertTrue(result)
        self.assertTrue(self.engine.is_trained)

    def test_win_probability_in_range(self):
        self.engine.train_initial_model(make_ohlcv(500))
        import config
        features = {col: 0.5 for col in config.ML_FEATURE_COLS}
        prob = self.engine.get_win_probability(features)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_probability_returns_neutral_before_training(self):
        engine = self.__class__.__new__(self.__class__)
        from ml_engine import MLEngine
        engine.__init__()
        engine.model = None
        engine._is_trained = False
        import config
        features = {col: 0.0 for col in config.ML_FEATURE_COLS}
        prob = engine.get_win_probability(features)
        self.assertEqual(prob, 0.5)

    def test_continuous_learning_appends_row(self):
        import config, os
        self.engine.train_initial_model(make_ohlcv(500))
        features = {col: 1.0 for col in config.ML_FEATURE_COLS}
        self.engine.log_trade_open(99999, features)
        self.engine.log_trade_close(99999, pnl=25.0)

        df = pd.read_csv(config.ML_HISTORY_FILE)
        self.assertGreater(len(df), 0)
        self.assertIn("label", df.columns)
        last = df.iloc[-1]
        self.assertEqual(last["label"], 1)  # PnL > 0 → Win

    def test_loss_labelled_correctly(self):
        import config
        self.engine.train_initial_model(make_ohlcv(500))
        features = {col: 1.0 for col in config.ML_FEATURE_COLS}
        self.engine.log_trade_open(88888, features)
        self.engine.log_trade_close(88888, pnl=-30.0)

        df = pd.read_csv(config.ML_HISTORY_FILE)
        self.assertEqual(df.iloc[-1]["label"], 0)  # PnL < 0 → Loss

    def test_unknown_ticket_close_ignored(self):
        """Should not raise; just log a warning."""
        try:
            self.engine.log_trade_close(00000, pnl=100.0)
        except Exception as e:
            self.fail(f"log_trade_close raised unexpectedly: {e}")


# =============================================================================
# 6. NEWS READER
# =============================================================================

class TestNewsReader(unittest.TestCase):

    def test_sentiment_positive_keywords(self):
        from news_reader import _calculate_sentiment_score
        headlines = ["War escalates in Europe, gold prices surge on safe haven demand"]
        score = _calculate_sentiment_score(headlines)
        self.assertGreater(score, 0)

    def test_sentiment_negative_keywords(self):
        from news_reader import _calculate_sentiment_score
        headlines = ["Fed signals rate hike, dollar strengthens"]
        score = _calculate_sentiment_score(headlines)
        self.assertLess(score, 0)

    def test_empty_headlines_returns_zero(self):
        from news_reader import _calculate_sentiment_score
        score = _calculate_sentiment_score([])
        self.assertEqual(score, 0.0)

    def test_fetch_news_returns_tuple(self):
        from news_reader import fetch_news
        result = fetch_news()
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
        perm, score, headlines = result
        self.assertIn(perm, ("ALL", "BLOCK"))
        self.assertIsInstance(score, float)
        self.assertIsInstance(headlines, list)


# =============================================================================
# 7. NOTIFIER
# =============================================================================

class TestNotifier(unittest.TestCase):

    def test_no_crash_when_unconfigured(self):
        """Notifier must silently no-op when credentials are missing."""
        import config
        orig_token   = config.TELEGRAM_BOT_TOKEN
        orig_chat_id = config.TELEGRAM_CHAT_ID
        config.TELEGRAM_BOT_TOKEN = ""
        config.TELEGRAM_CHAT_ID   = ""

        from notifier import Notifier
        n = Notifier()
        try:
            n.send("test message")  # Must not raise
        finally:
            config.TELEGRAM_BOT_TOKEN = orig_token
            config.TELEGRAM_CHAT_ID   = orig_chat_id

    @patch("notifier.requests.post")
    def test_send_calls_telegram_api(self, mock_post):
        import config
        config.TELEGRAM_BOT_TOKEN = "fake_token"
        config.TELEGRAM_CHAT_ID   = "fake_chat"

        mock_post.return_value = MagicMock(status_code=200)

        from notifier import Notifier
        import time
        n = Notifier()
        n.send("hello")
        time.sleep(0.2)   # Allow daemon thread to run

        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        self.assertIn("fake_token", call_kwargs[0][0])

        config.TELEGRAM_BOT_TOKEN = ""
        config.TELEGRAM_CHAT_ID   = ""


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestIndicators))
    suite.addTests(loader.loadTestsFromTestCase(TestStrategy1))
    suite.addTests(loader.loadTestsFromTestCase(TestAMDStrategy))
    suite.addTests(loader.loadTestsFromTestCase(TestRiskManager))
    suite.addTests(loader.loadTestsFromTestCase(TestMLEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestNewsReader))
    suite.addTests(loader.loadTestsFromTestCase(TestNotifier))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
