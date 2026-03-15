# =============================================================================
# config.py — The Global Nervous System
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================

# -----------------------------------------------------------------------------
# MT5 CONNECTION
# -----------------------------------------------------------------------------
MT5_LOGIN    = 0           # Replace with your MT5 account number
MT5_PASSWORD = ""          # Replace with your MT5 password
MT5_SERVER   = ""          # Replace with your broker's server name (e.g. "ICMarkets-Live")

# -----------------------------------------------------------------------------
# ASSET & EXECUTION
# -----------------------------------------------------------------------------
SYMBOL          = "XAUUSD"
TIMEFRAME_M15   = None     # Populated at runtime via mt5.TIMEFRAME_M15
TIMEFRAME_H1    = None     # Populated at runtime via mt5.TIMEFRAME_H1
MAGIC_NUMBER    = 123456
DEVIATION       = 20       # Max price deviation in points for order_send

# Candle history lengths
M15_CANDLES     = 300
H1_CANDLES      = 100
ML_TRAIN_BARS   = 8000     # Historical M15 bars used for initial XGBoost training

# -----------------------------------------------------------------------------
# RISK MANAGEMENT
# -----------------------------------------------------------------------------
LOT_SIZE            = 0.01   # Default; overridden by user input at startup
MAX_DAILY_LOSS_PCT  = 3.0    # Hard circuit-breaker: % of balance
MAX_ACTIVE_TRADES   = 2      # Maximum concurrent open positions

# -----------------------------------------------------------------------------
# STRATEGY MODE  (set at runtime; 1 = Institutional Scalper, 2 = AMD Stop Hunt)
# -----------------------------------------------------------------------------
STRATEGY_MODE = 1

# -----------------------------------------------------------------------------
# INDICATOR SETTINGS — STRATEGY 1 (Institutional Scalper)
# -----------------------------------------------------------------------------
# Fibonacci EMAs (fast ribbon)
FIB_EMA_PERIODS     = [8, 13, 21]

# Institutional EMAs (macro trend)
INST_EMA_PERIODS    = [50, 100, 200]

# Baseline for directional filter
EMA_BASELINE        = 200

# RSI
RSI_PERIOD          = 9
RSI_OVERBOUGHT      = 90
RSI_OVERSOLD        = 10
RSI_UPPER_LIMIT     = 90   # Used in Godfather: RSI must be < this
RSI_LOWER_LIMIT     = 35   # Used in Godfather: RSI must be > this

# ADX
ADX_PERIOD          = 10
ADX_MIN_STRENGTH    = 20   # Minimum ADX value to consider trend valid

# MACD
MACD_FAST           = 12
MACD_SLOW           = 26
MACD_SIGNAL         = 9

# VWAP
ENABLE_VWAP_FILTER  = True

# ATR
ATR_PERIOD          = 14
ATR_EXPANSION_LOOKBACK = 10   # Periods for ATR SMA used in ATR_Expansion flag

# Volume SMA
VOLUME_SMA_PERIOD   = 20      # Used in Godfather & Institutional for volume filter

# Fibonacci retracement rolling window
FIB_LOOKBACK        = 60      # Candles used to find swing high/low for Fib levels

# -----------------------------------------------------------------------------
# INDICATOR SETTINGS — STRATEGY 2 (AMD Stop Hunt)
# -----------------------------------------------------------------------------
ASIAN_SESSION_START = 0        # UTC hour — accumulation range begins
ASIAN_SESSION_END   = 7        # UTC hour — accumulation range ends
LONDON_OPEN_HOUR    = 8        # UTC hour — manipulation / entry window starts

AMD_ATR_BUFFER      = 1.5      # ATR multiplier for SL placement beyond wick low
AMD_VOL_SPIKE       = 1.5      # Manipulation candle volume must exceed MA * this
AMD_RSI_PERIOD      = 14       # RSI period for AMD oversold/overbought confluence
AMD_RSI_OVERSOLD    = 30       # RSI must be below this for long AMD entry
AMD_RSI_OVERBOUGHT  = 70       # RSI must be above this for short AMD entry

# -----------------------------------------------------------------------------
# TRADE EXECUTION — SL / TP MULTIPLIERS
# -----------------------------------------------------------------------------
SL_ATR_MULTIPLIER   = 1.0     # Stop Loss = entry +/- (ATR * this)

# Dynamic TP tiers (Strategy 1 — based on news_score + RSI)
TP_MOON_SHOT        = 6.0     # Strong news + trending RSI
TP_STANDARD         = 4.0     # Normal conditions
TP_SCALP            = 2.0     # Weak signal or choppy conditions

# News score thresholds that trigger TP tier changes
NEWS_SCORE_MOON     = 10.0    # news_score > this → Moon Shot TP
NEWS_SCORE_SCALP    = -5.0    # news_score < this → Scalp TP (counter-trend caution)

# Strategy 2 — TP is dynamic: distance from entry to asian_mid
# (no fixed ATR multiplier; calculated per-trade in amd_strategy.py)

# -----------------------------------------------------------------------------
# PROFIT LADDER — STEPPED TRAILING STOP (trade_manager.py)
# -----------------------------------------------------------------------------
# Each step is defined as (trigger_ATR_gain, lock_SL_at_ATR_gain)
# Step 0: Lightning
LADDER_STEP0_TRIGGER = 0.3    # Profit of +0.3 ATR → move SL to break-even + spread
# Step 1: Safety
LADDER_STEP1_TRIGGER = 0.5    # Profit of +0.5 ATR → move SL to exact entry
LADDER_STEP1_LOCK    = 0.0
# Step 2: Bank
LADDER_STEP2_TRIGGER = 1.0    # Profit of +1.0 ATR → lock SL at +0.5 ATR
LADDER_STEP2_LOCK    = 0.5
# Step 3: Harvest
LADDER_STEP3_TRIGGER = 1.5    # Profit of +1.5 ATR → lock SL at +1.0 ATR
LADDER_STEP3_LOCK    = 1.0
# Step 4: Trail
LADDER_STEP4_TRIGGER = 2.0    # Profit of +2.0 ATR → engage dynamic trail
LADDER_TRAIL_DIST    = 1.5    # Dynamic trail maintains 1.5 ATR behind price

# Manual Trade Guardian (Magic Number = 0 trades)
GUARDIAN_SL_ATR     = 1.5    # Auto-attach SL at 1.5 ATR for unprotected manual trades
GUARDIAN_TP_ATR     = 3.0    # Auto-attach TP at 3.0 ATR for unprotected manual trades

# -----------------------------------------------------------------------------
# ML ENGINE (ml_engine.py)
# -----------------------------------------------------------------------------
ML_LABEL_ATR_MOVE   = 1.0    # Win label: price moved > 1.0 ATR favorably within N bars
ML_LABEL_BARS       = 6      # Number of forward candles to evaluate the label
ML_MIN_PROBABILITY  = 0.45   # Discard signals with win_prob < this (Strategy 1 only)
ML_HISTORY_FILE     = "trade_history.csv"

# XGBoost hyperparameters
XGB_N_ESTIMATORS    = 200
XGB_MAX_DEPTH       = 4
XGB_LEARNING_RATE   = 0.05
XGB_SUBSAMPLE       = 0.8
XGB_USE_LABEL_ENCODER = False
XGB_EVAL_METRIC     = "logloss"

# Feature columns fed to XGBoost
ML_FEATURE_COLS     = [
    "RSI",
    "MACD_Hist",
    "Dist_EMA200",
    "ATR",
    "ADX",
    "Dist_Fib618",
]

# -----------------------------------------------------------------------------
# NEWS ENGINE (news_reader.py)
# -----------------------------------------------------------------------------
NEWS_FETCH_INTERVAL     = 300          # Seconds between RSS re-fetches (5 min)
NEWS_BLOCK_BEFORE_MIN   = 15           # Minutes before high-impact event → BLOCK
NEWS_BLOCK_AFTER_MIN    = 5            # Minutes after high-impact event → BLOCK

RSS_FEEDS = [
    "https://www.fxstreet.com/rss/news",
    "https://www.cnbc.com/id/10000664/device/rss/rss.html",
]

FOREXFACTORY_XML = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"

# Weighted sentiment dictionary (positive = bullish gold, negative = bearish gold)
SENTIMENT_WEIGHTS = {
    "war":           3.0,
    "conflict":      2.5,
    "geopolitical":  2.0,
    "inflation":     1.5,
    "rate hike":    -2.0,
    "rate cut":      2.0,
    "recession":     1.5,
    "fed":          -0.5,
    "dollar":       -1.0,
    "risk-off":      2.0,
    "risk-on":      -1.5,
    "safe haven":    2.5,
    "sell-off":      1.0,
}

# News Pullback Strategy trigger threshold
NEWS_PULLBACK_BULL_THRESHOLD = 10.0   # news_score must exceed this for bullish pullback entry
NEWS_PULLBACK_ATR_PROXIMITY  = 1.0    # Price must be within 1.0 ATR of 50 EMA

# -----------------------------------------------------------------------------
# TELEGRAM NOTIFIER (notifier.py)
# -----------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN  = ""   # Replace with your BotFather token
TELEGRAM_CHAT_ID    = ""   # Replace with your chat/group ID

# -----------------------------------------------------------------------------
# UI (ui.py)
# -----------------------------------------------------------------------------
UI_CLOSED_TRADES_DISPLAY = 15   # Number of recent closed trades shown in TUI
UI_NEWS_DISPLAY          = 10   # Number of news headlines shown in TUI
UI_REFRESH_RATE          = 1.0  # Seconds between UI redraws

# -----------------------------------------------------------------------------
# LOGGING
# -----------------------------------------------------------------------------
LOG_FILE    = "scalper.log"
LOG_LEVEL   = "INFO"        # DEBUG | INFO | WARNING | ERROR
