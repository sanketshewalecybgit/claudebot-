# 🏦 Institutional XAUUSD MT5 Scalper — Phase 30

A production-grade algorithmic trading bot for XAUUSD (Gold) using MetaTrader 5, Python, XGBoost, and NLP-driven fundamental analysis.

---

## Architecture: 12-File System

| File | Role |
|---|---|
| `config.py` | Global nervous system — all parameters in one place |
| `data_handler.py` | MT5 data pipeline — M15, H1, training candles |
| `indicators.py` | Vectorised math engine — EMA, ATR, RSI, MACD, ADX, VWAP, Fib |
| `risk_manager.py` | Daily loss circuit breaker (hard 3% limit) |
| `news_reader.py` | RSS sentiment + ForexFactory red folder blocker |
| `strategy.py` | Strategy 1: Godfather + Institutional + News Pullback |
| `amd_strategy.py` | Strategy 2: AMD Stop Hunt (Asian range liquidity sweep) |
| `ml_engine.py` | Continuous learning XGBoost classifier |
| `trade_manager.py` | Order execution + 5-step profit ladder + manual trade guardian |
| `notifier.py` | Telegram push notifications |
| `ui.py` | Rich TUI dashboard |
| `main.py` | Orchestrator — master 1-second execution loop |
| `backtest.py` | Offline backtesting harness (no MT5 required) |
| `test_suite.py` | Unit tests (fully mocked MT5) |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
python -m textblob.download_corpora   # Download TextBlob language data
```

### 2. Configure MT5 credentials

Edit `config.py`:

```python
MT5_LOGIN    = 123456789        # Your MT5 account number
MT5_PASSWORD = "your_password"
MT5_SERVER   = "ICMarkets-Live" # Your broker's server name
```

### 3. (Optional) Configure Telegram notifications

```python
TELEGRAM_BOT_TOKEN = "your_bot_token"
TELEGRAM_CHAT_ID   = "your_chat_id"
```

---

## Running the Bot

```bash
python main.py
```

At startup you will be prompted for:
- **Lot size** (default: 0.01)
- **Strategy** (1 = Institutional Scalper, 2 = AMD Stop Hunt)

---

## Backtesting

The backtester runs entirely offline — no MT5 connection needed.

### CSV format required

```
time,open,high,low,close,tick_volume
2024-01-01 00:00:00,2063.45,2064.12,2062.80,2063.90,1234
...
```

You can export M15 XAUUSD history from MT5:
> History Center → XAUUSD → M15 → Export as CSV

### Run a backtest

```bash
# Strategy 1 — full history in file
python backtest.py --strategy 1 --file xauusd_m15.csv

# Strategy 2 — specific date range, custom balance and lot
python backtest.py --strategy 2 --file xauusd_m15.csv \
    --start 2024-01-01 --end 2024-06-30 \
    --balance 10000 --lot 0.1
```

### Backtest outputs

| File | Contents |
|---|---|
| `backtest_trades.csv` | Full trade log with PnL, SL/TP, ladder step, reason |
| `backtest_equity.csv` | Bar-by-bar equity curve for charting |

### Backtest metrics reported

- Net PnL & Return %
- Win Rate, Profit Factor, Expectancy
- Max Drawdown, Sharpe Ratio
- Avg Win / Avg Loss / Best / Worst trade
- Breakdown by sub-strategy (Godfather / Institutional / NewsPullback / AMD)
- Profit Ladder exit distribution

---

## Running Tests

```bash
# Run all unit tests
python -m pytest test_suite.py -v

# Or directly
python test_suite.py
```

Tests cover:
- All 11 indicator calculations (EMA, ATR, RSI, MACD, ADX, VWAP, Fib, Volume SMA, ML features)
- Strategy 1 candidate generation and all 3 sub-strategies
- AMD state machine (Asian range, sweep detection, one-signal-per-session guard)
- Risk manager (loss limit enforcement)
- ML engine (training, prediction, continuous learning loop, CSV labelling)
- News reader (sentiment scoring, edge cases)
- Notifier (no-op when unconfigured, API call verification)

---

## Strategy 1: Institutional Scalper

Three sub-strategies fire simultaneously. Each candidate is scored by XGBoost — only signals with win probability ≥ 45% are executed. The highest-scoring candidate wins.

| Sub-Strategy | Trigger |
|---|---|
| **Godfather** | Fib EMA stack + price > VWAP + volume spike + ATR expansion |
| **Institutional** | Full EMA alignment (8/13/21 AND 50/100/200) + VWAP + ADX |
| **News Pullback** | news_score > +10 + price near 50 EMA + above 200 EMA |

**Dynamic Take Profit:**
- Moon Shot: 6× ATR (news_score > 10 AND RSI > 60)
- Standard: 4× ATR
- Scalp: 2× ATR

---

## Strategy 2: AMD Stop Hunt

Based on David Perk's Accumulation–Manipulation–Distribution model.

| Phase | Time (UTC) | Action |
|---|---|---|
| Accumulation | 00:00–07:00 | Build Asian session high/low/mid range |
| Manipulation | 08:00+ | Wait for liquidity sweep candle |
| Distribution | Entry | Counter-sweep entry; SL at wick extreme; TP at asian_mid |

**Filters:** Volume spike > 1.5× MA + RSI oversold/overbought confluence.

---

## Profit Ladder (5 Steps)

Applied to every open bot position and guardian-protected manual trades:

| Step | Trigger | SL Moves To |
|---|---|---|
| 0 Lightning | +0.3 ATR | Break-even + spread buffer |
| 1 Safety | +0.5 ATR | Exact entry |
| 2 Bank | +1.0 ATR | Entry + 0.5 ATR |
| 3 Harvest | +1.5 ATR | Entry + 1.0 ATR |
| 4 Trail | +2.0 ATR | Dynamic: 1.5 ATR behind price |

---

## Risk Management

- **Daily Loss Limit:** Hard-blocks all new trades if cumulative day PnL < −3% of session balance
- **Max Active Trades:** 2 concurrent positions
- **Red Folder Block:** All signals blocked from 15 min before to 5 min after high-impact USD events (ForexFactory)
- **Manual Trade Guardian:** Auto-attaches SL (1.5 ATR) and TP (3.0 ATR) to any unprotected manual trades, then applies the full Profit Ladder

---

## ML Engine

- **Model:** XGBoost binary classifier
- **Features:** RSI, MACD_Hist, Dist_EMA200, ATR, ADX, Dist_Fib618
- **Label:** 1 if price moved > 1.0 ATR favorably within 6 candles, else 0
- **Continuous Learning:** Every closed trade is labelled and immediately retrains the model
- **Threshold:** Signals with win probability < 45% are discarded

---

## File Locations

```
project/
├── main.py
├── config.py
├── data_handler.py
├── indicators.py
├── risk_manager.py
├── news_reader.py
├── strategy.py
├── amd_strategy.py
├── ml_engine.py
├── trade_manager.py
├── notifier.py
├── ui.py
├── backtest.py
├── test_suite.py
├── requirements.txt
├── scalper.log          ← created at runtime
├── trade_history.csv    ← created at runtime (ML continuous learning)
├── backtest_trades.csv  ← created after backtest run
└── backtest_equity.csv  ← created after backtest run
```
