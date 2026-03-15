# =============================================================================
# main.py — The Orchestrator
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Execution flow (every 1 second):
#   1. Fetch M15 + H1 candles
#   2. Check news permission (BLOCK | ALL)
#   3. Check risk (daily loss limit)
#   4. Check open position count
#   5. Generate signal (Strategy 1 via ML scoring, or Strategy 2 AMD)
#   6. Execute via trade_manager
#   7. Manage existing positions (Profit Ladder + Guardian)
#   8. Detect closed trades → label ML → notify
#   9. Refresh TUI dashboard
# =============================================================================

import logging
import sys
import time
from datetime import datetime, timezone

import config

# ── Logging setup (must happen before any module imports that use logging) ──
from ui import RichLogHandler

rich_handler = RichLogHandler(max_records=200)
rich_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
)

file_handler = logging.FileHandler(config.LOG_FILE)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s")
)

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    handlers=[rich_handler, file_handler],
)
logger = logging.getLogger(__name__)

# ── Imports ──────────────────────────────────────────────────────────────────
try:
    import MetaTrader5 as mt5
except ImportError:
    logger.critical("MetaTrader5 package not installed. Run: pip install MetaTrader5")
    sys.exit(1)

from data_handler  import DataHandler
from indicators    import Indicators
from risk_manager  import RiskManager
from news_reader   import fetch_news, start_background_fetcher
from strategy      import Strategy
from amd_strategy  import AMDStrategy
from ml_engine     import MLEngine
from trade_manager import TradeManager
from notifier      import Notifier
from ui            import Dashboard


# =============================================================================
# STARTUP: User prompts & MT5 init
# =============================================================================

def startup_prompts() -> tuple[float, int]:
    """Prompts the user for Lot Size and Strategy selection. Returns (lot_size, mode)."""
    print("\n" + "="*60)
    print("  🏦  XAUUSD Institutional Scalper — Phase 30")
    print("="*60)

    # Lot size
    while True:
        try:
            lot = float(input("\n  Enter Lot Size (default 0.01): ").strip() or "0.01")
            info = mt5.symbol_info(config.SYMBOL)
            if info and (lot < info.volume_min or lot > info.volume_max):
                print(f"  ⚠️  Lot must be between {info.volume_min} and {info.volume_max}.")
                continue
            config.LOT_SIZE = lot
            break
        except ValueError:
            print("  ⚠️  Please enter a valid number.")

    # Strategy selection
    while True:
        print("\n  Select Trading Strategy:")
        print("    [1] Institutional Scalper  (Godfather + ML scoring)")
        print("    [2] AMD Stop Hunt          (Asian Range Liquidity Sweep)")
        choice = input("\n  Enter 1 or 2: ").strip()
        if choice in ("1", "2"):
            mode = int(choice)
            config.STRATEGY_MODE = mode
            break
        print("  ⚠️  Please enter 1 or 2.")

    mode_name = "Institutional Scalper" if mode == 1 else "AMD Stop Hunt"
    print(f"\n  ✅ Config: Lot={lot} | Strategy={mode_name}\n")
    return lot, mode


def connect_mt5() -> bool:
    """Initialises the MT5 connection. Returns True on success."""
    if not mt5.initialize():
        logger.critical(f"MT5 initialize() failed: {mt5.last_error()}")
        return False

    if config.MT5_LOGIN and config.MT5_PASSWORD and config.MT5_SERVER:
        authorised = mt5.login(
            login    = config.MT5_LOGIN,
            password = config.MT5_PASSWORD,
            server   = config.MT5_SERVER,
        )
        if not authorised:
            logger.critical(f"MT5 login failed: {mt5.last_error()}")
            mt5.shutdown()
            return False

    acc = mt5.account_info()
    if acc is None:
        logger.critical("Could not retrieve account info after MT5 init.")
        mt5.shutdown()
        return False

    logger.info(
        f"MT5 Connected — Account: {acc.login} | "
        f"Balance: {acc.balance:.2f} {acc.currency} | "
        f"Server: {acc.server}"
    )
    return True


# =============================================================================
# STATE: Closed trade tracking (for ML labelling and UI)
# =============================================================================

class SessionState:
    """Holds mutable session-level state shared across the main loop."""

    def __init__(self):
        # Dict of open bot tickets: ticket → strategy name string
        self.open_tickets:   dict[int, str] = {}

        # List of closed trade dicts for UI (capped at UI_CLOSED_TRADES_DISPLAY)
        self.closed_trades:  list[dict] = []

        # Risk block state (avoid repeated Telegram spam)
        self.risk_blocked_notified: bool = False


def _get_open_position_dicts(ladder_steps: dict[int, int]) -> list[dict]:
    """Builds the open positions list consumed by ui.py."""
    positions = mt5.positions_get(symbol=config.SYMBOL)
    if not positions:
        return []
    result = []
    for p in positions:
        if p.magic != config.MAGIC_NUMBER:
            continue
        result.append({
            "ticket":    p.ticket,
            "direction": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
            "strategy":  "BOT",
            "entry":     p.price_open,
            "sl":        p.sl,
            "tp":        p.tp,
            "pnl":       p.profit,
            "ladder_step": ladder_steps.get(p.ticket, -1),
        })
    return result


def _record_closed_trade(
    state: SessionState,
    ticket: int,
    strategy: str,
) -> float | None:
    """
    Looks up the closed PnL for a ticket and records it in closed_trades.
    Returns the PnL or None.
    """
    pnl = TradeManager.get_closed_pnl(ticket)
    if pnl is None:
        return None

    deals = mt5.history_deals_get(position=ticket)
    close_time = ""
    entry_price = 0.0
    exit_price  = 0.0
    direction   = "BUY"

    if deals:
        entry_deals = [d for d in deals if d.entry == mt5.DEAL_ENTRY_IN]
        exit_deals  = [d for d in deals if d.entry == mt5.DEAL_ENTRY_OUT]
        if entry_deals:
            ed = entry_deals[0]
            entry_price = ed.price
            direction   = "BUY" if ed.type == mt5.DEAL_TYPE_BUY else "SELL"
        if exit_deals:
            xd = exit_deals[0]
            exit_price  = xd.price
            close_time  = datetime.fromtimestamp(xd.time, tz=timezone.utc).strftime("%m-%d %H:%M")

    state.closed_trades.append({
        "ticket":     ticket,
        "direction":  direction,
        "strategy":   strategy,
        "entry":      entry_price,
        "exit":       exit_price,
        "pnl":        pnl,
        "close_time": close_time,
    })

    # Keep list bounded
    if len(state.closed_trades) > config.UI_CLOSED_TRADES_DISPLAY * 2:
        state.closed_trades = state.closed_trades[-config.UI_CLOSED_TRADES_DISPLAY:]

    return pnl


# =============================================================================
# MAIN LOOP
# =============================================================================

def main() -> None:

    # ── Startup ──────────────────────────────────────────────────────────────
    if not connect_mt5():
        sys.exit(1)

    lot_size, strategy_mode = startup_prompts()

    # Instantiate all components
    data_handler  = DataHandler()
    risk_manager  = RiskManager()
    ml_engine     = MLEngine()
    amd_strategy  = AMDStrategy()
    trade_manager = TradeManager(notifier=Notifier())
    notifier      = trade_manager._notifier
    dashboard     = Dashboard(log_handler=rich_handler)
    state         = SessionState()

    # Start background news fetcher
    start_background_fetcher()
    logger.info("News fetcher thread launched.")

    # ML initial training (Strategy 1 only)
    if strategy_mode == 1:
        logger.info("Fetching training data for ML initial training…")
        df_train = data_handler.get_training_candles()
        if df_train is not None:
            ml_engine.train_initial_model(df_train)
        else:
            logger.warning("Training data fetch failed — ML will use neutral probabilities.")

    # Send startup Telegram notification
    notifier.send_startup(strategy_mode, lot_size)

    # Start TUI
    dashboard.start()
    logger.info(f"Scalper running. Strategy={strategy_mode} | Lot={lot_size}")

    # ── Main Loop ─────────────────────────────────────────────────────────────
    try:
        while True:
            loop_start = time.monotonic()

            # ── 1. Fetch market data ─────────────────────────────────────────
            df_m15 = data_handler.get_m15_candles()
            df_h1  = data_handler.get_h1_candles()

            if df_m15 is None or len(df_m15) < 50:
                logger.warning("M15 data unavailable — skipping tick.")
                time.sleep(1)
                continue

            # ── 2. Build indicator stack ─────────────────────────────────────
            if strategy_mode == 1:
                df_m15 = Indicators.build_full_stack(df_m15)
                if df_h1 is not None:
                    df_h1 = Indicators.build_full_stack(df_h1)
            else:
                df_m15 = Indicators.build_amd_stack(df_m15)

            last       = df_m15.iloc[-1]
            current_atr = float(last.get("ATR", 0))
            current_rsi = float(last.get("RSI", 50))
            current_adx = float(last.get("ADX", 0))
            symbol_info = mt5.symbol_info_tick(config.SYMBOL)
            ask = symbol_info.ask if symbol_info else 0.0
            bid = symbol_info.bid if symbol_info else 0.0

            # Macro trend (H1)
            macro_trend = "NEUTRAL"
            if df_h1 is not None and "EMA_200" in df_h1.columns and len(df_h1) > 1:
                lh = df_h1.iloc[-1]
                ph = df_h1.iloc[-2]
                if lh["close"] > lh["EMA_200"] and lh["EMA_200"] > ph["EMA_200"]:
                    macro_trend = "BULL"
                elif lh["close"] < lh["EMA_200"] and lh["EMA_200"] < ph["EMA_200"]:
                    macro_trend = "BEAR"

            # ── 3. News check ────────────────────────────────────────────────
            permission, news_score, headlines = fetch_news()

            # ── 4. Manage existing positions (Ladder + Guardian) ─────────────
            closed_tickets = trade_manager.manage_open_positions(current_atr)
            trade_manager.run_guardian(current_atr)

            # Handle closed positions
            for ticket in closed_tickets:
                strategy_name = state.open_tickets.pop(ticket, "Unknown")
                pnl = _record_closed_trade(state, ticket, strategy_name)

                if pnl is not None:
                    logger.info(
                        f"Trade closed | ticket={ticket} | strategy={strategy_name} | "
                        f"PnL={pnl:+.2f}"
                    )
                    ml_engine.log_trade_close(ticket, pnl)
                    notifier.send_trade_close(ticket, strategy_name, pnl)

            # ── 5. Risk check ────────────────────────────────────────────────
            risk_stats     = risk_manager.get_daily_stats()
            trading_allowed = risk_manager.is_trading_allowed()

            if not trading_allowed:
                if not state.risk_blocked_notified:
                    notifier.send_risk_block(
                        risk_stats["daily_pnl"],
                        risk_stats["max_loss"],
                    )
                    state.risk_blocked_notified = True

            # ── 6. Signal generation & execution ────────────────────────────
            if (
                trading_allowed
                and permission != "BLOCK"
                and TradeManager.count_open_positions() < config.MAX_ACTIVE_TRADES
                and current_atr > 0
            ):
                signal = None

                if strategy_mode == 1:
                    candidates = Strategy.get_candidates(df_m15, df_h1, news_score)

                    # Score each candidate and pick the highest probability one
                    best_prob   = config.ML_MIN_PROBABILITY
                    best_signal = None

                    for candidate in candidates:
                        prob = ml_engine.get_win_probability(candidate["features"])
                        candidate["ml_prob"] = prob
                        logger.info(
                            f"Candidate {candidate['strategy']} | "
                            f"prob={prob:.3f} | dir={candidate['direction']}"
                        )
                        if prob > best_prob:
                            best_prob   = prob
                            best_signal = candidate

                    signal = best_signal

                elif strategy_mode == 2:
                    signal = amd_strategy.get_signal(df_m15)

                # ── Execute ──────────────────────────────────────────────────
                if signal is not None:
                    ticket = trade_manager.execute_signal(
                        signal   = signal,
                        lot_size = lot_size,
                        atr      = current_atr,
                        ask      = ask,
                        bid      = bid,
                    )
                    if ticket:
                        state.open_tickets[ticket] = signal.get("strategy", "Unknown")
                        if strategy_mode == 1:
                            ml_engine.log_trade_open(ticket, signal.get("features", {}))

            # ── 7. Refresh TUI ───────────────────────────────────────────────
            open_pos_dicts = _get_open_position_dicts(trade_manager._ladder_step)
            ml_status      = ml_engine.get_status()
            amd_range      = amd_strategy.get_asian_range() if strategy_mode == 2 else {}

            dashboard.update({
                "price":           ask,
                "trend":           macro_trend,
                "adx":             current_adx,
                "rsi":             current_rsi,
                "atr":             current_atr,
                "news_score":      news_score,
                "permission":      permission,
                "daily_pnl":       risk_stats["daily_pnl"],
                "daily_blocked":   risk_stats["blocked"],
                "ml_trained":      ml_status["trained"],
                "ml_history_rows": ml_status["history_rows"],
                "open_positions":  open_pos_dicts,
                "closed_trades":   state.closed_trades,
                "headlines":       headlines,
                "strategy_mode":   strategy_mode,
                "asian_range":     amd_range,
            })

            # ── 8. Pace the loop ─────────────────────────────────────────────
            elapsed = time.monotonic() - loop_start
            sleep_for = max(0.0, 1.0 - elapsed)
            time.sleep(sleep_for)

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received — shutting down cleanly.")
        notifier.send_shutdown("Manual KeyboardInterrupt")

    except Exception as exc:
        logger.critical(f"Unhandled exception in main loop: {exc}", exc_info=True)
        notifier.send_shutdown(f"CRASH: {exc}")

    finally:
        dashboard.stop()
        mt5.shutdown()
        logger.info("MT5 disconnected. Bye.")


# =============================================================================
if __name__ == "__main__":
    main()
