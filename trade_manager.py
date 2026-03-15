# =============================================================================
# trade_manager.py — The Executioner & Guardian
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Responsibilities:
#   1. Execute new BUY/SELL orders via mt5.order_send (IOC filling)
#   2. Manage the 5-step Profit Ladder trailing stop on open positions
#   3. Manual Trade Guardian — auto-protect user's manual trades (magic=0)
# =============================================================================

import logging
import time

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

import config

logger = logging.getLogger(__name__)


class TradeManager:

    def __init__(self, notifier=None):
        """
        Args:
            notifier: Optional Notifier instance for Telegram push alerts.
        """
        self._notifier = notifier

        # Track which ladder step each ticket has reached
        # Key: ticket (int), Value: step (int 0-4)
        self._ladder_step: dict[int, int] = {}

        # Track tickets we have already applied the Guardian to
        self._guardian_protected: set[int] = set()

    # ------------------------------------------------------------------
    # 1. ORDER EXECUTION
    # ------------------------------------------------------------------

    def execute_signal(
        self,
        signal:   dict,
        lot_size: float,
        atr:      float,
        ask:      float,
        bid:      float,
    ) -> int | None:
        """
        Sends a market order to MT5.

        For Strategy 1 signals (Godfather / Institutional / NewsPullback):
            SL = entry ± (ATR * signal['sl_atr_mult'])
            TP = entry ± (ATR * signal['tp_atr_mult'])

        For Strategy 2 signals (AMD):
            SL = signal['sl_price']  (pre-calculated exact price)
            TP = signal['tp_price']  (asian_mid)

        Args:
            signal:   Signal dict from strategy.py or amd_strategy.py.
            lot_size: Validated lot size from user input.
            atr:      Current ATR value from the indicator stack.
            ask:      Current ask price.
            bid:      Current bid price.

        Returns:
            MT5 ticket number on success, None on failure.
        """
        if mt5 is None:
            logger.error("[TradeManager] MT5 not available.")
            return None

        direction = signal["direction"]
        strategy  = signal["strategy"]

        # ── Price levels ────────────────────────────────────────────────
        if strategy == "AMD":
            # AMD uses pre-calculated exact SL/TP prices
            sl_price = signal["sl_price"]
            tp_price = signal["tp_price"]
            entry    = ask if direction == "BUY" else bid
        else:
            # Strategy 1: ATR-based SL/TP from entry price
            sl_mult = signal.get("sl_atr_mult", config.SL_ATR_MULTIPLIER)
            tp_mult = signal.get("tp_atr_mult", config.TP_STANDARD)
            if direction == "BUY":
                entry    = ask
                sl_price = round(entry - atr * sl_mult, 2)
                tp_price = round(entry + atr * tp_mult, 2)
            else:
                entry    = bid
                sl_price = round(entry + atr * sl_mult, 2)
                tp_price = round(entry - atr * tp_mult, 2)

        order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL

        request = {
            "action":     mt5.TRADE_ACTION_DEAL,
            "symbol":     config.SYMBOL,
            "volume":     lot_size,
            "type":       order_type,
            "price":      entry,
            "sl":         sl_price,
            "tp":         tp_price,
            "deviation":  config.DEVIATION,
            "magic":      config.MAGIC_NUMBER,
            "comment":    f"XAUS_{strategy[:4]}",
            "type_time":  mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            err = mt5.last_error() if mt5 else "N/A"
            retcode = result.retcode if result else "None"
            logger.error(
                f"[TradeManager] Order FAILED | retcode={retcode} | MT5 err={err} | "
                f"Request={request}"
            )
            return None

        ticket = result.order
        logger.info(
            f"[TradeManager] ✅ Order placed | ticket={ticket} | {direction} | "
            f"strategy={strategy} | entry={entry:.2f} | SL={sl_price:.2f} | TP={tp_price:.2f} | "
            f"lot={lot_size}"
        )

        # Initialise ladder tracking for this ticket
        self._ladder_step[ticket] = -1   # -1 = no step reached yet

        if self._notifier:
            self._notifier.send(
                f"🟢 TRADE OPEN\n"
                f"{direction} {config.SYMBOL} | {strategy}\n"
                f"Entry: {entry:.2f} | SL: {sl_price:.2f} | TP: {tp_price:.2f}\n"
                f"Lot: {lot_size} | Ticket: {ticket}"
            )

        return ticket

    # ------------------------------------------------------------------
    # 2. PROFIT LADDER — STEPPED TRAILING STOP
    # ------------------------------------------------------------------

    def manage_open_positions(self, atr: float) -> list[int]:
        """
        Runs the Profit Ladder on every bot-owned open position.
        Should be called every tick (main loop iteration).

        Args:
            atr: Current ATR value from the latest indicator stack.

        Returns:
            List of tickets that were closed since last check
            (detected by them disappearing from positions).
        """
        if mt5 is None:
            return []

        current_tickets = set()

        positions = mt5.positions_get(symbol=config.SYMBOL)
        if positions is None:
            return []

        for pos in positions:
            if pos.magic != config.MAGIC_NUMBER:
                continue

            current_tickets.add(pos.ticket)
            self._apply_ladder(pos, atr)

        # Detect closed tickets (were in ladder tracking, now absent)
        all_tracked = set(self._ladder_step.keys())
        closed = list(all_tracked - current_tickets)
        for t in closed:
            del self._ladder_step[t]

        return closed

    def _apply_ladder(self, pos, atr: float) -> None:
        """
        Evaluates and applies the appropriate Profit Ladder step.

        Steps (long positions shown; inverted for short):
            Step 0 (Lightning)  : +0.3 ATR → SL to Break-Even + spread buffer
            Step 1 (Safety)     : +0.5 ATR → SL to exact entry
            Step 2 (Bank)       : +1.0 ATR → SL to entry + 0.5 ATR
            Step 3 (Harvest)    : +1.5 ATR → SL to entry + 1.0 ATR
            Step 4 (Trail)      : +2.0 ATR → Dynamic 1.5 ATR trailing stop
        """
        ticket    = pos.ticket
        direction = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
        entry     = pos.price_open
        current   = pos.price_current
        current_sl = pos.sl
        step      = self._ladder_step.get(ticket, -1)

        if atr <= 0:
            return

        # Calculate current profit in ATR units
        if direction == "BUY":
            profit_atr = (current - entry) / atr
        else:
            profit_atr = (entry - current) / atr

        # Get symbol spread as a price offset for BE step
        symbol_info = mt5.symbol_info(config.SYMBOL)
        spread_pts  = symbol_info.spread * symbol_info.point if symbol_info else 0
        be_buffer   = spread_pts * 2   # Small buffer above BE to cover spread

        # ── Step 0: Lightning ───────────────────────────────────────────
        if step < 0 and profit_atr >= config.LADDER_STEP0_TRIGGER:
            new_sl = (entry + be_buffer) if direction == "BUY" else (entry - be_buffer)
            if self._should_move_sl(direction, current_sl, new_sl):
                self._modify_sl(ticket, round(new_sl, 2))
                self._ladder_step[ticket] = 0
                logger.info(f"[Ladder] ticket={ticket} Step 0 (Lightning): SL→BE {new_sl:.2f}")
            return

        # ── Step 1: Safety ──────────────────────────────────────────────
        if step < 1 and profit_atr >= config.LADDER_STEP1_TRIGGER:
            new_sl = entry
            if self._should_move_sl(direction, current_sl, new_sl):
                self._modify_sl(ticket, round(new_sl, 2))
                self._ladder_step[ticket] = 1
                logger.info(f"[Ladder] ticket={ticket} Step 1 (Safety): SL→Entry {new_sl:.2f}")
            return

        # ── Step 2: Bank ────────────────────────────────────────────────
        if step < 2 and profit_atr >= config.LADDER_STEP2_TRIGGER:
            lock = config.LADDER_STEP2_LOCK * atr
            new_sl = (entry + lock) if direction == "BUY" else (entry - lock)
            if self._should_move_sl(direction, current_sl, new_sl):
                self._modify_sl(ticket, round(new_sl, 2))
                self._ladder_step[ticket] = 2
                logger.info(f"[Ladder] ticket={ticket} Step 2 (Bank): SL→+{config.LADDER_STEP2_LOCK}ATR {new_sl:.2f}")
            return

        # ── Step 3: Harvest ─────────────────────────────────────────────
        if step < 3 and profit_atr >= config.LADDER_STEP3_TRIGGER:
            lock = config.LADDER_STEP3_LOCK * atr
            new_sl = (entry + lock) if direction == "BUY" else (entry - lock)
            if self._should_move_sl(direction, current_sl, new_sl):
                self._modify_sl(ticket, round(new_sl, 2))
                self._ladder_step[ticket] = 3
                logger.info(f"[Ladder] ticket={ticket} Step 3 (Harvest): SL→+{config.LADDER_STEP3_LOCK}ATR {new_sl:.2f}")
            return

        # ── Step 4: Dynamic Trail ───────────────────────────────────────
        if profit_atr >= config.LADDER_STEP4_TRIGGER:
            trail_dist = config.LADDER_TRAIL_DIST * atr
            new_sl = (current - trail_dist) if direction == "BUY" else (current + trail_dist)
            if self._should_move_sl(direction, current_sl, new_sl):
                self._modify_sl(ticket, round(new_sl, 2))
                if step < 4:
                    self._ladder_step[ticket] = 4
                    logger.info(f"[Ladder] ticket={ticket} Step 4 (Trail): Engaged at {new_sl:.2f}")
                else:
                    logger.debug(f"[Ladder] ticket={ticket} Trail update: SL→{new_sl:.2f}")

    @staticmethod
    def _should_move_sl(direction: str, current_sl: float, new_sl: float) -> bool:
        """
        Prevents moving SL backwards (never widen the stop).
        Returns True only if the new SL is strictly better (tighter) than current.
        """
        if current_sl == 0:
            return True
        if direction == "BUY":
            return new_sl > current_sl   # For longs: higher SL = better
        else:
            return new_sl < current_sl   # For shorts: lower SL = better

    def _modify_sl(self, ticket: int, new_sl: float) -> bool:
        """Sends an SL modification request to MT5."""
        request = {
            "action":   mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl":       new_sl,
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.warning(
                f"[TradeManager] SL modify failed | ticket={ticket} | "
                f"new_sl={new_sl} | retcode={result.retcode if result else 'None'}"
            )
            return False
        return True

    # ------------------------------------------------------------------
    # 3. MANUAL TRADE GUARDIAN
    # ------------------------------------------------------------------

    def run_guardian(self, atr: float) -> None:
        """
        Scans for manually placed trades (magic=0) on XAUUSD.
        If a manual trade has no SL, auto-attaches:
            SL = 1.5 ATR from entry
            TP = 3.0 ATR from entry
        Then applies the same Profit Ladder trailing to it.

        Call this every tick alongside manage_open_positions().
        """
        if mt5 is None:
            return

        positions = mt5.positions_get(symbol=config.SYMBOL)
        if not positions:
            return

        for pos in positions:
            if pos.magic != 0:
                continue   # Only manual trades

            ticket    = pos.ticket
            direction = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
            entry     = pos.price_open

            # Auto-protect: attach SL/TP if missing
            if ticket not in self._guardian_protected:
                needs_sl = pos.sl == 0.0
                needs_tp = pos.tp == 0.0

                if needs_sl or needs_tp:
                    sl_dist = atr * config.GUARDIAN_SL_ATR
                    tp_dist = atr * config.GUARDIAN_TP_ATR

                    if direction == "BUY":
                        sl_price = round(entry - sl_dist, 2)
                        tp_price = round(entry + tp_dist, 2)
                    else:
                        sl_price = round(entry + sl_dist, 2)
                        tp_price = round(entry - tp_dist, 2)

                    request = {
                        "action":   mt5.TRADE_ACTION_SLTP,
                        "position": ticket,
                        "sl":       sl_price if needs_sl else pos.sl,
                        "tp":       tp_price if needs_tp else pos.tp,
                    }
                    result = mt5.order_send(request)

                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                        logger.info(
                            f"[Guardian] 🛡️  Protected manual trade ticket={ticket} | "
                            f"{direction} | SL={sl_price:.2f} | TP={tp_price:.2f}"
                        )
                        self._guardian_protected.add(ticket)
                        # Register in the ladder tracker so trailing applies
                        if ticket not in self._ladder_step:
                            self._ladder_step[ticket] = -1
                    else:
                        logger.warning(
                            f"[Guardian] Failed to protect ticket={ticket} | "
                            f"retcode={result.retcode if result else 'None'}"
                        )

            # Apply Profit Ladder trailing to all guardian-protected manual trades
            if ticket in self._guardian_protected:
                self._apply_ladder(pos, atr)

    # ------------------------------------------------------------------
    # Utility: Get closed PnL for a ticket
    # ------------------------------------------------------------------

    @staticmethod
    def get_closed_pnl(ticket: int) -> float | None:
        """
        Looks up the closed PnL of a trade from MT5 history.
        Used by main.py to label trades for ml_engine.

        Returns:
            Float PnL or None if not found.
        """
        if mt5 is None:
            return None
        deals = mt5.history_deals_get(position=ticket)
        if not deals:
            return None
        total_pnl = sum(d.profit for d in deals if d.entry == mt5.DEAL_ENTRY_OUT)
        return total_pnl if total_pnl != 0 else None

    @staticmethod
    def count_open_positions() -> int:
        """Returns the number of currently open bot positions."""
        if mt5 is None:
            return 0
        positions = mt5.positions_get(symbol=config.SYMBOL)
        if not positions:
            return 0
        return sum(1 for p in positions if p.magic == config.MAGIC_NUMBER)
