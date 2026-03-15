# =============================================================================
# risk_manager.py — The Warden
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================

import logging
from datetime import datetime, timezone

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

import config

logger = logging.getLogger(__name__)


class RiskManager:
    """
    Hard circuit-breaker for daily drawdown.

    Calculates the total realised PnL of all trades closed today.
    If the cumulative loss exceeds config.MAX_DAILY_LOSS_PCT of the current
    account balance, it returns False to main.py, completely hard-blocking
    any further trade entries for the remainder of the day.
    """

    def __init__(self):
        # Cache the balance snapshot taken at session start (updated once per day)
        self._session_balance: float | None = None
        self._session_date: str | None = None   # "YYYY-MM-DD"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_trading_allowed(self) -> bool:
        """
        Main entry point called by main.py before every signal evaluation.

        Returns:
            True  — Daily loss is within limits; trading may continue.
            False — Daily loss limit breached; all new entries are blocked.
        """
        if mt5 is None:
            logger.error("[RiskManager] MT5 not available — blocking trading as a precaution.")
            return False

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        # Refresh balance snapshot once per calendar day
        if self._session_date != today_str:
            self._refresh_session_balance()
            self._session_date = today_str

        if self._session_balance is None or self._session_balance <= 0:
            logger.warning("[RiskManager] Could not determine session balance — blocking trading.")
            return False

        daily_pnl = self._calculate_daily_pnl()
        max_loss   = self._session_balance * (config.MAX_DAILY_LOSS_PCT / 100.0)

        if daily_pnl <= -abs(max_loss):
            logger.warning(
                f"[RiskManager] ⛔ DAILY LOSS LIMIT HIT. "
                f"PnL={daily_pnl:.2f} | Limit=-{max_loss:.2f} | "
                f"Balance={self._session_balance:.2f}. No new trades today."
            )
            return False

        logger.debug(
            f"[RiskManager] Daily PnL={daily_pnl:+.2f} | "
            f"Limit=-{max_loss:.2f} | OK to trade."
        )
        return True

    def get_daily_stats(self) -> dict:
        """
        Returns a summary dict consumed by ui.py for the Status Grid.

        Keys:
            daily_pnl       - float, today's realised PnL
            max_loss        - float, the monetary loss limit
            session_balance - float, balance at session start
            pct_used        - float, % of daily loss limit consumed (0-100+)
            blocked         - bool, True if limit is breached
        """
        daily_pnl = self._calculate_daily_pnl()
        max_loss  = (self._session_balance or 0) * (config.MAX_DAILY_LOSS_PCT / 100.0)
        pct_used  = (abs(daily_pnl) / max_loss * 100) if max_loss > 0 else 0.0

        return {
            "daily_pnl":       daily_pnl,
            "max_loss":        -abs(max_loss),
            "session_balance": self._session_balance or 0.0,
            "pct_used":        pct_used,
            "blocked":         daily_pnl <= -abs(max_loss),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _refresh_session_balance(self) -> None:
        """Snapshots the current account balance as the session reference."""
        info = mt5.account_info()
        if info is not None:
            self._session_balance = info.balance
            logger.info(
                f"[RiskManager] Session balance snapshot: "
                f"{self._session_balance:.2f} {info.currency}"
            )
        else:
            logger.error("[RiskManager] account_info() failed — cannot snapshot balance.")
            self._session_balance = None

    def _calculate_daily_pnl(self) -> float:
        """
        Sums the profit field of all deals closed today (UTC).

        MT5 deal types included:
            DEAL_TYPE_BUY  (0) — closing a short position
            DEAL_TYPE_SELL (1) — closing a long position
        Entry deals (which carry 0 profit) are filtered out via
        DEAL_ENTRY_OUT check.

        Returns:
            Float — total PnL today. Negative = net loss.
        """
        now   = datetime.now(timezone.utc)
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)

        # Convert to Unix timestamps for MT5
        ts_from = int(start.timestamp())
        ts_to   = int(now.timestamp()) + 1   # +1 to include deals at current second

        deals = mt5.history_deals_get(ts_from, ts_to)

        if deals is None:
            logger.debug("[RiskManager] No deals history returned (may be empty day).")
            return 0.0

        daily_pnl = 0.0
        for deal in deals:
            # Filter: only closed positions on our symbol
            if deal.symbol != config.SYMBOL:
                continue
            # DEAL_ENTRY_OUT = 1 (position closing deal carries the realised PnL)
            if deal.entry != mt5.DEAL_ENTRY_OUT:
                continue
            daily_pnl += deal.profit

        logger.debug(f"[RiskManager] Raw daily PnL from {len(deals)} deals: {daily_pnl:+.2f}")
        return daily_pnl
