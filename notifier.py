# =============================================================================
# notifier.py — Telegram Push Notification Wrapper
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================

import logging
import threading

import requests

import config

logger = logging.getLogger(__name__)


class Notifier:
    """
    Lightweight wrapper for the Telegram Bot API.
    Sends messages asynchronously (non-blocking daemon thread)
    so network latency never stalls the main trading loop.
    """

    def __init__(self):
        self._enabled = bool(config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID)
        if not self._enabled:
            logger.info(
                "[Notifier] Telegram credentials not set — notifications disabled. "
                "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in config.py to enable."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def send(self, message: str) -> None:
        """
        Fires a Telegram message in a background thread.
        Silently drops the message if credentials are not configured.

        Args:
            message: Plain-text message string (Telegram supports basic Markdown too).
        """
        if not self._enabled:
            return

        t = threading.Thread(
            target=self._send_blocking,
            args=(message,),
            daemon=True,
            name="TelegramSend",
        )
        t.start()

    def send_startup(self, strategy_mode: int, lot_size: float) -> None:
        """Convenience method: sends a bot startup notification."""
        mode_name = "Institutional Scalper" if strategy_mode == 1 else "AMD Stop Hunt"
        self.send(
            f"🤖 XAUUSD Scalper STARTED\n"
            f"Strategy: {mode_name}\n"
            f"Lot Size: {lot_size}\n"
            f"Max Active: {config.MAX_ACTIVE_TRADES} trades\n"
            f"Daily Loss Limit: {config.MAX_DAILY_LOSS_PCT}%"
        )

    def send_shutdown(self, reason: str = "Manual stop") -> None:
        """Convenience method: sends a bot shutdown notification."""
        self.send(f"🔴 XAUUSD Scalper STOPPED\nReason: {reason}")

    def send_risk_block(self, daily_pnl: float, limit: float) -> None:
        """Convenience method: notifies when the daily loss limit is hit."""
        self.send(
            f"⛔ DAILY LOSS LIMIT HIT\n"
            f"Today's PnL: {daily_pnl:+.2f}\n"
            f"Limit: {limit:.2f}\n"
            f"No further trades until tomorrow."
        )

    def send_trade_close(self, ticket: int, direction: str, pnl: float) -> None:
        """Convenience method: sends a trade-close notification with result emoji."""
        emoji = "💰" if pnl >= 0 else "🔴"
        self.send(
            f"{emoji} TRADE CLOSED\n"
            f"Ticket: {ticket} | {direction} {config.SYMBOL}\n"
            f"PnL: {pnl:+.2f}"
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _send_blocking(self, message: str) -> None:
        """
        Blocking HTTP POST to the Telegram sendMessage endpoint.
        Called from a daemon thread — exceptions are caught and logged.
        """
        url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id":    config.TELEGRAM_CHAT_ID,
            "text":       message,
            "parse_mode": "Markdown",
        }
        try:
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code != 200:
                logger.warning(
                    f"[Notifier] Telegram API returned {resp.status_code}: {resp.text[:200]}"
                )
        except requests.exceptions.RequestException as exc:
            logger.warning(f"[Notifier] Failed to send Telegram message: {exc}")
